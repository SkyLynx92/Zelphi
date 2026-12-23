"""Protected API routes for target inspection, ML training experiments, and comparison."""

import contextlib
import gc
import math
import re
from collections.abc import Iterator
from typing import Annotated, Any
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml.conformal import (
    build_single_conformal_output,
    format_level_key,
    resolve_conformal_level_entry,
)
from ml.datasets.io import DatasetValidationError, load_dataset_dataframe
from ml.drift import DriftValidationError, compute_batch_drift
from ml.fairness import FairnessValidationError, compute_fairness_audit, prepare_slice_groups
from ml.features import apply_derived_features
from ml.preprocessing.config import (
    DerivedFeatureSpec,
    PiiAction,
    PreprocessingConfig,
    PreprocessingValidationError,
)
from ml.privacy import apply_pii_actions_to_mapping
from ml.training.config import TaskType, TrainingConfig
from ml.training.inference import (
    InferenceValidationError,
    build_raw_inference_schema_features,
    extract_feature_groups,
    extract_inference_schema,
    iter_batch_prediction_csv_chunks,
    load_pipeline_from_bytes,
    predict_batch_values,
    prepare_raw_inference_frame,
    run_single_prediction,
    validate_batch_dataframe,
)
from ml.training.trainer import TrainingValidationError, inspect_target_column
from services.api.app.auth import AuthenticatedUser, CurrentUser
from services.api.app.config import Settings, get_settings
from services.api.app.experiment_lifecycle import recover_if_stale
from services.api.app.rate_limit import enforce_user_rate_limit
from services.api.app.repositories.datasets import DatasetRepo
from services.api.app.repositories.experiments import ExperimentRepo
from services.api.app.repositories.jobs import AnalysisJobRepo
from services.api.app.repositories.preprocessing import PreprocessingConfigRepo
from services.api.app.repositories.projects import ProjectRepo
from services.api.app.schemas import (
    ConformalPredictionOutput,
    DerivedFeatureSchemaItem,
    DriftReportResponse,
    ExperimentCompareRequest,
    ExperimentCompareResponse,
    ExperimentComparisonEntry,
    ExperimentCreateRequest,
    ExperimentListResponse,
    ExperimentResponse,
    FairnessAuditRequest,
    FairnessAuditResponse,
    FeatureImportanceItem,
    InferenceFeatureSchema,
    InferenceSchemaResponse,
    JobStatus,
    PredictionContributionItem,
    PredictionProbability,
    PredictRequest,
    PredictResponse,
    TargetInspectRequest,
    TargetInspectResponse,
)
from services.api.app.storage import ArtifactObjectStorage, ArtifactStorageDep, DatasetStorageDep
from services.worker.jobs import JobRunnerDep

router = APIRouter(prefix="/api/v1", tags=["experiments"])


@router.post(
    "/datasets/{dataset_id}/target-inspect",
    response_model=TargetInspectResponse,
)
def inspect_dataset_target(
    dataset_id: UUID,
    payload: TargetInspectRequest,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    storage: DatasetStorageDep,
) -> TargetInspectResponse:
    """Inspect candidate target suitability, suggested task type, and leakage risks."""
    enforce_user_rate_limit(request, user, bucket="compute")
    dataset = dataset_repo.get_for_user(user, dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    raw_bytes = storage.download_bytes(user, dataset.storage_path)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        df = load_dataset_dataframe(raw_bytes, dataset.file_type, max_bytes=max_bytes)
        schema_cols: list[dict[str, Any]] | None = None
        if dataset.schema_info is not None:
            schema_cols = [col.model_dump(mode="json") for col in dataset.schema_info.columns]
        result = inspect_target_column(df, payload.target_column, schema_columns=schema_cols)
    except (DatasetValidationError, TrainingValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc

    return TargetInspectResponse(dataset_id=dataset.id, **result)


@router.post(
    "/datasets/{dataset_id}/experiments",
    response_model=ExperimentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_experiment_training(
    dataset_id: UUID,
    payload: ExperimentCreateRequest,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    preprocessing_repo: PreprocessingConfigRepo,
    job_repo: AnalysisJobRepo,
    experiment_repo: ExperimentRepo,
    dataset_storage: DatasetStorageDep,
    artifact_storage: ArtifactStorageDep,
    runner: JobRunnerDep,
) -> ExperimentResponse:
    """Enqueue an asynchronous ML training and evaluation experiment."""
    enforce_user_rate_limit(request, user, bucket="compute")
    dataset = dataset_repo.get_for_user(user, dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )

    prep_config = payload.preprocessing or PreprocessingConfig()
    if payload.preprocessing_config_id is not None:
        saved_prep = preprocessing_repo.get_for_user(user, payload.preprocessing_config_id)
        if saved_prep is None or saved_prep.dataset_id != dataset.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Preprocessing configuration not found for this dataset.",
            )
        prep_config = saved_prep.config_json

    try:
        training_config = TrainingConfig(
            task_type=payload.task_type,
            target_column=payload.target_column,
            models=payload.models,
            test_size=payload.test_size,
            random_seed=payload.random_seed,
            stratify=payload.stratify,
            cv_folds=payload.cv_folds,
            split_strategy=payload.split_strategy,
            time_column=payload.time_column,
            forecast_horizon=payload.forecast_horizon,
            enable_lag_features=payload.enable_lag_features,
            preprocessing=prep_config,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    job = job_repo.create_job(user, dataset_id=dataset.id, job_type="train")
    experiment_id = uuid4()
    default_label = (
        f"Forecast ({payload.target_column})"
        if payload.split_strategy == "chronological"
        else f"{payload.task_type.title()} ({payload.target_column})"
    )
    exp_name = payload.name or default_label

    experiment = experiment_repo.create_experiment(
        user,
        experiment_id=experiment_id,
        project_id=dataset.project_id,
        dataset_id=dataset.id,
        preprocessing_config_id=payload.preprocessing_config_id,
        job_id=job.id,
        name=exp_name,
        config=training_config,
    )

    runner.submit_training(
        user=user,
        experiment_id=experiment.id,
        job_id=job.id,
        dataset=dataset,
        training_config=training_config,
        job_repo=job_repo,
        experiment_repo=experiment_repo,
        dataset_storage=dataset_storage,
        artifact_storage=artifact_storage,
        settings=settings,
    )
    return experiment


@router.get("/datasets/{dataset_id}/experiments", response_model=ExperimentListResponse)
def list_dataset_experiments(
    dataset_id: UUID,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    experiment_repo: ExperimentRepo,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> ExperimentListResponse:
    """List experiments for an owned dataset."""
    dataset = dataset_repo.get_for_user(user, dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )
    items = [
        recover_if_stale(user, item, experiment_repo)
        for item in experiment_repo.list_for_dataset(user, dataset.id, limit=limit, offset=offset)
    ]
    return ExperimentListResponse(items=items, limit=limit, offset=offset, count=len(items))


@router.get("/projects/{project_id}/experiments", response_model=ExperimentListResponse)
def list_project_experiments(
    project_id: UUID,
    user: CurrentUser,
    project_repo: ProjectRepo,
    experiment_repo: ExperimentRepo,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> ExperimentListResponse:
    """List experiments for an owned project."""
    project = project_repo.get_for_user(user, project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
    items = [
        recover_if_stale(user, item, experiment_repo)
        for item in experiment_repo.list_for_project(user, project.id, limit=limit, offset=offset)
    ]
    return ExperimentListResponse(items=items, limit=limit, offset=offset, count=len(items))


@router.get("/experiments", response_model=ExperimentListResponse)
def list_experiments(
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
    project_id: Annotated[UUID | None, Query()] = None,
    dataset_id: Annotated[UUID | None, Query()] = None,
    task_type: Annotated[TaskType | None, Query()] = None,
    status_filter: Annotated[JobStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ExperimentListResponse:
    """List experiments owned by the caller across all projects with optional filters."""
    recovered = [
        recover_if_stale(user, item, experiment_repo)
        for item in experiment_repo.list_for_user(
            user,
            project_id=project_id,
            dataset_id=dataset_id,
            task_type=task_type,
            status_filter=status_filter,
            limit=limit,
            offset=offset,
        )
    ]
    items = (
        [item for item in recovered if item.status == status_filter]
        if status_filter is not None
        else recovered
    )
    return ExperimentListResponse(items=items, limit=limit, offset=offset, count=len(items))


@router.post("/experiments/compare", response_model=ExperimentCompareResponse)
def compare_experiments(
    payload: ExperimentCompareRequest,
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
) -> ExperimentCompareResponse:
    """Compare two or more owned experiments sharing the same task type."""
    unique_ids: list[UUID] = []
    seen: set[UUID] = set()
    for exp_id in payload.experiment_ids:
        if exp_id not in seen:
            seen.add(exp_id)
            unique_ids.append(exp_id)

    if len(unique_ids) < 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Select at least two distinct experiments to compare.",
        )

    loaded: list[ExperimentResponse] = []
    for exp_id in unique_ids:
        exp = experiment_repo.get_for_user(user, exp_id)
        if exp is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Experiment not found.",
            )
        loaded.append(exp)

    task_types = {exp.task_type for exp in loaded}
    if len(task_types) > 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Cannot compare classification and regression experiments together.",
        )

    task_type = loaded[0].task_type
    primary_metric = "f1_weighted" if task_type == "classification" else "rmse"
    entries: list[ExperimentComparisonEntry] = []

    for exp in loaded:
        metrics = exp.metrics_json or {}
        model_rows = metrics.get("models", []) if isinstance(metrics, dict) else []
        best_metrics: dict[str, Any] = {}
        baseline_metrics: dict[str, Any] = {}
        baseline_name = metrics.get("baseline_model_name") if isinstance(metrics, dict) else None
        if isinstance(model_rows, list):
            for row in model_rows:
                if not isinstance(row, dict):
                    continue
                if row.get("model_name") == exp.best_model_name and isinstance(
                    row.get("metrics"), dict
                ):
                    best_metrics = dict(row["metrics"])
                if row.get("is_baseline") and isinstance(row.get("metrics"), dict):
                    baseline_metrics = dict(row["metrics"])
        prep_cfg = exp.config_json.preprocessing
        selected_feats = (
            list(prep_cfg.selected_features) if prep_cfg.selected_features is not None else None
        )
        config_summary: dict[str, Any] = {
            "model_name": exp.best_model_name,
            "models": list(exp.config_json.models),
            "cv_folds": exp.config_json.cv_folds,
            "test_size": exp.config_json.test_size,
            "split_strategy": exp.config_json.split_strategy,
            "time_column": exp.config_json.time_column,
            "forecast_horizon": (
                exp.config_json.forecast_horizon
                if exp.config_json.split_strategy == "chronological"
                else None
            ),
            "numeric_scaling": prep_cfg.numeric_scaling,
            "numeric_imputation": prep_cfg.numeric_imputation,
            "categorical_encoding": prep_cfg.categorical_encoding,
            "outlier_method": prep_cfg.outlier_method,
            "selected_features": selected_feats,
            "selected_features_count": len(selected_feats) if selected_feats is not None else None,
        }
        entries.append(
            ExperimentComparisonEntry(
                experiment_id=exp.id,
                name=exp.name,
                dataset_id=exp.dataset_id,
                target_column=exp.target_column,
                task_type=exp.task_type,
                status=exp.status,
                best_model_name=exp.best_model_name,
                best_metrics=best_metrics,
                baseline_model_name=str(baseline_name) if baseline_name else None,
                baseline_metrics=baseline_metrics,
                config_summary=config_summary,
                created_at=exp.created_at,
            )
        )

    return ExperimentCompareResponse(
        task_type=task_type,
        primary_metric=primary_metric,
        items=entries,
    )


@router.get("/experiments/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(
    experiment_id: UUID,
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
) -> ExperimentResponse:
    """Fetch a single experiment owned by the caller."""
    item = experiment_repo.get_for_user(user, experiment_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found.",
        )
    return recover_if_stale(user, item, experiment_repo)


@router.delete("/experiments/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_experiment(
    experiment_id: UUID,
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
    artifact_storage: ArtifactStorageDep,
) -> Response:
    """Delete an owned experiment and best-effort clean up its model artifact."""
    existing = experiment_repo.get_for_user(user, experiment_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found.",
        )
    deleted = experiment_repo.delete(user, experiment_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found.",
        )
    if existing.artifact_path:
        with contextlib.suppress(HTTPException):
            artifact_storage.delete_object(user, existing.artifact_path)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


_MAX_BATCH_UPLOAD_BYTES = 5 * 1024 * 1024
_MAX_BATCH_ROWS = 5_000


async def _read_bounded_csv_upload(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = max_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded CSV exceeds the maximum allowed size of {limit_mb} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _sanitize_predictions_filename(raw_label: str) -> str:
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_label.strip()).strip("._") or "model"
    return f"{safe_stem}_predictions.csv"


def _get_transform_pii_actions(experiment: ExperimentResponse) -> dict[str, PiiAction]:
    raw_actions = experiment.config_json.preprocessing.pii_actions
    return {col: act for col, act in raw_actions.items() if act in ("mask", "hash")}


def _get_derived_feature_specs(experiment: ExperimentResponse) -> list[DerivedFeatureSpec]:
    return list(experiment.config_json.preprocessing.derived_features)


def _load_owned_experiment_pipeline(
    user: AuthenticatedUser,
    experiment_id: UUID,
    experiment_repo: ExperimentRepo,
    artifact_storage: ArtifactObjectStorage,
) -> tuple[ExperimentResponse, Pipeline]:
    """Load an owned succeeded experiment's fitted Pipeline without caching across requests."""
    experiment = experiment_repo.get_for_user(user, experiment_id)
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found.",
        )
    if experiment.status != "succeeded" or not experiment.artifact_path:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Only succeeded experiments with a saved model artifact support inference.",
        )
    if not experiment.artifact_path.startswith(f"{user.id}/"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this model artifact.",
        )

    artifact_bytes = artifact_storage.download_bytes(user, experiment.artifact_path)
    try:
        pipeline = load_pipeline_from_bytes(artifact_bytes)
    except InferenceValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc
    return experiment, pipeline


@router.get(
    "/experiments/{experiment_id}/inference-schema",
    response_model=InferenceSchemaResponse,
)
def get_experiment_inference_schema(
    experiment_id: UUID,
    request: Request,
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
    artifact_storage: ArtifactStorageDep,
) -> InferenceSchemaResponse:
    """Extract interactive input feature schema and defaults from a trained model."""
    enforce_user_rate_limit(request, user, bucket="read_heavy")
    experiment, pipeline = _load_owned_experiment_pipeline(
        user, experiment_id, experiment_repo, artifact_storage
    )
    try:
        schema = extract_inference_schema(pipeline)
    except InferenceValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc

    raw_features = list(schema["features"])
    if isinstance(experiment.metrics_json, dict):
        forecast_meta = experiment.metrics_json.get("forecast")
        if isinstance(forecast_meta, dict):
            next_defaults = forecast_meta.get("next_step_defaults")
            if isinstance(next_defaults, dict):
                for feat_item in raw_features:
                    feat_name = feat_item.get("name")
                    if feat_name in next_defaults and next_defaults[feat_name] is not None:
                        feat_item["default_value"] = next_defaults[feat_name]

    derived_specs = _get_derived_feature_specs(experiment)
    raw_features = build_raw_inference_schema_features(raw_features, derived_specs)
    features = [InferenceFeatureSchema.model_validate(item) for item in raw_features]
    raw_importances = schema.get("feature_importances") or []
    importance_method = schema.get("feature_importance_method")
    if not raw_importances and isinstance(experiment.metrics_json, dict):
        stored_imp = experiment.metrics_json.get("feature_importances")
        if isinstance(stored_imp, list):
            raw_importances = stored_imp
            stored_method = experiment.metrics_json.get("feature_importance_method")
            importance_method = str(stored_method) if stored_method else importance_method
    feature_importances = [FeatureImportanceItem.model_validate(item) for item in raw_importances]
    raw_conformal = (
        experiment.metrics_json.get("conformal")
        if isinstance(experiment.metrics_json, dict)
        else None
    )
    conformal_meta = raw_conformal if isinstance(raw_conformal, dict) else None
    return InferenceSchemaResponse(
        experiment_id=experiment.id,
        experiment_name=experiment.name,
        task_type=experiment.task_type,
        target_column=experiment.target_column,
        best_model_name=experiment.best_model_name,
        features=features,
        classes=schema["classes"],
        feature_importances=feature_importances,
        feature_importance_method=importance_method,
        conformal=conformal_meta,
        derived_features=[
            DerivedFeatureSchemaItem.model_validate(spec.model_dump()) for spec in derived_specs
        ],
    )


@router.post(
    "/experiments/{experiment_id}/predict",
    response_model=PredictResponse,
)
def predict_with_experiment(
    experiment_id: UUID,
    payload: PredictRequest,
    request: Request,
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
    artifact_storage: ArtifactStorageDep,
) -> PredictResponse:
    """Run single-row inference using a trained model's persisted preprocessing + estimator."""
    enforce_user_rate_limit(request, user, bucket="compute")
    experiment, pipeline = _load_owned_experiment_pipeline(
        user, experiment_id, experiment_repo, artifact_storage
    )
    transform_actions = _get_transform_pii_actions(experiment)
    inputs_for_predict = (
        apply_pii_actions_to_mapping(payload.inputs, transform_actions)
        if transform_actions
        else payload.inputs
    )
    derived_specs = _get_derived_feature_specs(experiment)
    try:
        result = run_single_prediction(
            pipeline,
            experiment.task_type,
            inputs_for_predict,
            derived_features=derived_specs or None,
        )
    except InferenceValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc

    raw_probs = result["probabilities"]
    probabilities = (
        [PredictionProbability.model_validate(entry) for entry in raw_probs]
        if isinstance(raw_probs, list)
        else None
    )
    contributions = [
        PredictionContributionItem.model_validate(item) for item in result.get("contributions", [])
    ]
    raw_conformal = (
        experiment.metrics_json.get("conformal")
        if isinstance(experiment.metrics_json, dict)
        else None
    )
    conformal_dict = build_single_conformal_output(
        raw_conformal if isinstance(raw_conformal, dict) else None,
        task_type=experiment.task_type,
        confidence_level=payload.confidence_level,
        predicted_value=result["predicted_value"],
        probabilities=raw_probs if isinstance(raw_probs, list) else None,
    )
    conformal_out = (
        ConformalPredictionOutput.model_validate(conformal_dict)
        if conformal_dict is not None
        else None
    )
    return PredictResponse(
        experiment_id=experiment.id,
        task_type=experiment.task_type,
        target_column=experiment.target_column,
        best_model_name=experiment.best_model_name,
        predicted_value=result["predicted_value"],
        probabilities=probabilities,
        contributions=contributions,
        conformal=conformal_out,
        warnings=list(result["warnings"]),
    )


@router.post("/experiments/{experiment_id}/predict-batch")
async def predict_batch_with_experiment(
    experiment_id: UUID,
    request: Request,
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
    artifact_storage: ArtifactStorageDep,
    file: Annotated[UploadFile, File(...)],
    include_conformal: Annotated[bool, Query()] = False,
    confidence_level: Annotated[float, Query()] = 0.9,
) -> StreamingResponse:
    """Score an uploaded CSV file in chunks and stream back predictions."""
    enforce_user_rate_limit(request, user, bucket="compute")
    try:
        format_level_key(confidence_level)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="confidence_level must be one of 0.8, 0.9, or 0.95.",
        ) from exc

    experiment, pipeline = _load_owned_experiment_pipeline(
        user, experiment_id, experiment_repo, artifact_storage
    )

    batch_conformal_config: dict[str, Any] | None = None
    if include_conformal:
        raw_conformal = (
            experiment.metrics_json.get("conformal")
            if isinstance(experiment.metrics_json, dict)
            else None
        )
        candidate_conf = raw_conformal if isinstance(raw_conformal, dict) else None
        level_entry, err_reason = resolve_conformal_level_entry(candidate_conf, confidence_level)
        if level_entry is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=err_reason or "Conformal calibration is unavailable for this experiment.",
            )
        batch_conformal_config = candidate_conf

    filename_raw = (file.filename or "").strip()
    if not filename_raw.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only .csv files are supported for batch predictions.",
        )

    raw_bytes = await _read_bounded_csv_upload(file, _MAX_BATCH_UPLOAD_BYTES)
    try:
        df = load_dataset_dataframe(raw_bytes, "csv", max_bytes=_MAX_BATCH_UPLOAD_BYTES)
    except DatasetValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc
    finally:
        raw_bytes = b""

    uploaded_columns = [str(col).strip() for col in df.columns]
    df.columns = uploaded_columns
    try:
        num_feats, cat_feats = extract_feature_groups(pipeline)
        df = prepare_raw_inference_frame(
            df,
            experiment.config_json,
            expected_features=[*num_feats, *cat_feats],
            allow_missing_derived_sources=True,
        )
        validated_df = validate_batch_dataframe(pipeline, df, max_rows=_MAX_BATCH_ROWS)
    except InferenceValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc
    finally:
        df = None

    download_name = _sanitize_predictions_filename(experiment.target_column or experiment.name)

    def _stream_chunks(state_refs: list[Any]) -> Iterator[str]:
        try:
            frame = state_refs[0]
            pipe = state_refs[1]
            if frame is None or pipe is None:
                return
            yield from iter_batch_prediction_csv_chunks(
                pipe,
                experiment.task_type,
                frame,
                target_column=experiment.target_column,
                conformal_config=batch_conformal_config,
                confidence_level=confidence_level,
                output_columns=uploaded_columns,
            )
        finally:
            state_refs[0] = None
            state_refs[1] = None
            gc.collect()

    return StreamingResponse(
        _stream_chunks([validated_df, pipeline]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )


@router.post(
    "/experiments/{experiment_id}/drift",
    response_model=DriftReportResponse,
)
async def analyze_experiment_batch_drift(
    experiment_id: UUID,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    storage: DatasetStorageDep,
    experiment_repo: ExperimentRepo,
    artifact_storage: ArtifactStorageDep,
    file: Annotated[UploadFile, File(...)],
) -> DriftReportResponse:
    """Analyze feature & prediction drift for a batch CSV against its baseline dataset."""
    enforce_user_rate_limit(request, user, bucket="compute")

    raw_bytes: bytes | None = None
    baseline_bytes: bytes | None = None
    df: Any = None
    validated_df: Any = None
    baseline_df: Any = None
    pipeline: Pipeline | None = None
    batch_preds: Any = None

    try:
        # Phase 1: Validate experiment ownership, score batch predictions, and release .joblib.
        experiment, pipeline = _load_owned_experiment_pipeline(
            user, experiment_id, experiment_repo, artifact_storage
        )

        filename_raw = (file.filename or "").strip()
        if not filename_raw.lower().endswith(".csv"):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Only .csv files are supported for batch drift analysis.",
            )

        raw_bytes = await _read_bounded_csv_upload(file, _MAX_BATCH_UPLOAD_BYTES)
        try:
            df = load_dataset_dataframe(raw_bytes, "csv", max_bytes=_MAX_BATCH_UPLOAD_BYTES)
        except DatasetValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc
        finally:
            raw_bytes = None

        try:
            numeric_features, categorical_features = extract_feature_groups(pipeline)
            df = prepare_raw_inference_frame(
                df,
                experiment.config_json,
                expected_features=[*numeric_features, *categorical_features],
                allow_missing_derived_sources=True,
            )
            validated_df = validate_batch_dataframe(pipeline, df, max_rows=_MAX_BATCH_ROWS)
            df = None
            batch_preds = predict_batch_values(pipeline, experiment.task_type, validated_df)
        except InferenceValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc
        finally:
            df = None
            pipeline = None
            gc.collect()

        # Phase 2: Load projected baseline columns only after pipeline memory is released.
        dataset = dataset_repo.get_for_user(user, experiment.dataset_id)
        if dataset is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Source training dataset is no longer available for drift analysis.",
            )

        settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
        max_baseline_bytes = settings.max_upload_mb * 1024 * 1024
        baseline_bytes = storage.download_bytes(user, dataset.storage_path)
        derived_specs = _get_derived_feature_specs(experiment)
        derived_sources = {spec.source_col for spec in derived_specs} | {
            spec.secondary_col for spec in derived_specs if spec.secondary_col is not None
        }
        keep_cols = {
            *numeric_features,
            *categorical_features,
            *derived_sources,
            experiment.target_column.strip(),
        }
        if experiment.config_json.split_strategy == "chronological":
            ts_col = (experiment.config_json.time_column or "").strip()
            if ts_col:
                keep_cols.add(ts_col)
        try:
            baseline_df = load_dataset_dataframe(
                baseline_bytes,
                dataset.file_type,
                max_bytes=max_baseline_bytes,
                usecols=lambda col: str(col).strip() in keep_cols,
            )
        except DatasetValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc
        finally:
            baseline_bytes = None

        try:
            baseline_df = prepare_raw_inference_frame(
                baseline_df,
                experiment.config_json,
                expected_features=[*numeric_features, *categorical_features],
                allow_missing_derived_sources=True,
            )
        except InferenceValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc

        try:
            drift_result = compute_batch_drift(
                baseline_df=baseline_df,
                batch_df=validated_df,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                task_type=experiment.task_type,
                target_column=experiment.target_column,
                batch_predictions=batch_preds,
            )
        except DriftValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc

        return DriftReportResponse(
            experiment_id=experiment.id,
            dataset_id=dataset.id,
            task_type=experiment.task_type,
            target_column=experiment.target_column,
            **drift_result,
        )
    finally:
        raw_bytes = None
        baseline_bytes = None
        df = None
        validated_df = None
        baseline_df = None
        pipeline = None
        batch_preds = None
        gc.collect()


def _select_fairness_eval_indices(
    *,
    feature_df: pd.DataFrame,
    y_all: pd.Series,
    raw_slice_all: pd.Series,
    experiment: ExperimentResponse,
    slice_col: str,
    num_bins: int,
    evaluation_scope: str,
) -> tuple[pd.Index, str, str, list[str]]:
    route_warnings: list[str] = []
    if evaluation_scope == "full_dataset":
        return (
            feature_df.index,
            "full_dataset",
            (
                f"Evaluated across the full dataset ({len(feature_df):,} rows, "
                "including training rows)."
            ),
            route_warnings,
        )

    is_chrono = experiment.config_json.split_strategy == "chronological"
    candidate_idx: pd.Index | None = None
    fallback_reason: str | None = None

    metrics_dict = experiment.metrics_json if isinstance(experiment.metrics_json, dict) else {}
    raw_split = metrics_dict.get("split")
    split_meta: dict[str, Any] = raw_split if isinstance(raw_split, dict) else {}
    expected_cleaned = split_meta.get("rows_after_cleaning")
    if (
        not is_chrono
        and expected_cleaned is not None
        and int(expected_cleaned) != int(len(feature_df))
    ):
        fallback_reason = "projected row count differs from training cleaning row count"
    elif is_chrono:
        total_rows = int(len(feature_df))
        n_test = min(
            max(3, int(round(total_rows * experiment.config_json.test_size))),
            total_rows - 12,
        )
        if total_rows >= 15 and n_test >= 2:
            candidate_idx = feature_df.index[total_rows - n_test :]
        else:
            fallback_reason = "chronological dataset has too few rows to isolate a held-out window"
    else:
        if len(feature_df) < 10:
            fallback_reason = "dataset has fewer than 10 valid rows"
        else:
            stratify_series: pd.Series | None = None
            if experiment.task_type == "classification" and experiment.config_json.stratify:
                counts = y_all.value_counts()
                min_class_count = int(counts.min()) if not counts.empty else 0
                test_frac = experiment.config_json.test_size
                min_test_rows = max(1, int(math.floor(len(feature_df) * test_frac)))
                if min_class_count >= 2 and min_test_rows >= len(counts):
                    stratify_series = y_all
            _, candidate_idx = train_test_split(
                feature_df.index,
                test_size=experiment.config_json.test_size,
                random_state=experiment.config_json.random_seed,
                stratify=stratify_series,
            )

    if candidate_idx is not None:
        try:
            grouped_sub, cand_groups, _, _ = prepare_slice_groups(
                raw_slice_all.loc[candidate_idx].reset_index(drop=True),
                num_bins=num_bins,
            )
            valid_subgroups = [g for g in cand_groups if int((grouped_sub == g).sum()) > 0]
        except FairnessValidationError:
            valid_subgroups = []

        if len(valid_subgroups) >= 2:
            return (
                candidate_idx,
                "held_out",
                (
                    f"Evaluated strictly on the reconstructed held-out test split "
                    f"({len(candidate_idx):,} rows, test_size={experiment.config_json.test_size})."
                ),
                route_warnings,
            )
        fallback_reason = (
            f"held-out test split contained fewer than 2 non-empty subgroups for '{slice_col}'"
        )

    reason_text = fallback_reason or "held-out split could not be reconstructed"
    msg = f"Fell back to full dataset ({len(feature_df):,} rows) because {reason_text}."
    route_warnings.append(msg)
    return feature_df.index, "full_dataset", msg, route_warnings


@router.post(
    "/experiments/{experiment_id}/fairness-audit",
    response_model=FairnessAuditResponse,
)
def audit_experiment_fairness(
    experiment_id: UUID,
    payload: FairnessAuditRequest,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    storage: DatasetStorageDep,
    experiment_repo: ExperimentRepo,
    artifact_storage: ArtifactStorageDep,
) -> FairnessAuditResponse:
    """Audit subgroup fairness and bias across held-out or full projected source dataset rows."""
    enforce_user_rate_limit(request, user, bucket="compute")

    dataset_bytes: bytes | None = None
    df: pd.DataFrame | None = None
    feature_df: pd.DataFrame | None = None
    eval_features: pd.DataFrame | None = None
    pipeline: Pipeline | None = None
    y_pred: Any = None

    try:
        experiment, pipeline = _load_owned_experiment_pipeline(
            user, experiment_id, experiment_repo, artifact_storage
        )
        slice_col = payload.slice_column.strip()
        target_col = experiment.target_column.strip()
        if slice_col == target_col:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Slice column cannot be the same as the target column.",
            )

        try:
            numeric_features, categorical_features = extract_feature_groups(pipeline)
        except InferenceValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc

        raw_classes = getattr(pipeline, "classes_", None)
        known_classes = [str(c) for c in raw_classes] if raw_classes is not None else None

        dataset = dataset_repo.get_for_user(user, experiment.dataset_id)
        if dataset is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Source training dataset is no longer available for fairness auditing.",
            )

        is_chrono = experiment.config_json.split_strategy == "chronological"
        derived_specs = _get_derived_feature_specs(experiment)
        derived_names = {spec.name for spec in derived_specs}
        derived_sources = {spec.source_col for spec in derived_specs} | {
            spec.secondary_col for spec in derived_specs if spec.secondary_col is not None
        }
        raw_model_feats = [
            f
            for f in [*numeric_features, *categorical_features]
            if not (is_chrono and f.startswith("ts_")) and f not in derived_names
        ]
        time_col = (experiment.config_json.time_column or "").strip() if is_chrono else ""
        keep_cols = {*raw_model_feats, *derived_sources, target_col, slice_col}
        if time_col:
            keep_cols.add(time_col)

        settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
        max_source_bytes = settings.max_upload_mb * 1024 * 1024
        dataset_bytes = storage.download_bytes(user, dataset.storage_path)
        try:
            df = load_dataset_dataframe(
                dataset_bytes,
                dataset.file_type,
                max_bytes=max_source_bytes,
                usecols=lambda col: str(col).strip() in keep_cols,
            )
        except DatasetValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc
        finally:
            dataset_bytes = None

        df.columns = [str(c).strip() for c in df.columns]
        if slice_col not in df.columns:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Slice column '{slice_col}' was not found in the source dataset.",
            )
        if target_col not in df.columns:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Target column '{target_col}' was not found in the source dataset.",
            )

        if derived_specs:
            try:
                df = apply_derived_features(df, derived_specs, allow_missing_sources=True)
            except PreprocessingValidationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=exc.message,
                ) from exc

        prep_cfg = experiment.config_json.preprocessing
        model_and_target_cols = [
            c
            for c in df.columns
            if c in set(raw_model_feats)
            or c in derived_sources
            or c in derived_names
            or c == target_col
            or (time_col and c == time_col)
        ]
        if prep_cfg.drop_duplicates and model_and_target_cols:
            df = df.drop_duplicates(subset=model_and_target_cols).reset_index(drop=True)
        if prep_cfg.missing_row_policy == "drop_any" and model_and_target_cols:
            req_cols = [
                c
                for c in df.columns
                if c in set(raw_model_feats)
                or c in derived_sources
                or c in derived_names
                or c == target_col
            ]
            if req_cols:
                df = df.dropna(subset=req_cols).reset_index(drop=True)

        route_warnings: list[str] = []
        if experiment.task_type == "classification":
            df = df.loc[df[target_col].notna()].reset_index(drop=True)
        else:
            y_num = pd.to_numeric(df[target_col], errors="coerce")
            valid_y = y_num.notna() & np.isfinite(y_num.to_numpy(dtype=float))
            if is_chrono and time_col and time_col in df.columns:
                parsed_ts = pd.to_datetime(df[time_col], errors="coerce", utc=True)
                keep_mask = valid_y & parsed_ts.notna()
                df = df.loc[keep_mask].copy()
                df["__zelphi_audit_ts__"] = parsed_ts.loc[keep_mask].to_numpy()
                df = df.sort_values("__zelphi_audit_ts__", kind="mergesort").reset_index(drop=True)
                df = df.drop(columns=["__zelphi_audit_ts__"])
            else:
                df = df.loc[valid_y].reset_index(drop=True)

        if len(df) > _MAX_BATCH_ROWS:
            original_rows = int(len(df))
            if is_chrono:
                df = df.iloc[-_MAX_BATCH_ROWS:].reset_index(drop=True)
                route_warnings.append(
                    f"Retained the most recent {_MAX_BATCH_ROWS:,} of {original_rows:,} "
                    "chronological rows to stay within memory limits."
                )
            else:
                df = df.sample(
                    n=_MAX_BATCH_ROWS,
                    random_state=experiment.config_json.random_seed,
                ).reset_index(drop=True)
                route_warnings.append(
                    f"Sampled {_MAX_BATCH_ROWS:,} of {original_rows:,} rows to stay within "
                    "memory limits."
                )

        if df.empty:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No valid rows remain after target filtering to run fairness auditing.",
            )

        y_all = (
            df[target_col].map(str)
            if experiment.task_type == "classification"
            else pd.to_numeric(df[target_col], errors="coerce").astype(np.float64)
        )
        raw_slice_all = df[slice_col].copy()

        feature_df = df.copy()
        df = None
        try:
            feature_df = prepare_raw_inference_frame(
                feature_df,
                experiment.config_json,
                expected_features=[*numeric_features, *categorical_features],
                allow_missing_derived_sources=True,
            )
        except InferenceValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc

        eval_idx, evaluated_on, scope_disclosure, split_warnings = _select_fairness_eval_indices(
            feature_df=feature_df,
            y_all=y_all,
            raw_slice_all=raw_slice_all,
            experiment=experiment,
            slice_col=slice_col,
            num_bins=payload.num_bins,
            evaluation_scope=payload.evaluation_scope,
        )
        route_warnings.extend(split_warnings)

        eval_features = feature_df.loc[eval_idx].reset_index(drop=True)
        eval_y = y_all.loc[eval_idx].reset_index(drop=True)
        eval_slice = raw_slice_all.loc[eval_idx].reset_index(drop=True)
        feature_df = None
        raw_slice_all = None
        y_all = None

        try:
            y_pred = predict_batch_values(pipeline, experiment.task_type, eval_features)
        except InferenceValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc
        finally:
            pipeline = None
            eval_features = None
            gc.collect()

        try:
            audit_result = compute_fairness_audit(
                task_type=experiment.task_type,
                y_true=eval_y,
                y_pred=y_pred,
                slice_series=eval_slice,
                slice_column=slice_col,
                target_column=target_col,
                evaluated_on="held_out" if evaluated_on == "held_out" else "full_dataset",
                scope_disclosure=scope_disclosure,
                positive_label=payload.positive_label,
                reference_group=payload.reference_group,
                num_bins=payload.num_bins,
                known_classes=known_classes,
                extra_warnings=route_warnings,
            )
        except FairnessValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc

        return FairnessAuditResponse(
            experiment_id=experiment.id,
            dataset_id=dataset.id,
            task_type=experiment.task_type,
            target_column=experiment.target_column,
            **audit_result,
        )
    finally:
        dataset_bytes = None
        df = None
        feature_df = None
        eval_features = None
        pipeline = None
        y_pred = None
        gc.collect()
