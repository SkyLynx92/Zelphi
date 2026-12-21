"""Protected API routes for target inspection, ML training experiments, and comparison."""

import contextlib
import gc
import re
from collections.abc import Iterator
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sklearn.pipeline import Pipeline

from ml.datasets.io import DatasetValidationError, load_dataset_dataframe
from ml.drift import DriftValidationError, compute_batch_drift
from ml.forecasting import augment_forecast_dataframe
from ml.preprocessing.config import PiiAction, PreprocessingConfig
from ml.privacy import apply_pii_actions, apply_pii_actions_to_mapping
from ml.training.config import TaskType, TrainingConfig
from ml.training.inference import (
    InferenceValidationError,
    extract_feature_groups,
    extract_inference_schema,
    iter_batch_prediction_csv_chunks,
    load_pipeline_from_bytes,
    predict_batch_values,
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
    DriftReportResponse,
    ExperimentCompareRequest,
    ExperimentCompareResponse,
    ExperimentComparisonEntry,
    ExperimentCreateRequest,
    ExperimentListResponse,
    ExperimentResponse,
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
    try:
        result = run_single_prediction(pipeline, experiment.task_type, inputs_for_predict)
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
    return PredictResponse(
        experiment_id=experiment.id,
        task_type=experiment.task_type,
        target_column=experiment.target_column,
        best_model_name=experiment.best_model_name,
        predicted_value=result["predicted_value"],
        probabilities=probabilities,
        contributions=contributions,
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
) -> StreamingResponse:
    """Score an uploaded CSV file in chunks and stream back predictions."""
    enforce_user_rate_limit(request, user, bucket="compute")
    experiment, pipeline = _load_owned_experiment_pipeline(
        user, experiment_id, experiment_repo, artifact_storage
    )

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

    transform_actions = _get_transform_pii_actions(experiment)
    try:
        if transform_actions:
            df = apply_pii_actions(df, transform_actions, include_drop=False)
        if experiment.config_json.split_strategy == "chronological":
            num_feats, cat_feats = extract_feature_groups(pipeline)
            df = augment_forecast_dataframe(
                df,
                experiment.config_json.model_dump(mode="json"),
                [*num_feats, *cat_feats],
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

        transform_actions = _get_transform_pii_actions(experiment)
        try:
            numeric_features, categorical_features = extract_feature_groups(pipeline)
            if transform_actions:
                df = apply_pii_actions(df, transform_actions, include_drop=False)
            if experiment.config_json.split_strategy == "chronological":
                df = augment_forecast_dataframe(
                    df,
                    experiment.config_json.model_dump(mode="json"),
                    [*numeric_features, *categorical_features],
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
        keep_cols = {*numeric_features, *categorical_features, experiment.target_column.strip()}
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

        if transform_actions:
            baseline_df = apply_pii_actions(baseline_df, transform_actions, include_drop=False)
        if experiment.config_json.split_strategy == "chronological":
            baseline_df = augment_forecast_dataframe(
                baseline_df,
                experiment.config_json.model_dump(mode="json"),
                [*numeric_features, *categorical_features],
            )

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
