"""Protected routes for deterministic PDF reports and analysis/model exports."""

import contextlib
import json
import re
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query, Request, Response, status

from ml.reporting.builder import (
    build_deterministic_report_payload,
    build_grounded_summary,
    collect_package_versions,
    export_analysis_to_csv,
    export_experiment_metrics_to_csv,
)
from ml.reporting.pdf import render_report_pdf
from services.api.app.ai_explanations import ExplanationServiceDep
from services.api.app.auth import CurrentUser
from services.api.app.rate_limit import enforce_user_rate_limit
from services.api.app.repositories.datasets import DatasetRepo
from services.api.app.repositories.experiments import ExperimentRepo
from services.api.app.repositories.jobs import AnalysisJobRepo
from services.api.app.repositories.projects import ProjectRepo
from services.api.app.repositories.reports import ReportRepo
from services.api.app.schemas import (
    ReportCreateRequest,
    ReportListResponse,
    ReportResponse,
)
from services.api.app.storage import ArtifactStorageDep

router = APIRouter(prefix="/api/v1", tags=["reports"])

_MODEL_EXPORT_SECURITY_WARNING = (
    "Serialized Python models (.joblib) can execute arbitrary code when unpickled; "
    "load only from trusted sources and compatible Python/scikit-learn environments."
)


def _safe_filename(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    return cleaned[:80] or fallback


@router.post(
    "/projects/{project_id}/reports",
    response_model=ReportResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_project_report(
    project_id: UUID,
    payload: ReportCreateRequest,
    request: Request,
    user: CurrentUser,
    project_repo: ProjectRepo,
    dataset_repo: DatasetRepo,
    job_repo: AnalysisJobRepo,
    experiment_repo: ExperimentRepo,
    report_repo: ReportRepo,
    artifact_storage: ArtifactStorageDep,
    explanation_service: ExplanationServiceDep,
) -> ReportResponse:
    """Build a deterministic PDF report from stored results and persist it privately."""
    enforce_user_rate_limit(request, user, bucket="report")
    project = project_repo.get_for_user(user, project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )

    dataset = dataset_repo.get_for_user(user, payload.dataset_id)
    if dataset is None or dataset.project_id != project.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found in this project.",
        )

    experiment_dict: dict[str, Any] | None = None
    if payload.experiment_id is not None:
        experiment = experiment_repo.get_for_user(user, payload.experiment_id)
        if experiment is None or experiment.dataset_id != dataset.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Experiment not found for this dataset.",
            )
        if experiment.status != "succeeded" or experiment.metrics_json is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Selected experiment has no completed evaluation metrics.",
            )
        if payload.include_experiment:
            experiment_dict = experiment.model_dump(mode="json")
    elif payload.report_type == "experiment":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Select a completed experiment for an experiment report.",
        )

    profile_dict: dict[str, Any] | None = None
    if payload.include_profile and payload.report_type in ("full", "profile_eda"):
        profile_job = job_repo.get_latest_succeeded(user, dataset.id, "profile")
        if profile_job is not None and profile_job.result_json is not None:
            profile_dict = profile_job.result_json

    eda_dict: dict[str, Any] | None = None
    if payload.include_eda and payload.report_type in ("full", "profile_eda"):
        eda_job = job_repo.get_latest_succeeded(user, dataset.id, "eda")
        if eda_job is not None and eda_job.result_json is not None:
            eda_dict = eda_job.result_json

    if profile_dict is None and eda_dict is None and experiment_dict is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Run dataset profiling, EDA, or an experiment before generating a report.",
        )

    executive_summary: dict[str, Any] | None = None
    ai_model: str | None = None
    prompt_version: str | None = None
    if payload.include_ai_summary:
        scope = (
            "experiment"
            if experiment_dict is not None and profile_dict is None and eda_dict is None
            else "dataset_overview"
        )
        grounded = build_grounded_summary(
            dataset=dataset.model_dump(mode="json"),
            scope=scope,
            profile=profile_dict,
            eda=eda_dict,
            experiment=experiment_dict,
        )
        explanation = explanation_service.explain(
            scope=scope,
            grounded_summary=grounded,
            style=payload.report_style,
            custom_instructions=payload.custom_prompt,
            timeout=18.0,
            max_attempts=2,
        )
        ai_model = explanation.model_name
        prompt_version = explanation.prompt_version
        executive_summary = {
            "is_ai_assisted": explanation.is_ai_assisted,
            "label": explanation.label,
            "model_name": explanation.model_name,
            "prompt_version": explanation.prompt_version,
            "narrative": explanation.narrative,
            "key_points": explanation.key_points,
            "caveats": explanation.caveats,
            "fallback_used": explanation.fallback_used,
            "fallback_reason": explanation.fallback_reason,
        }

    report_id = uuid4()
    report_title = (
        payload.title or f"{dataset.name} ({payload.report_type.replace('_', ' ').title()})"
    )
    package_versions = collect_package_versions()
    report_payload = build_deterministic_report_payload(
        report_id=str(report_id),
        title=report_title,
        report_type=payload.report_type,
        project=project.model_dump(mode="json"),
        dataset=dataset.model_dump(mode="json"),
        profile=profile_dict,
        eda=eda_dict,
        experiment=experiment_dict,
        executive_summary=executive_summary,
        package_versions=package_versions,
        report_style=payload.report_style,
    )
    pdf_bytes = render_report_pdf(report_payload)
    storage_path = f"{user.id}/reports/{report_id}/report.pdf"

    artifact_storage.upload_bytes(user, storage_path, pdf_bytes, "application/pdf")

    sections_meta = {
        "include_profile": profile_dict is not None,
        "include_eda": eda_dict is not None,
        "include_experiment": experiment_dict is not None,
        "include_ai_summary": payload.include_ai_summary,
        "ai_assisted_used": bool(executive_summary and executive_summary.get("is_ai_assisted")),
        "report_style": payload.report_style,
        "has_custom_prompt": bool(payload.custom_prompt),
        "custom_prompt": payload.custom_prompt,
        "package_versions": package_versions,
    }

    try:
        return report_repo.create_report(
            user,
            report_id=report_id,
            project_id=project.id,
            dataset_id=dataset.id,
            experiment_id=payload.experiment_id if experiment_dict is not None else None,
            title=report_title,
            report_type=payload.report_type,
            sections_json=sections_meta,
            storage_path=storage_path,
            file_size_bytes=len(pdf_bytes),
            include_ai_summary=payload.include_ai_summary,
            ai_model=ai_model,
            prompt_version=prompt_version,
        )
    except Exception:
        with contextlib.suppress(HTTPException):
            artifact_storage.delete_object(user, storage_path)
        raise


@router.get("/reports", response_model=ReportListResponse)
def list_reports(
    user: CurrentUser,
    report_repo: ReportRepo,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> ReportListResponse:
    """List reports owned by the authenticated user."""
    items = report_repo.list_for_user(user, limit=limit, offset=offset)
    return ReportListResponse(items=items, limit=limit, offset=offset, count=len(items))


@router.get("/projects/{project_id}/reports", response_model=ReportListResponse)
def list_project_reports(
    project_id: UUID,
    user: CurrentUser,
    project_repo: ProjectRepo,
    report_repo: ReportRepo,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> ReportListResponse:
    """List reports belonging to an owned project."""
    project = project_repo.get_for_user(user, project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
    items = report_repo.list_for_project(user, project.id, limit=limit, offset=offset)
    return ReportListResponse(items=items, limit=limit, offset=offset, count=len(items))


@router.get("/reports/{report_id}", response_model=ReportResponse)
def get_report(
    report_id: UUID,
    user: CurrentUser,
    report_repo: ReportRepo,
) -> ReportResponse:
    """Fetch metadata for a single owned report."""
    report = report_repo.get_for_user(user, report_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found.",
        )
    return report


def _build_report_pdf_response(
    *,
    report_id: UUID,
    user: CurrentUser,
    report_repo: ReportRepo,
    artifact_storage: ArtifactStorageDep,
    disposition: Literal["attachment", "inline"],
) -> Response:
    """Authorize report ownership, fetch stored PDF bytes, and return PDF response."""
    report = report_repo.get_for_user(user, report_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found.",
        )
    pdf_bytes = artifact_storage.download_bytes(user, report.storage_path)
    if not pdf_bytes or not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Stored report PDF is missing or corrupted.",
        )
    filename = f"{_safe_filename(report.title, 'zelphi_report')}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
    )


@router.get("/reports/{report_id}/preview")
def preview_report_pdf(
    report_id: UUID,
    request: Request,
    user: CurrentUser,
    report_repo: ReportRepo,
    artifact_storage: ArtifactStorageDep,
) -> Response:
    """Securely stream the stored PDF inline for an owned report."""
    enforce_user_rate_limit(request, user, bucket="read_heavy")
    return _build_report_pdf_response(
        report_id=report_id,
        user=user,
        report_repo=report_repo,
        artifact_storage=artifact_storage,
        disposition="inline",
    )


@router.get("/reports/{report_id}/download")
def download_report_pdf(
    report_id: UUID,
    request: Request,
    user: CurrentUser,
    report_repo: ReportRepo,
    artifact_storage: ArtifactStorageDep,
) -> Response:
    """Securely download the stored PDF for an owned report."""
    enforce_user_rate_limit(request, user, bucket="read_heavy")
    return _build_report_pdf_response(
        report_id=report_id,
        user=user,
        report_repo=report_repo,
        artifact_storage=artifact_storage,
        disposition="attachment",
    )


@router.delete("/reports/{report_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_report(
    report_id: UUID,
    user: CurrentUser,
    report_repo: ReportRepo,
    artifact_storage: ArtifactStorageDep,
) -> Response:
    """Delete an owned report record and best-effort remove its stored PDF."""
    existing = report_repo.get_for_user(user, report_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found.",
        )
    deleted = report_repo.delete(user, report_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found.",
        )
    with contextlib.suppress(HTTPException):
        artifact_storage.delete_object(user, existing.storage_path)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/datasets/{dataset_id}/exports/analysis")
def export_dataset_analysis(
    dataset_id: UUID,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    job_repo: AnalysisJobRepo,
    format: Literal["json", "csv"] = Query(default="json"),
    section: Literal["profile", "eda", "all"] = Query(default="all"),
) -> Response:
    """Export stored profiling and/or EDA metrics and chart summaries as CSV or JSON."""
    enforce_user_rate_limit(request, user, bucket="read_heavy")
    dataset = dataset_repo.get_for_user(user, dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )

    profile_dict: dict[str, Any] | None = None
    eda_dict: dict[str, Any] | None = None
    if section in ("profile", "all"):
        profile_job = job_repo.get_latest_succeeded(user, dataset.id, "profile")
        if profile_job is not None:
            profile_dict = profile_job.result_json
    if section in ("eda", "all"):
        eda_job = job_repo.get_latest_succeeded(user, dataset.id, "eda")
        if eda_job is not None:
            eda_dict = eda_job.result_json

    if profile_dict is None and eda_dict is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No completed profile or EDA results found to export.",
        )

    stem = _safe_filename(dataset.name.rsplit(".", 1)[0], "dataset")
    if format == "csv":
        csv_text = export_analysis_to_csv(
            dataset_name=dataset.name,
            profile=profile_dict,
            eda=eda_dict,
            section=section,
        )
        return Response(
            content=csv_text.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{stem}_{section}_analysis.csv"'
            },
        )

    payload = {
        "dataset_id": str(dataset.id),
        "dataset_name": dataset.name,
        "section": section,
        "exported_at": datetime.now(UTC).isoformat(),
        "package_versions": collect_package_versions(),
        "profile": profile_dict,
        "eda": eda_dict,
    }
    return Response(
        content=json.dumps(payload, indent=2).encode("utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{stem}_{section}_analysis.json"'},
    )


@router.get("/experiments/{experiment_id}/exports/metrics")
def export_experiment_metrics(
    experiment_id: UUID,
    request: Request,
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
    format: Literal["json", "csv"] = Query(default="json"),
) -> Response:
    """Export experiment configuration, random seed, package versions, and metrics."""
    enforce_user_rate_limit(request, user, bucket="read_heavy")
    experiment = experiment_repo.get_for_user(user, experiment_id)
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found.",
        )
    if experiment.status != "succeeded" or experiment.metrics_json is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Experiment has no completed evaluation metrics to export.",
        )

    versions = collect_package_versions()
    stem = _safe_filename(experiment.name, "experiment")
    if format == "csv":
        csv_text = export_experiment_metrics_to_csv(
            experiment=experiment.model_dump(mode="json"),
            package_versions=versions,
        )
        return Response(
            content=csv_text.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_metrics.csv"'},
        )

    payload = {
        "experiment_id": str(experiment.id),
        "name": experiment.name,
        "dataset_id": str(experiment.dataset_id),
        "task_type": experiment.task_type,
        "target_column": experiment.target_column,
        "best_model_name": experiment.best_model_name,
        "random_seed": experiment.config_json.random_seed,
        "config": experiment.config_json.model_dump(mode="json"),
        "metrics": experiment.metrics_json,
        "package_versions": versions,
        "exported_at": datetime.now(UTC).isoformat(),
    }
    return Response(
        content=json.dumps(payload, indent=2).encode("utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{stem}_metrics.json"'},
    )


@router.get("/experiments/{experiment_id}/exports/model")
def export_experiment_model_artifact(
    experiment_id: UUID,
    request: Request,
    user: CurrentUser,
    experiment_repo: ExperimentRepo,
    artifact_storage: ArtifactStorageDep,
    acknowledge_security_warning: bool = Query(default=False),
) -> Response:
    """Export a serialized Python model artifact after explicit security acknowledgement."""
    enforce_user_rate_limit(request, user, bucket="read_heavy")
    experiment = experiment_repo.get_for_user(user, experiment_id)
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found.",
        )
    if not acknowledge_security_warning:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Model export requires acknowledge_security_warning=true. "
                + _MODEL_EXPORT_SECURITY_WARNING
            ),
        )
    if experiment.status != "succeeded" or not experiment.artifact_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Trained model artifact is not available for this experiment.",
        )

    artifact_bytes = artifact_storage.download_bytes(user, experiment.artifact_path)
    stem = _safe_filename(experiment.name, "model")
    return Response(
        content=artifact_bytes,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{stem}_model.joblib"',
            "X-Zelphi-Security-Warning": _MODEL_EXPORT_SECURITY_WARNING,
        },
    )
