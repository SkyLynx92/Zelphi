"""Protected API routes for on-demand IsolationForest anomaly detection and CSV export."""

import gc
import re
from collections.abc import Iterator
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from ml.anomaly import AnomalyValidationError, iter_anomaly_csv_chunks, run_anomaly_detection
from ml.datasets.io import DatasetValidationError, load_dataset_dataframe
from ml.preprocessing.pipeline import PreprocessingValidationError
from services.api.app.auth import CurrentUser
from services.api.app.config import Settings, get_settings
from services.api.app.rate_limit import enforce_user_rate_limit
from services.api.app.repositories.datasets import DatasetRepo
from services.api.app.repositories.preprocessing import PreprocessingConfigRepo
from services.api.app.routes.clustering import _resolve_dataset_and_prep_config
from services.api.app.schemas import AnomalyRunRequest, AnomalyRunResponse
from services.api.app.storage import DatasetStorageDep

router = APIRouter(prefix="/api/v1", tags=["anomaly"])


def _sanitize_anomaly_filename(dataset_name: str) -> str:
    stem = re.sub(r"\.(csv|xlsx)$", "", dataset_name.strip(), flags=re.IGNORECASE)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "dataset"
    return f"{safe_stem}_anomalies.csv"


@router.post(
    "/datasets/{dataset_id}/anomaly/run",
    response_model=AnomalyRunResponse,
)
def run_dataset_anomaly_detection(
    dataset_id: UUID,
    payload: AnomalyRunRequest,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    preprocessing_repo: PreprocessingConfigRepo,
    storage: DatasetStorageDep,
) -> AnomalyRunResponse:
    """Run on-demand IsolationForest + 2D TruncatedSVD anomaly detection on an owned dataset."""
    enforce_user_rate_limit(request, user, bucket="compute")
    dataset, prep_config, schema_cols = _resolve_dataset_and_prep_config(
        user=user,
        dataset_id=dataset_id,
        preprocessing_config_id=payload.preprocessing_config_id,
        dataset_repo=dataset_repo,
        preprocessing_repo=preprocessing_repo,
    )

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes: bytes | None = None
    df: pd.DataFrame | None = None
    try:
        raw_bytes = storage.download_bytes(user, dataset.storage_path)
        df = load_dataset_dataframe(raw_bytes, dataset.file_type, max_bytes=max_bytes)
        raw_bytes = None
        result = run_anomaly_detection(
            df,
            contamination=payload.contamination,
            random_seed=payload.random_seed,
            numeric_scaling=payload.numeric_scaling,
            selected_features=payload.selected_features,
            preprocessing_config=prep_config,
            schema_columns=schema_cols,
        )
        return AnomalyRunResponse(dataset_id=dataset.id, **result)
    except (DatasetValidationError, PreprocessingValidationError, AnomalyValidationError) as exc:
        msg = exc.message if hasattr(exc, "message") else str(exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=msg,
        ) from exc
    finally:
        raw_bytes = None
        df = None
        gc.collect()


@router.post("/datasets/{dataset_id}/anomaly/export-csv")
def export_anomaly_dataset_csv(
    dataset_id: UUID,
    payload: AnomalyRunRequest,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    preprocessing_repo: PreprocessingConfigRepo,
    storage: DatasetStorageDep,
) -> StreamingResponse:
    """Run deterministic anomaly detection and stream rows annotated with anomaly scores."""
    enforce_user_rate_limit(request, user, bucket="compute")
    dataset, prep_config, schema_cols = _resolve_dataset_and_prep_config(
        user=user,
        dataset_id=dataset_id,
        preprocessing_config_id=payload.preprocessing_config_id,
        dataset_repo=dataset_repo,
        preprocessing_repo=preprocessing_repo,
    )

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes: bytes | None = None
    df: pd.DataFrame | None = None
    try:
        raw_bytes = storage.download_bytes(user, dataset.storage_path)
        df = load_dataset_dataframe(raw_bytes, dataset.file_type, max_bytes=max_bytes)
        raw_bytes = None
        chunk_iter = iter_anomaly_csv_chunks(
            df,
            contamination=payload.contamination,
            random_seed=payload.random_seed,
            numeric_scaling=payload.numeric_scaling,
            selected_features=payload.selected_features,
            preprocessing_config=prep_config,
            schema_columns=schema_cols,
        )
        first_chunk = next(chunk_iter, "")
    except (DatasetValidationError, PreprocessingValidationError, AnomalyValidationError) as exc:
        df = None
        gc.collect()
        msg = exc.message if hasattr(exc, "message") else str(exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=msg,
        ) from exc
    finally:
        raw_bytes = None

    download_name = _sanitize_anomaly_filename(dataset.name)

    def _stream_chunks(frame_ref: list[pd.DataFrame | None]) -> Iterator[str]:
        try:
            if first_chunk:
                yield first_chunk
            yield from chunk_iter
        finally:
            frame_ref[0] = None
            gc.collect()

    return StreamingResponse(
        _stream_chunks([df]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )
