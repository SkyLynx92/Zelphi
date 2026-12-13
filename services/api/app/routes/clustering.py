"""Protected API routes for on-demand MiniBatchKMeans clustering and labeled CSV export."""

import gc
import re
from collections.abc import Iterator
from typing import Any
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from ml.clustering import ClusteringValidationError, iter_clustered_csv_chunks, run_clustering
from ml.datasets.io import DatasetValidationError, load_dataset_dataframe
from ml.preprocessing.config import PreprocessingConfig
from ml.preprocessing.pipeline import PreprocessingValidationError
from services.api.app.auth import AuthenticatedUser, CurrentUser
from services.api.app.config import Settings, get_settings
from services.api.app.rate_limit import enforce_user_rate_limit
from services.api.app.repositories.datasets import DatasetRepo
from services.api.app.repositories.preprocessing import PreprocessingConfigRepo
from services.api.app.schemas import (
    ClusteringRunRequest,
    ClusteringRunResponse,
    DatasetResponse,
)
from services.api.app.storage import DatasetStorageDep

router = APIRouter(prefix="/api/v1", tags=["clustering"])


def _sanitize_clustered_filename(dataset_name: str) -> str:
    stem = re.sub(r"\.(csv|xlsx)$", "", dataset_name.strip(), flags=re.IGNORECASE)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "dataset"
    return f"{safe_stem}_clustered.csv"


def _resolve_dataset_and_prep_config(
    *,
    user: AuthenticatedUser,
    dataset_id: UUID,
    preprocessing_config_id: UUID | None,
    dataset_repo: DatasetRepo,
    preprocessing_repo: PreprocessingConfigRepo,
) -> tuple[DatasetResponse, PreprocessingConfig | None, list[dict[str, Any]] | None]:
    dataset = dataset_repo.get_for_user(user, dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )

    prep_config: PreprocessingConfig | None = None
    if preprocessing_config_id is not None:
        saved = preprocessing_repo.get_for_user(user, preprocessing_config_id)
        if saved is None or saved.dataset_id != dataset.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Preprocessing configuration not found for this dataset.",
            )
        prep_config = saved.config_json

    schema_cols: list[dict[str, Any]] | None = None
    if dataset.schema_info is not None:
        schema_cols = [col.model_dump(mode="json") for col in dataset.schema_info.columns]

    return dataset, prep_config, schema_cols


@router.post(
    "/datasets/{dataset_id}/clustering/run",
    response_model=ClusteringRunResponse,
)
def run_dataset_clustering(
    dataset_id: UUID,
    payload: ClusteringRunRequest,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    preprocessing_repo: PreprocessingConfigRepo,
    storage: DatasetStorageDep,
) -> ClusteringRunResponse:
    """Run on-demand MiniBatchKMeans + 2D TruncatedSVD clustering on an owned dataset."""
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
        result = run_clustering(
            df,
            n_clusters=payload.n_clusters,
            auto_k=payload.auto_k,
            random_seed=payload.random_seed,
            numeric_scaling=payload.numeric_scaling,
            selected_features=payload.selected_features,
            preprocessing_config=prep_config,
            schema_columns=schema_cols,
        )
        return ClusteringRunResponse(dataset_id=dataset.id, **result)
    except (DatasetValidationError, PreprocessingValidationError, ClusteringValidationError) as exc:
        msg = exc.message if hasattr(exc, "message") else str(exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=msg,
        ) from exc
    finally:
        raw_bytes = None
        df = None
        gc.collect()


@router.post("/datasets/{dataset_id}/clustering/export-csv")
def export_clustered_dataset_csv(
    dataset_id: UUID,
    payload: ClusteringRunRequest,
    request: Request,
    user: CurrentUser,
    dataset_repo: DatasetRepo,
    preprocessing_repo: PreprocessingConfigRepo,
    storage: DatasetStorageDep,
) -> StreamingResponse:
    """Run deterministic clustering and stream back rows annotated with cluster labels."""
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
        # Materialize the iterator header check eagerly so validation errors return HTTP 422
        # cleanly before StreamingResponse sends 200 OK headers.
        chunk_iter = iter_clustered_csv_chunks(
            df,
            n_clusters=payload.n_clusters,
            auto_k=payload.auto_k,
            random_seed=payload.random_seed,
            numeric_scaling=payload.numeric_scaling,
            selected_features=payload.selected_features,
            preprocessing_config=prep_config,
            schema_columns=schema_cols,
        )
        first_chunk = next(chunk_iter, "")
    except (DatasetValidationError, PreprocessingValidationError, ClusteringValidationError) as exc:
        df = None
        gc.collect()
        msg = exc.message if hasattr(exc, "message") else str(exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=msg,
        ) from exc
    finally:
        raw_bytes = None

    download_name = _sanitize_clustered_filename(dataset.name)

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
