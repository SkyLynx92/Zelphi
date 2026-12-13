"""Memory-bounded MiniBatchKMeans clustering with sparse TruncatedSVD 2D projection."""

import gc
import math
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore[import-untyped]
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score

from ml.preprocessing.config import PreprocessingConfig
from ml.preprocessing.pipeline import (
    PreprocessingValidationError,
    _prepare_feature_frame,
    apply_stateless_row_cleaning,
    build_preprocessing_pipeline,
    resolve_feature_groups,
)
from ml.preprocessing.transformers import Float32Transformer

MAX_CLUSTERING_ROWS = 5_000
MAX_SCATTER_POINTS = 600
MAX_SILHOUETTE_SAMPLE = 1_000
MIN_CLUSTERS = 2
MAX_CLUSTERS = 8
AUTO_K_MAX = 6
CSV_EXPORT_CHUNK_SIZE = 1_000


class ClusteringValidationError(Exception):
    """Domain validation error surfaced with safe code and message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _safe_float(value: Any, *, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, digits)


def _prepare_clustering_matrix(
    df: pd.DataFrame,
    *,
    preprocessing_config: PreprocessingConfig | None,
    selected_features: list[str] | None,
    numeric_scaling: Literal["standard", "minmax", "robust"] | None,
    random_seed: int,
    schema_columns: list[dict[str, Any]] | None,
) -> tuple[pd.DataFrame, Any, list[str], list[str], list[str]]:
    working = df.copy(deep=True)
    working.columns = [str(col) for col in working.columns]

    base_cfg = preprocessing_config or PreprocessingConfig()
    clean_selected: list[str] | None = base_cfg.selected_features
    if selected_features is not None:
        clean_selected = [str(col).strip() for col in selected_features if str(col).strip()]
        if not clean_selected:
            clean_selected = None

    effective_outlier = (
        "none" if base_cfg.outlier_method == "iqr_drop_train" else base_cfg.outlier_method
    )
    effective_cfg = base_cfg.model_copy(
        update={
            "target_column": None,
            "selected_features": clean_selected,
            "numeric_scaling": numeric_scaling or base_cfg.numeric_scaling,
            "categorical_encoding": "onehot",
            "outlier_method": effective_outlier,
            "random_seed": random_seed,
        }
    )

    try:
        cleaned_df, _ = apply_stateless_row_cleaning(working, effective_cfg)
    except PreprocessingValidationError as exc:
        raise ClusteringValidationError(exc.code, exc.message) from exc
    finally:
        del working

    if len(cleaned_df) < 4:
        raise ClusteringValidationError(
            "INSUFFICIENT_ROWS",
            "At least 4 rows must remain after cleaning to run clustering.",
        )

    sampling_warning: str | None = None
    if len(cleaned_df) > MAX_CLUSTERING_ROWS:
        original_rows = int(len(cleaned_df))
        cleaned_df = cleaned_df.sample(
            n=MAX_CLUSTERING_ROWS,
            random_state=random_seed,
        ).reset_index(drop=True)
        sampling_warning = (
            f"Deterministically sampled {MAX_CLUSTERING_ROWS:,} of {original_rows:,} rows "
            f"(seed={random_seed}) to keep clustering within memory limits."
        )

    try:
        numeric_features, categorical_features, warnings = resolve_feature_groups(
            cleaned_df,
            effective_cfg,
            schema_columns=schema_columns,
        )
    except PreprocessingValidationError as exc:
        raise ClusteringValidationError(exc.code, exc.message) from exc

    if sampling_warning is not None:
        warnings.append(sampling_warning)

    if not numeric_features and not categorical_features:
        raise ClusteringValidationError(
            "NO_FEATURES",
            "At least one numeric or categorical feature column is required for clustering.",
        )

    x_frame = _prepare_feature_frame(cleaned_df, numeric_features, categorical_features)
    for col in numeric_features:
        x_frame[col] = x_frame[col].astype(np.float32)

    prep_pipe = build_preprocessing_pipeline(numeric_features, categorical_features, effective_cfg)
    transformed = prep_pipe.fit_transform(x_frame)
    x_matrix = Float32Transformer(to_dense=False).transform(transformed)
    del x_frame, transformed, prep_pipe

    if int(x_matrix.shape[1]) < 1:
        raise ClusteringValidationError(
            "NO_FEATURES",
            "No usable features remained after preprocessing.",
        )

    return cleaned_df, x_matrix, numeric_features, categorical_features, warnings


def _safe_silhouette(x_matrix: Any, labels: np.ndarray[Any, Any], random_seed: int) -> float | None:
    n_rows = int(x_matrix.shape[0])
    n_unique = int(len(np.unique(labels)))
    if n_unique < 2 or n_unique >= n_rows:
        return None
    sample_size = min(MAX_SILHOUETTE_SAMPLE, n_rows)
    try:
        score = silhouette_score(
            x_matrix,
            labels,
            sample_size=sample_size,
            random_state=random_seed,
        )
    except ValueError:
        return None
    return _safe_float(score, digits=4)


def _fit_minibatch_kmeans(
    x_matrix: Any,
    n_clusters: int,
    random_seed: int,
) -> tuple[np.ndarray[Any, Any], float]:
    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=512,
        n_init=3,
        max_iter=100,
        random_state=random_seed,
    )
    labels = model.fit_predict(x_matrix)
    inertia = _safe_float(model.inertia_, digits=4) or 0.0
    return labels, inertia


def _fit_clustering_core(
    df: pd.DataFrame,
    *,
    n_clusters: int = 3,
    auto_k: bool = False,
    random_seed: int = 42,
    numeric_scaling: Literal["standard", "minmax", "robust"] | None = None,
    selected_features: list[str] | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    schema_columns: list[dict[str, Any]] | None = None,
) -> tuple[
    pd.DataFrame,
    Any,
    np.ndarray[Any, Any],
    int,
    float,
    float | None,
    list[dict[str, Any]],
    list[str],
    list[str],
    list[str],
]:
    cleaned_df, x_matrix, numeric_features, categorical_features, warnings = (
        _prepare_clustering_matrix(
            df,
            preprocessing_config=preprocessing_config,
            selected_features=selected_features,
            numeric_scaling=numeric_scaling,
            random_seed=random_seed,
            schema_columns=schema_columns,
        )
    )

    n_rows = int(len(cleaned_df))
    if not auto_k:
        if n_clusters < MIN_CLUSTERS or n_clusters > MAX_CLUSTERS:
            raise ClusteringValidationError(
                "INVALID_CLUSTERS",
                f"n_clusters must be between {MIN_CLUSTERS} and {MAX_CLUSTERS}.",
            )
        if n_clusters >= n_rows:
            raise ClusteringValidationError(
                "INVALID_CLUSTERS",
                f"Dataset has {n_rows} row(s), fewer than required for k={n_clusters} clusters.",
            )
        labels, inertia = _fit_minibatch_kmeans(x_matrix, n_clusters, random_seed)
        silhouette = _safe_silhouette(x_matrix, labels, random_seed)
        return (
            cleaned_df,
            x_matrix,
            labels,
            n_clusters,
            inertia,
            silhouette,
            [],
            numeric_features,
            categorical_features,
            warnings,
        )

    upper_k = min(AUTO_K_MAX + 1, n_rows)
    if upper_k <= MIN_CLUSTERS:
        raise ClusteringValidationError(
            "INVALID_CLUSTERS",
            f"At least {MIN_CLUSTERS + 1} rows are required for automatic k selection.",
        )

    k_scan: list[dict[str, Any]] = []
    best_choice: tuple[int, np.ndarray[Any, Any], float, float | None] | None = None
    best_sil = -2.0
    best_inertia = float("inf")

    for k in range(MIN_CLUSTERS, upper_k):
        cand_labels, cand_inertia = _fit_minibatch_kmeans(x_matrix, k, random_seed)
        cand_sil = _safe_silhouette(x_matrix, cand_labels, random_seed)
        k_scan.append({"k": k, "inertia": cand_inertia, "silhouette": cand_sil})

        if cand_sil is not None:
            if best_choice is None or best_choice[3] is None or cand_sil > best_sil:
                best_sil = cand_sil
                best_choice = (k, cand_labels, cand_inertia, cand_sil)
        elif (best_choice is None or best_choice[3] is None) and cand_inertia < best_inertia:
            best_inertia = cand_inertia
            best_choice = (k, cand_labels, cand_inertia, None)
        gc.collect()

    assert best_choice is not None
    chosen_k, labels, inertia, silhouette = best_choice
    return (
        cleaned_df,
        x_matrix,
        labels,
        chosen_k,
        inertia,
        silhouette,
        k_scan,
        numeric_features,
        categorical_features,
        warnings,
    )


def _project_2d_svd(x_matrix: Any, random_seed: int) -> tuple[np.ndarray[Any, Any], list[float]]:
    n_features = int(x_matrix.shape[1])
    if n_features == 1:
        col0 = (
            np.asarray(x_matrix[:, 0].toarray(), dtype=np.float32).ravel()
            if sp.issparse(x_matrix)
            else np.asarray(x_matrix[:, 0], dtype=np.float32).ravel()
        )
        coords = np.column_stack([col0, np.zeros_like(col0)])
        return coords, [1.0, 0.0]

    svd = TruncatedSVD(n_components=2, random_state=random_seed)
    coords = svd.fit_transform(x_matrix)
    raw_var = svd.explained_variance_ratio_
    explained = [
        _safe_float(raw_var[0] if len(raw_var) > 0 else 0.0, digits=4) or 0.0,
        _safe_float(raw_var[1] if len(raw_var) > 1 else 0.0, digits=4) or 0.0,
    ]
    return coords, explained


def _stratified_scatter_indices(
    labels: np.ndarray[Any, Any],
    *,
    max_points: int,
    random_seed: int,
) -> list[int]:
    n_rows = int(len(labels))
    if n_rows <= max_points:
        return list(range(n_rows))

    rng = np.random.default_rng(random_seed)
    unique_ids = [int(cid) for cid in np.unique(labels)]
    selected: list[int] = []
    remaining_budget = max_points
    pools: dict[int, np.ndarray[Any, Any]] = {}

    for cid in unique_ids:
        idx = np.flatnonzero(labels == cid)
        pools[cid] = idx
        if len(idx) > 0 and remaining_budget > 0:
            pick = int(rng.choice(idx))
            selected.append(pick)
            remaining_budget -= 1

    if remaining_budget > 0:
        selected_set = set(selected)
        extra_candidates: list[int] = []
        for cid in unique_ids:
            idx = pools[cid]
            target_total = max(1, int(round((len(idx) / n_rows) * max_points)))
            already_picked = 1 if len(idx) > 0 else 0
            need = max(0, target_total - already_picked)
            available = np.array([int(i) for i in idx if int(i) not in selected_set], dtype=int)
            if need > 0 and len(available) > 0:
                chosen = rng.choice(available, size=min(need, len(available)), replace=False)
                for val in chosen:
                    selected.append(int(val))
                    selected_set.add(int(val))

        if len(selected) < max_points:
            leftover = np.array(
                [i for i in range(n_rows) if i not in selected_set],
                dtype=int,
            )
            shortfall = min(max_points - len(selected), len(leftover))
            if shortfall > 0:
                extra = rng.choice(leftover, size=shortfall, replace=False)
                extra_candidates = [int(v) for v in extra]
                selected.extend(extra_candidates)

    if len(selected) > max_points:
        selected = selected[:max_points]
    selected.sort()
    return selected


def _build_cluster_profiles(
    cleaned_df: pd.DataFrame,
    labels: np.ndarray[Any, Any],
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[dict[str, Any]]:
    total_rows = int(len(cleaned_df))
    top_numeric = numeric_features[:5]
    top_categorical = categorical_features[:3]

    numeric_frames: dict[str, pd.Series] = {
        col: pd.to_numeric(cleaned_df[col], errors="coerce") for col in top_numeric
    }

    profiles: list[dict[str, Any]] = []
    for cid in sorted(int(v) for v in np.unique(labels)):
        mask = labels == cid
        count = int(mask.sum())
        pct = round((count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0

        num_means: dict[str, float | None] = {}
        for col in top_numeric:
            subset = numeric_frames[col][mask].dropna()
            num_means[col] = _safe_float(subset.mean(), digits=4) if not subset.empty else None

        cat_modes: dict[str, str | None] = {}
        for col in top_categorical:
            subset = cleaned_df.loc[mask, col].dropna().map(str)
            if subset.empty:
                cat_modes[col] = None
            else:
                modes = subset.mode()
                cat_modes[col] = str(modes.iloc[0]) if not modes.empty else str(subset.iloc[0])

        profiles.append(
            {
                "cluster_id": cid,
                "label": f"Cluster {cid + 1}",
                "count": count,
                "percentage": pct,
                "numeric_means": num_means,
                "categorical_modes": cat_modes,
            }
        )
    return profiles


def run_clustering(
    df: pd.DataFrame,
    *,
    n_clusters: int = 3,
    auto_k: bool = False,
    random_seed: int = 42,
    numeric_scaling: Literal["standard", "minmax", "robust"] | None = "standard",
    selected_features: list[str] | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    schema_columns: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run MiniBatchKMeans + sparse TruncatedSVD 2D projection and summarize clusters."""
    cleaned_df: pd.DataFrame | None = None
    x_matrix: Any = None
    try:
        (
            cleaned_df,
            x_matrix,
            labels,
            chosen_k,
            inertia,
            silhouette,
            k_scan,
            numeric_features,
            categorical_features,
            warnings,
        ) = _fit_clustering_core(
            df,
            n_clusters=n_clusters,
            auto_k=auto_k,
            random_seed=random_seed,
            numeric_scaling=numeric_scaling,
            selected_features=selected_features,
            preprocessing_config=preprocessing_config,
            schema_columns=schema_columns,
        )

        row_count = int(len(cleaned_df))
        feature_count = int(x_matrix.shape[1])
        coords, explained_variance_ratio = _project_2d_svd(x_matrix, random_seed)
        del x_matrix

        scatter_indices = _stratified_scatter_indices(
            labels,
            max_points=MAX_SCATTER_POINTS,
            random_seed=random_seed,
        )
        points = [
            {
                "x": _safe_float(coords[i, 0], digits=4) or 0.0,
                "y": _safe_float(coords[i, 1], digits=4) or 0.0,
                "cluster_id": int(labels[i]),
                "row_index": int(i),
            }
            for i in scatter_indices
        ]
        clusters = _build_cluster_profiles(
            cleaned_df,
            labels,
            numeric_features,
            categorical_features,
        )

        cleaned_df = None
        gc.collect()
        return {
            "n_clusters": chosen_k,
            "auto_k_used": auto_k,
            "k_scan": k_scan,
            "row_count": row_count,
            "sampled_for_scatter": row_count > len(points),
            "scatter_point_count": len(points),
            "feature_count": feature_count,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "silhouette_score": silhouette,
            "inertia": inertia,
            "explained_variance_ratio": explained_variance_ratio,
            "clusters": clusters,
            "points": points,
            "warnings": warnings,
            "random_seed": random_seed,
        }
    finally:
        gc.collect()


def iter_clustered_csv_chunks(
    df: pd.DataFrame,
    *,
    n_clusters: int = 3,
    auto_k: bool = False,
    random_seed: int = 42,
    numeric_scaling: Literal["standard", "minmax", "robust"] | None = "standard",
    selected_features: list[str] | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    schema_columns: list[dict[str, Any]] | None = None,
    chunk_size: int = CSV_EXPORT_CHUNK_SIZE,
) -> Iterator[str]:
    """Run deterministic clustering and yield labeled CSV rows in bounded chunks."""
    cleaned_df: pd.DataFrame | None = None
    x_matrix: Any = None
    try:
        (
            cleaned_df,
            x_matrix,
            labels,
            _chosen_k,
            _inertia,
            _silhouette,
            _k_scan,
            _numeric_features,
            _categorical_features,
            _warnings,
        ) = _fit_clustering_core(
            df,
            n_clusters=n_clusters,
            auto_k=auto_k,
            random_seed=random_seed,
            numeric_scaling=numeric_scaling,
            selected_features=selected_features,
            preprocessing_config=preprocessing_config,
            schema_columns=schema_columns,
        )
        del x_matrix

        out_df = cleaned_df.copy(deep=False)
        del cleaned_df

        out_df["cluster_id"] = [int(cid) for cid in labels]
        out_df["cluster_label"] = [f"Cluster {int(cid) + 1}" for cid in labels]

        total_rows = int(len(out_df))
        step = max(1, chunk_size)
        for start in range(0, total_rows, step):
            yield out_df.iloc[start : start + step].to_csv(index=False, header=(start == 0))
    finally:
        gc.collect()
