"""Memory-bounded IsolationForest anomaly detection with sparse TruncatedSVD projection."""

import gc
import math
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore[import-untyped]
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest

from ml.preprocessing.config import PreprocessingConfig
from ml.preprocessing.pipeline import (
    PreprocessingValidationError,
    _prepare_feature_frame,
    apply_stateless_row_cleaning,
    build_preprocessing_pipeline,
    resolve_feature_groups,
)
from ml.preprocessing.transformers import Float32Transformer

MAX_ANOMALY_ROWS = 5_000
MIN_ANOMALY_ROWS = 8
MAX_SCATTER_POINTS = 600
MAX_ANOMALY_SCATTER = 300
MAX_DEVIATION_FEATURES = 8
MAX_DEVIATION_CANDIDATES = 30
MAX_TOP_ANOMALIES = 25
MAX_TOP_ROW_COLUMNS = 12
MIN_CONTAMINATION = 0.01
MAX_CONTAMINATION = 0.25
CSV_EXPORT_CHUNK_SIZE = 1_000


class AnomalyValidationError(Exception):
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


def _serialize_cell_value(value: Any) -> str | float | int | bool | None:
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return round(num, 4)
    if pd.isna(value):
        return None
    return str(value)


def _validate_contamination(contamination: Literal["auto"] | float) -> Literal["auto"] | float:
    if isinstance(contamination, bool):
        raise AnomalyValidationError(
            "INVALID_CONTAMINATION",
            "Contamination must be 'auto' or a number between 0.01 and 0.25.",
        )
    if isinstance(contamination, str):
        if contamination.strip().lower() == "auto":
            return "auto"
        raise AnomalyValidationError(
            "INVALID_CONTAMINATION",
            "Contamination must be 'auto' or a number between 0.01 and 0.25.",
        )
    try:
        rate = float(contamination)
    except (TypeError, ValueError) as exc:
        raise AnomalyValidationError(
            "INVALID_CONTAMINATION",
            "Contamination must be 'auto' or a number between 0.01 and 0.25.",
        ) from exc
    if math.isnan(rate) or math.isinf(rate) or rate < MIN_CONTAMINATION or rate > MAX_CONTAMINATION:
        raise AnomalyValidationError(
            "INVALID_CONTAMINATION",
            f"Contamination must be between {MIN_CONTAMINATION} and {MAX_CONTAMINATION}.",
        )
    return rate


def _prepare_anomaly_matrix(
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

    bypassed_outlier_warning: str | None = None
    if base_cfg.outlier_method != "none":
        bypassed_outlier_warning = (
            f"Bypassed configured outlier_method='{base_cfg.outlier_method}' during anomaly "
            "preprocessing so extreme records are not clipped or dropped before scoring."
        )

    effective_cfg = base_cfg.model_copy(
        update={
            "target_column": None,
            "selected_features": clean_selected,
            "numeric_scaling": numeric_scaling or base_cfg.numeric_scaling,
            "categorical_encoding": "onehot",
            "outlier_method": "none",
            "random_seed": random_seed,
        }
    )

    try:
        cleaned_df, _ = apply_stateless_row_cleaning(working, effective_cfg)
    except PreprocessingValidationError as exc:
        raise AnomalyValidationError(exc.code, exc.message) from exc
    finally:
        del working

    if len(cleaned_df) < MIN_ANOMALY_ROWS:
        raise AnomalyValidationError(
            "INSUFFICIENT_ROWS",
            (
                f"At least {MIN_ANOMALY_ROWS} rows must remain after cleaning "
                "to run anomaly detection."
            ),
        )

    sampling_warning: str | None = None
    if len(cleaned_df) > MAX_ANOMALY_ROWS:
        original_rows = int(len(cleaned_df))
        cleaned_df = cleaned_df.sample(
            n=MAX_ANOMALY_ROWS,
            random_state=random_seed,
        ).reset_index(drop=True)
        sampling_warning = (
            f"Deterministically sampled {MAX_ANOMALY_ROWS:,} of {original_rows:,} rows "
            f"(seed={random_seed}) to keep anomaly detection within memory limits."
        )

    try:
        numeric_features, categorical_features, warnings = resolve_feature_groups(
            cleaned_df,
            effective_cfg,
            schema_columns=schema_columns,
        )
    except PreprocessingValidationError as exc:
        raise AnomalyValidationError(exc.code, exc.message) from exc

    if bypassed_outlier_warning is not None:
        warnings.append(bypassed_outlier_warning)
    if sampling_warning is not None:
        warnings.append(sampling_warning)

    if not numeric_features and not categorical_features:
        raise AnomalyValidationError(
            "NO_FEATURES",
            "At least one numeric or categorical feature column is required for anomaly detection.",
        )

    x_frame = _prepare_feature_frame(cleaned_df, numeric_features, categorical_features)
    for col in numeric_features:
        x_frame[col] = x_frame[col].astype(np.float32)

    prep_pipe = build_preprocessing_pipeline(numeric_features, categorical_features, effective_cfg)
    transformed = prep_pipe.fit_transform(x_frame)
    x_matrix = Float32Transformer(to_dense=False).transform(transformed)
    del x_frame, transformed, prep_pipe

    if int(x_matrix.shape[1]) < 1:
        raise AnomalyValidationError(
            "NO_FEATURES",
            "No usable features remained after preprocessing.",
        )

    return cleaned_df, x_matrix, numeric_features, categorical_features, warnings


def _fit_anomaly_core(
    df: pd.DataFrame,
    *,
    contamination: Literal["auto"] | float = "auto",
    random_seed: int = 42,
    numeric_scaling: Literal["standard", "minmax", "robust"] | None = "robust",
    selected_features: list[str] | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    schema_columns: list[dict[str, Any]] | None = None,
) -> tuple[
    pd.DataFrame,
    Any,
    Literal["auto"] | float,
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    list[str],
    list[str],
    list[str],
]:
    validated_contamination = _validate_contamination(contamination)
    cleaned_df, x_matrix, numeric_features, categorical_features, warnings = (
        _prepare_anomaly_matrix(
            df,
            preprocessing_config=preprocessing_config,
            selected_features=selected_features,
            numeric_scaling=numeric_scaling,
            random_seed=random_seed,
            schema_columns=schema_columns,
        )
    )

    n_rows = int(len(cleaned_df))
    model = IsolationForest(
        n_estimators=50,
        max_samples=min(256, n_rows),
        contamination=validated_contamination,
        n_jobs=1,
        random_state=random_seed,
    )
    model.fit(x_matrix)

    # Single-pass scoring: sklearn's predict() calls decision_function() internally (< 0 -> -1).
    decision_func = np.asarray(model.decision_function(x_matrix), dtype=np.float64)
    anomaly_scores = -decision_func
    is_anomaly = decision_func < 0.0

    return (
        cleaned_df,
        x_matrix,
        validated_contamination,
        is_anomaly,
        anomaly_scores,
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


def _select_anomaly_scatter_indices(
    is_anomaly: np.ndarray[Any, Any],
    anomaly_scores: np.ndarray[Any, Any],
    *,
    max_points: int = MAX_SCATTER_POINTS,
    max_anomalies: int = MAX_ANOMALY_SCATTER,
    random_seed: int = 42,
) -> list[int]:
    n_rows = int(len(is_anomaly))
    if n_rows <= max_points:
        return list(range(n_rows))

    anomaly_indices = np.flatnonzero(is_anomaly)
    inlier_indices = np.flatnonzero(~is_anomaly)

    ranked_anomalies = sorted(
        (int(i) for i in anomaly_indices),
        key=lambda i: (-float(anomaly_scores[i]), i),
    )
    selected_anomalies = ranked_anomalies[:max_anomalies]

    remaining_budget = max_points - len(selected_anomalies)
    rng = np.random.default_rng(random_seed)
    if len(inlier_indices) > remaining_budget:
        sampled_inliers = [
            int(v) for v in rng.choice(inlier_indices, size=remaining_budget, replace=False)
        ]
    else:
        sampled_inliers = [int(v) for v in inlier_indices]

    selected = selected_anomalies + sampled_inliers
    if len(selected) < max_points and len(ranked_anomalies) > len(selected_anomalies):
        leftover_needed = max_points - len(selected)
        selected.extend(
            ranked_anomalies[len(selected_anomalies) : len(selected_anomalies) + leftover_needed]
        )

    selected.sort()
    return selected


def _compute_feature_deviations(
    cleaned_df: pd.DataFrame,
    is_anomaly: np.ndarray[Any, Any],
    numeric_features: list[str],
) -> list[dict[str, Any]]:
    n_rows = int(len(cleaned_df))
    anomaly_count = int(is_anomaly.sum())
    if anomaly_count == 0 or anomaly_count >= n_rows or not numeric_features:
        return []

    inlier_mask = ~is_anomaly
    deviations: list[dict[str, Any]] = []
    for col in numeric_features[:MAX_DEVIATION_CANDIDATES]:
        series = pd.to_numeric(cleaned_df[col], errors="coerce")
        anom_vals = series[is_anomaly].dropna()
        inlier_vals = series[inlier_mask].dropna()
        if anom_vals.empty or inlier_vals.empty:
            continue

        anom_mean = float(anom_vals.mean())
        inlier_mean = float(inlier_vals.mean())
        inlier_std = float(inlier_vals.std(ddof=0))
        denom = inlier_std if (not math.isnan(inlier_std) and inlier_std > 1e-6) else 1e-6
        z_shift = (anom_mean - inlier_mean) / denom
        if math.isnan(z_shift) or math.isinf(z_shift):
            continue

        deviations.append(
            {
                "feature": col,
                "anomaly_mean": _safe_float(anom_mean, digits=4) or 0.0,
                "inlier_mean": _safe_float(inlier_mean, digits=4) or 0.0,
                "z_shift": _safe_float(z_shift, digits=2) or 0.0,
                "direction": "higher" if anom_mean >= inlier_mean else "lower",
            }
        )

    deviations.sort(key=lambda item: (-abs(float(item["z_shift"])), str(item["feature"])))
    return deviations[:MAX_DEVIATION_FEATURES]


def _build_top_anomalies(
    cleaned_df: pd.DataFrame,
    is_anomaly: np.ndarray[Any, Any],
    anomaly_scores: np.ndarray[Any, Any],
    *,
    numeric_features: list[str],
    categorical_features: list[str],
    feature_deviations: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    display_columns: list[str] = []
    seen_cols: set[str] = set()
    for item in feature_deviations:
        col = str(item["feature"])
        if col in cleaned_df.columns and col not in seen_cols:
            seen_cols.add(col)
            display_columns.append(col)
    for col in [*numeric_features, *categorical_features]:
        if len(display_columns) >= MAX_TOP_ROW_COLUMNS:
            break
        if col in cleaned_df.columns and col not in seen_cols:
            seen_cols.add(col)
            display_columns.append(col)

    anomaly_indices = np.flatnonzero(is_anomaly)
    if len(anomaly_indices) == 0:
        return display_columns, []

    ranked = sorted(
        (int(i) for i in anomaly_indices),
        key=lambda i: (-float(anomaly_scores[i]), i),
    )[:MAX_TOP_ANOMALIES]

    top_rows: list[dict[str, Any]] = []
    for rank, row_idx in enumerate(ranked, start=1):
        row_values: dict[str, str | float | int | bool | None] = {}
        for col in display_columns:
            row_values[col] = _serialize_cell_value(cleaned_df.iloc[row_idx][col])
        top_rows.append(
            {
                "rank": rank,
                "row_index": int(row_idx),
                "anomaly_score": _safe_float(anomaly_scores[row_idx], digits=6) or 0.0,
                "values": row_values,
            }
        )
    return display_columns, top_rows


def run_anomaly_detection(
    df: pd.DataFrame,
    *,
    contamination: Literal["auto"] | float = "auto",
    random_seed: int = 42,
    numeric_scaling: Literal["standard", "minmax", "robust"] | None = "robust",
    selected_features: list[str] | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    schema_columns: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run IsolationForest + sparse TruncatedSVD 2D projection and summarize anomalies."""
    cleaned_df: pd.DataFrame | None = None
    x_matrix: Any = None
    try:
        (
            cleaned_df,
            x_matrix,
            validated_contamination,
            is_anomaly,
            anomaly_scores,
            numeric_features,
            categorical_features,
            warnings,
        ) = _fit_anomaly_core(
            df,
            contamination=contamination,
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

        scatter_indices = _select_anomaly_scatter_indices(
            is_anomaly,
            anomaly_scores,
            max_points=MAX_SCATTER_POINTS,
            max_anomalies=MAX_ANOMALY_SCATTER,
            random_seed=random_seed,
        )
        points = [
            {
                "x": _safe_float(coords[i, 0], digits=4) or 0.0,
                "y": _safe_float(coords[i, 1], digits=4) or 0.0,
                "is_anomaly": bool(is_anomaly[i]),
                "anomaly_score": _safe_float(anomaly_scores[i], digits=6) or 0.0,
                "row_index": int(i),
            }
            for i in scatter_indices
        ]

        anomaly_count = int(is_anomaly.sum())
        anomaly_rate_pct = round((anomaly_count / row_count) * 100.0, 2) if row_count > 0 else 0.0
        max_score = _safe_float(np.max(anomaly_scores), digits=6) or 0.0
        min_score = _safe_float(np.min(anomaly_scores), digits=6) or 0.0

        feature_deviations = _compute_feature_deviations(
            cleaned_df,
            is_anomaly,
            numeric_features,
        )
        display_columns, top_anomalies = _build_top_anomalies(
            cleaned_df,
            is_anomaly,
            anomaly_scores,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            feature_deviations=feature_deviations,
        )

        cleaned_df = None
        gc.collect()
        return {
            "contamination": validated_contamination,
            "row_count": row_count,
            "anomaly_count": anomaly_count,
            "anomaly_rate_pct": anomaly_rate_pct,
            "score_threshold": 0.0,
            "max_anomaly_score": max_score,
            "min_anomaly_score": min_score,
            "sampled_for_scatter": row_count > len(points),
            "scatter_point_count": len(points),
            "feature_count": feature_count,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "display_columns": display_columns,
            "explained_variance_ratio": explained_variance_ratio,
            "feature_deviations": feature_deviations,
            "top_anomalies": top_anomalies,
            "points": points,
            "warnings": warnings,
            "random_seed": random_seed,
        }
    finally:
        cleaned_df = None
        gc.collect()


def iter_anomaly_csv_chunks(
    df: pd.DataFrame,
    *,
    contamination: Literal["auto"] | float = "auto",
    random_seed: int = 42,
    numeric_scaling: Literal["standard", "minmax", "robust"] | None = "robust",
    selected_features: list[str] | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    schema_columns: list[dict[str, Any]] | None = None,
    chunk_size: int = CSV_EXPORT_CHUNK_SIZE,
) -> Iterator[str]:
    """Run deterministic IsolationForest scoring and yield scored CSV rows in chunks."""
    cleaned_df: pd.DataFrame | None = None
    x_matrix: Any = None
    try:
        (
            cleaned_df,
            x_matrix,
            _validated_contamination,
            is_anomaly,
            anomaly_scores,
            _numeric_features,
            _categorical_features,
            _warnings,
        ) = _fit_anomaly_core(
            df,
            contamination=contamination,
            random_seed=random_seed,
            numeric_scaling=numeric_scaling,
            selected_features=selected_features,
            preprocessing_config=preprocessing_config,
            schema_columns=schema_columns,
        )
        del x_matrix

        out_df = cleaned_df.copy(deep=False)
        del cleaned_df

        out_df["is_anomaly"] = [bool(flag) for flag in is_anomaly]
        out_df["anomaly_score"] = [round(float(score), 6) for score in anomaly_scores]

        total_rows = int(len(out_df))
        step = max(1, chunk_size)
        for start in range(0, total_rows, step):
            yield out_df.iloc[start : start + step].to_csv(index=False, header=(start == 0))
    finally:
        gc.collect()
