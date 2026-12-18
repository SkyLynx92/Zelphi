"""Low-RAM data drift and prediction observability calculations (NumPy + SciPy + Pandas)."""

import math
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats  # type: ignore[import-untyped]

DriftStatus = Literal["stable", "moderate", "significant"]

MAX_BASELINE_ROWS = 5_000
PSI_EPSILON = 1e-4
PSI_MODERATE_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.25
MISSING_SPIKE_THRESHOLD = 0.05
TINY_BATCH_ROW_THRESHOLD = 10
MAX_CATEGORICAL_BUCKETS = 12
MAX_UNSEEN_LABELS = 8
MAX_LABEL_LENGTH = 60
MAX_CHART_FEATURES = 25

_STATUS_SEVERITY: dict[DriftStatus, int] = {
    "significant": 2,
    "moderate": 1,
    "stable": 0,
}


class DriftValidationError(Exception):
    """Domain validation error raised during batch drift computation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _safe_float(value: Any, *, digits: int = 4) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, digits)


def _truncate_label(text: str, max_len: int = MAX_LABEL_LENGTH) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[: max_len - 3].rstrip()}..."


def _compute_psi(base_probs: np.ndarray[Any, Any], batch_probs: np.ndarray[Any, Any]) -> float:
    """Compute epsilon-smoothed Population Stability Index between aligned bin distributions."""
    p = np.asarray(base_probs, dtype=np.float64)
    q = np.asarray(batch_probs, dtype=np.float64)
    p = np.clip(p, PSI_EPSILON, None)
    q = np.clip(q, PSI_EPSILON, None)
    p = p / np.sum(p)
    q = q / np.sum(q)
    psi = float(np.sum((q - p) * np.log(q / p)))
    if not math.isfinite(psi):
        return 0.0
    return round(max(0.0, psi), 4)


def _status_from_psi(
    psi: float | None,
    *,
    missing_rate_delta: float,
    unseen_row_pct: float = 0.0,
) -> DriftStatus:
    if psi is not None:
        if psi >= PSI_SIGNIFICANT_THRESHOLD:
            return "significant"
        if psi >= PSI_MODERATE_THRESHOLD:
            return "moderate"
        return "stable"
    if missing_rate_delta >= 0.25 or unseen_row_pct >= 25.0:
        return "significant"
    if missing_rate_delta >= MISSING_SPIKE_THRESHOLD or unseen_row_pct > 0.0:
        return "moderate"
    return "stable"


def _compute_ks_metrics(
    base_clean: np.ndarray[Any, Any],
    batch_clean: np.ndarray[Any, Any],
) -> tuple[float | None, float | None]:
    if base_clean.size < 2 or batch_clean.size < 2:
        return None, None
    try:
        res = stats.ks_2samp(base_clean, batch_clean, nan_policy="omit", method="asymp")
    except Exception:
        return None, None
    return _safe_float(res.statistic, digits=4), _safe_float(res.pvalue, digits=4)


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan)


def _analyze_numeric_series(
    baseline_series: pd.Series,
    batch_series: pd.Series,
) -> dict[str, Any]:
    base_num = _coerce_numeric_series(baseline_series)
    batch_num = _coerce_numeric_series(batch_series)

    base_total = max(int(len(base_num)), 1)
    batch_total = max(int(len(batch_num)), 1)
    missing_base = round(float(base_num.isna().sum()) / float(base_total), 4)
    missing_batch = round(float(batch_num.isna().sum()) / float(batch_total), 4)
    missing_delta = round(missing_batch - missing_base, 4)

    base_clean = base_num.dropna().to_numpy(dtype=np.float32)
    batch_clean = batch_num.dropna().to_numpy(dtype=np.float32)

    base_mean = _safe_float(np.mean(base_clean, dtype=np.float64)) if base_clean.size > 0 else None
    batch_mean = (
        _safe_float(np.mean(batch_clean, dtype=np.float64)) if batch_clean.size > 0 else None
    )
    base_std = (
        _safe_float(np.std(base_clean, dtype=np.float64, ddof=1 if base_clean.size > 1 else 0))
        if base_clean.size > 0
        else None
    )
    batch_std = (
        _safe_float(np.std(batch_clean, dtype=np.float64, ddof=1 if batch_clean.size > 1 else 0))
        if batch_clean.size > 0
        else None
    )

    if base_clean.size == 0:
        return {
            "psi": None,
            "status": _status_from_psi(None, missing_rate_delta=missing_delta),
            "ks_stat": None,
            "ks_pvalue": None,
            "missing_rate_baseline": missing_base,
            "missing_rate_batch": missing_batch,
            "missing_rate_delta": missing_delta,
            "baseline_mean": None,
            "batch_mean": batch_mean,
            "baseline_std": None,
            "batch_std": batch_std,
            "bins": [],
        }

    edges = np.unique(np.quantile(base_clean, np.linspace(0.0, 1.0, 11)))

    # Handle truly constant baseline columns cleanly without zero division.
    if edges.size < 2:
        const_val = float(edges[0])
        label = f"= {const_val:.4g}"
        if batch_clean.size == 0:
            return {
                "psi": None,
                "status": _status_from_psi(None, missing_rate_delta=missing_delta),
                "ks_stat": None,
                "ks_pvalue": None,
                "missing_rate_baseline": missing_base,
                "missing_rate_batch": missing_batch,
                "missing_rate_delta": missing_delta,
                "baseline_mean": base_mean,
                "batch_mean": None,
                "baseline_std": base_std,
                "batch_std": None,
                "bins": [{"label": label, "baseline_pct": 100.0, "batch_pct": 0.0}],
            }

        in_const = np.isclose(batch_clean, const_val, rtol=1e-6, atol=1e-8)
        in_count = int(np.sum(in_const))
        out_count = int(batch_clean.size - in_count)
        in_batch_pct = round((float(in_count) / float(batch_clean.size)) * 100.0, 2)
        ks_stat, ks_pvalue = _compute_ks_metrics(base_clean, batch_clean)

        if out_count == 0:
            return {
                "psi": 0.0,
                "status": "stable",
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pvalue,
                "missing_rate_baseline": missing_base,
                "missing_rate_batch": missing_batch,
                "missing_rate_delta": missing_delta,
                "baseline_mean": base_mean,
                "batch_mean": batch_mean,
                "baseline_std": base_std,
                "batch_std": batch_std,
                "bins": [{"label": label, "baseline_pct": 100.0, "batch_pct": 100.0}],
            }

        out_batch_pct = round((float(out_count) / float(batch_clean.size)) * 100.0, 2)
        psi = _compute_psi(
            np.asarray([1.0, 0.0], dtype=np.float64),
            np.asarray(
                [float(in_count) / float(batch_clean.size), float(out_count) / batch_clean.size],
                dtype=np.float64,
            ),
        )
        return {
            "psi": psi,
            "status": _status_from_psi(psi, missing_rate_delta=missing_delta),
            "ks_stat": ks_stat,
            "ks_pvalue": ks_pvalue,
            "missing_rate_baseline": missing_base,
            "missing_rate_batch": missing_batch,
            "missing_rate_delta": missing_delta,
            "baseline_mean": base_mean,
            "batch_mean": batch_mean,
            "baseline_std": base_std,
            "batch_std": batch_std,
            "bins": [
                {"label": label, "baseline_pct": 100.0, "batch_pct": in_batch_pct},
                {"label": "Out of range", "baseline_pct": 0.0, "batch_pct": out_batch_pct},
            ],
        }

    # Handle low-variance (2-edge) vs. multi-quantile baselines while catching out-of-range shifts.
    if edges.size == 2:
        low, high = float(edges[0]), float(edges[1])
        bin_labels = [f"{low:.3g}–{high:.3g}"]
        base_counts = np.asarray([base_clean.size], dtype=np.float64)
        if batch_clean.size == 0:
            bins = [{"label": bin_labels[0], "baseline_pct": 100.0, "batch_pct": 0.0}]
            return {
                "psi": None,
                "status": _status_from_psi(None, missing_rate_delta=missing_delta),
                "ks_stat": None,
                "ks_pvalue": None,
                "missing_rate_baseline": missing_base,
                "missing_rate_batch": missing_batch,
                "missing_rate_delta": missing_delta,
                "baseline_mean": base_mean,
                "batch_mean": None,
                "baseline_std": base_std,
                "batch_std": None,
                "bins": bins,
            }

        in_range = int(np.sum((batch_clean >= low) & (batch_clean <= high)))
        out_range = int(batch_clean.size - in_range)
        if out_range > 0:
            base_probs = np.asarray([1.0, 0.0], dtype=np.float64)
            batch_probs = np.asarray(
                [float(in_range) / float(batch_clean.size), float(out_range) / batch_clean.size],
                dtype=np.float64,
            )
            psi = _compute_psi(base_probs, batch_probs)
            bins = [
                {
                    "label": bin_labels[0],
                    "baseline_pct": 100.0,
                    "batch_pct": round(float(batch_probs[0]) * 100.0, 2),
                },
                {
                    "label": "Out of range",
                    "baseline_pct": 0.0,
                    "batch_pct": round(float(batch_probs[1]) * 100.0, 2),
                },
            ]
        else:
            psi = 0.0
            bins = [{"label": bin_labels[0], "baseline_pct": 100.0, "batch_pct": 100.0}]
        ks_stat, ks_pvalue = _compute_ks_metrics(base_clean, batch_clean)
        return {
            "psi": psi,
            "status": _status_from_psi(psi, missing_rate_delta=missing_delta),
            "ks_stat": ks_stat,
            "ks_pvalue": ks_pvalue,
            "missing_rate_baseline": missing_base,
            "missing_rate_batch": missing_batch,
            "missing_rate_delta": missing_delta,
            "baseline_mean": base_mean,
            "batch_mean": batch_mean,
            "baseline_std": base_std,
            "batch_std": batch_std,
            "bins": bins,
        }

    bin_labels = [f"{float(edges[i]):.3g}–{float(edges[i + 1]):.3g}" for i in range(edges.size - 1)]
    hist_edges = edges.astype(np.float64, copy=True)
    hist_edges[0] = -np.inf
    hist_edges[-1] = np.inf

    base_counts, _ = np.histogram(base_clean, bins=hist_edges)
    base_probs = base_counts.astype(np.float64) / float(base_clean.size)

    if batch_clean.size == 0:
        bins = [
            {
                "label": lbl,
                "baseline_pct": round(float(prob) * 100.0, 2),
                "batch_pct": 0.0,
            }
            for lbl, prob in zip(bin_labels, base_probs, strict=True)
        ]
        return {
            "psi": None,
            "status": _status_from_psi(None, missing_rate_delta=missing_delta),
            "ks_stat": None,
            "ks_pvalue": None,
            "missing_rate_baseline": missing_base,
            "missing_rate_batch": missing_batch,
            "missing_rate_delta": missing_delta,
            "baseline_mean": base_mean,
            "batch_mean": None,
            "baseline_std": base_std,
            "batch_std": None,
            "bins": bins,
        }

    batch_counts, _ = np.histogram(batch_clean, bins=hist_edges)
    batch_probs = batch_counts.astype(np.float64) / float(batch_clean.size)
    psi = _compute_psi(base_probs, batch_probs)
    ks_stat, ks_pvalue = _compute_ks_metrics(base_clean, batch_clean)
    bins = [
        {
            "label": lbl,
            "baseline_pct": round(float(b_prob) * 100.0, 2),
            "batch_pct": round(float(c_prob) * 100.0, 2),
        }
        for lbl, b_prob, c_prob in zip(bin_labels, base_probs, batch_probs, strict=True)
    ]

    return {
        "psi": psi,
        "status": _status_from_psi(psi, missing_rate_delta=missing_delta),
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pvalue,
        "missing_rate_baseline": missing_base,
        "missing_rate_batch": missing_batch,
        "missing_rate_delta": missing_delta,
        "baseline_mean": base_mean,
        "batch_mean": batch_mean,
        "baseline_std": base_std,
        "batch_std": batch_std,
        "bins": bins,
    }


def _normalize_categorical_series(series: pd.Series) -> pd.Series:
    non_null_mask = series.notna()
    cleaned = series.where(non_null_mask, other=np.nan)
    result = pd.Series(np.nan, index=series.index, dtype=object)
    if bool(non_null_mask.any()):
        str_vals = cleaned[non_null_mask].map(lambda val: str(val).strip())
        valid_mask = str_vals != ""
        result.loc[valid_mask.index[valid_mask]] = str_vals[valid_mask]
    return result


def _analyze_categorical_series(
    baseline_series: pd.Series,
    batch_series: pd.Series,
) -> dict[str, Any]:
    base_norm = _normalize_categorical_series(baseline_series)
    batch_norm = _normalize_categorical_series(batch_series)

    base_total = max(int(len(base_norm)), 1)
    batch_total = max(int(len(batch_norm)), 1)
    missing_base = round(float(base_norm.isna().sum()) / float(base_total), 4)
    missing_batch = round(float(batch_norm.isna().sum()) / float(batch_total), 4)
    missing_delta = round(missing_batch - missing_base, 4)

    base_clean = base_norm.dropna()
    batch_clean = batch_norm.dropna()

    if base_clean.empty:
        return {
            "psi": None,
            "status": _status_from_psi(None, missing_rate_delta=missing_delta),
            "missing_rate_baseline": missing_base,
            "missing_rate_batch": missing_batch,
            "missing_rate_delta": missing_delta,
            "unseen_count": 0,
            "unseen_row_pct": 0.0,
            "unseen_values": [],
            "bins": [],
        }

    base_counts = base_clean.value_counts()
    known_categories = set(base_counts.index)
    top_cats = [str(cat) for cat in base_counts.index[:MAX_CATEGORICAL_BUCKETS]]
    top_cat_set = set(top_cats)

    base_n = float(len(base_clean))
    base_other = float(base_counts.iloc[MAX_CATEGORICAL_BUCKETS:].sum())

    if batch_clean.empty:
        bins = [
            {
                "label": _truncate_label(cat),
                "baseline_pct": round((float(base_counts[cat]) / base_n) * 100.0, 2),
                "batch_pct": 0.0,
            }
            for cat in top_cats
        ]
        if base_other > 0:
            bins.append(
                {
                    "label": "__other__",
                    "baseline_pct": round((base_other / base_n) * 100.0, 2),
                    "batch_pct": 0.0,
                }
            )
        return {
            "psi": None,
            "status": _status_from_psi(None, missing_rate_delta=missing_delta),
            "missing_rate_baseline": missing_base,
            "missing_rate_batch": missing_batch,
            "missing_rate_delta": missing_delta,
            "unseen_count": 0,
            "unseen_row_pct": 0.0,
            "unseen_values": [],
            "bins": bins,
        }

    batch_counts = batch_clean.value_counts()
    batch_n = float(len(batch_clean))

    unseen_mask = ~batch_clean.isin(known_categories)
    unseen_series = batch_clean[unseen_mask]
    unseen_counts = unseen_series.value_counts()
    unseen_count = int(len(unseen_counts))
    unseen_row_pct = round((float(len(unseen_series)) / batch_n) * 100.0, 2)
    unseen_values = [_truncate_label(str(lbl)) for lbl in unseen_counts.index[:MAX_UNSEEN_LABELS]]

    batch_other = float(
        sum(float(cnt) for val, cnt in batch_counts.items() if str(val) not in top_cat_set)
    )
    include_other = base_other > 0 or batch_other > 0

    base_prob_list = [float(base_counts.get(cat, 0)) / base_n for cat in top_cats]
    batch_prob_list = [float(batch_counts.get(cat, 0)) / batch_n for cat in top_cats]
    labels = [_truncate_label(cat) for cat in top_cats]

    if include_other:
        labels.append("__other__")
        base_prob_list.append(base_other / base_n)
        batch_prob_list.append(batch_other / batch_n)

    base_probs = np.asarray(base_prob_list, dtype=np.float64)
    batch_probs = np.asarray(batch_prob_list, dtype=np.float64)
    psi = _compute_psi(base_probs, batch_probs)

    bins = [
        {
            "label": lbl,
            "baseline_pct": round(float(b_prob) * 100.0, 2),
            "batch_pct": round(float(c_prob) * 100.0, 2),
        }
        for lbl, b_prob, c_prob in zip(labels, base_probs, batch_probs, strict=True)
    ]

    return {
        "psi": psi,
        "status": _status_from_psi(
            psi,
            missing_rate_delta=missing_delta,
            unseen_row_pct=unseen_row_pct,
        ),
        "missing_rate_baseline": missing_base,
        "missing_rate_batch": missing_batch,
        "missing_rate_delta": missing_delta,
        "unseen_count": unseen_count,
        "unseen_row_pct": unseen_row_pct,
        "unseen_values": unseen_values,
        "bins": bins,
    }


def _normalize_frame_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy(deep=False)
    normalized.columns = [str(col).strip() for col in normalized.columns]
    return normalized


def _feature_sort_key(item: dict[str, Any]) -> tuple[int, float, float, int, str]:
    status = item["status"]
    psi_val = item["psi"]
    return (
        -_STATUS_SEVERITY.get(status, 0),
        -(float(psi_val) if psi_val is not None else -1.0),
        -float(item["missing_rate_delta"]),
        -int(item["unseen_count"]),
        str(item["feature"]),
    )


def compute_batch_drift(
    *,
    baseline_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    task_type: Literal["classification", "regression"],
    target_column: str,
    batch_predictions: np.ndarray[Any, Any] | list[Any] | None = None,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Compute feature and prediction drift against the training baseline dataset."""
    if len(baseline_df) == 0:
        raise DriftValidationError("EMPTY_BASELINE", "Source training dataset contains no rows.")
    if len(batch_df) == 0:
        raise DriftValidationError("EMPTY_BATCH", "Uploaded batch CSV contains no data rows.")

    base_frame = _normalize_frame_columns(baseline_df)
    batch_frame = _normalize_frame_columns(batch_df)
    warnings: list[str] = []

    baseline_sampled = False
    if len(base_frame) > MAX_BASELINE_ROWS:
        base_frame = base_frame.sample(n=MAX_BASELINE_ROWS, random_state=random_seed)
        baseline_sampled = True
        warnings.append(
            f"Baseline dataset exceeded {MAX_BASELINE_ROWS:,} rows and was deterministically "
            f"sampled to {MAX_BASELINE_ROWS:,} rows."
        )

    batch_row_count = int(len(batch_frame))
    baseline_row_count = int(len(base_frame))
    if batch_row_count < TINY_BATCH_ROW_THRESHOLD:
        warnings.append("Batch has fewer than 10 rows; drift scores may be noisy.")

    missing_base_features: list[str] = []
    missing_batch_features: list[str] = []
    feature_items: list[dict[str, Any]] = []

    for col in numeric_features:
        if col not in base_frame.columns:
            missing_base_features.append(col)
            continue
        if col in batch_frame.columns:
            batch_series = batch_frame[col]
        else:
            missing_batch_features.append(col)
            batch_series = pd.Series(np.nan, index=batch_frame.index)

        metrics = _analyze_numeric_series(base_frame[col], batch_series)
        feature_items.append(
            {
                "feature": col,
                "kind": "numeric",
                **metrics,
                "unseen_count": 0,
                "unseen_row_pct": 0.0,
                "unseen_values": [],
            }
        )

    for col in categorical_features:
        if col not in base_frame.columns:
            missing_base_features.append(col)
            continue
        if col in batch_frame.columns:
            batch_series = batch_frame[col]
        else:
            missing_batch_features.append(col)
            batch_series = pd.Series(np.nan, index=batch_frame.index)

        metrics = _analyze_categorical_series(base_frame[col], batch_series)
        feature_items.append(
            {
                "feature": col,
                "kind": "categorical",
                **metrics,
                "ks_stat": None,
                "ks_pvalue": None,
                "baseline_mean": None,
                "batch_mean": None,
                "baseline_std": None,
                "batch_std": None,
            }
        )

    if missing_base_features:
        warnings.append(
            f"Baseline dataset is missing expected feature(s): {', '.join(missing_base_features)}."
        )
    if missing_batch_features:
        warnings.append(
            f"Batch CSV omitted {len(missing_batch_features)} model feature(s) "
            "(treated as 100% missing): "
            f"{', '.join(missing_batch_features)}."
        )

    if not feature_items:
        raise DriftValidationError(
            "MISSING_BASELINE_FEATURES",
            "Source training dataset does not contain any matching model features.",
        )

    feature_items.sort(key=_feature_sort_key)
    for idx, item in enumerate(feature_items):
        if idx >= MAX_CHART_FEATURES:
            item["bins"] = []

    prediction_drift: dict[str, Any] | None = None
    target_name = target_column.strip()
    if batch_predictions is not None and target_name in base_frame.columns:
        pred_series = pd.Series(batch_predictions)
        if task_type == "classification":
            pred_metrics = _analyze_categorical_series(base_frame[target_name], pred_series)
            prediction_drift = {
                "task_type": task_type,
                "target_column": target_name,
                "psi": pred_metrics["psi"],
                "status": pred_metrics["status"],
                "ks_stat": None,
                "ks_pvalue": None,
                "baseline_mean": None,
                "batch_mean": None,
                "baseline_std": None,
                "batch_std": None,
                "unseen_count": pred_metrics["unseen_count"],
                "unseen_values": pred_metrics["unseen_values"],
                "bins": pred_metrics["bins"],
            }
        else:
            pred_metrics = _analyze_numeric_series(base_frame[target_name], pred_series)
            prediction_drift = {
                "task_type": task_type,
                "target_column": target_name,
                "psi": pred_metrics["psi"],
                "status": pred_metrics["status"],
                "ks_stat": pred_metrics["ks_stat"],
                "ks_pvalue": pred_metrics["ks_pvalue"],
                "baseline_mean": pred_metrics["baseline_mean"],
                "batch_mean": pred_metrics["batch_mean"],
                "baseline_std": pred_metrics["baseline_std"],
                "batch_std": pred_metrics["batch_std"],
                "unseen_count": 0,
                "unseen_values": [],
                "bins": pred_metrics["bins"],
            }
    elif batch_predictions is not None:
        warnings.append(
            f"Target column '{target_name}' was not found in the baseline dataset; "
            "prediction drift was skipped."
        )

    drifted_count = sum(1 for item in feature_items if item["status"] == "significant")
    moderate_count = sum(1 for item in feature_items if item["status"] == "moderate")
    unseen_feature_count = sum(1 for item in feature_items if item["unseen_count"] > 0)
    missing_spike_count = sum(
        1 for item in feature_items if float(item["missing_rate_delta"]) >= MISSING_SPIKE_THRESHOLD
    )

    all_statuses: list[DriftStatus] = [item["status"] for item in feature_items]
    if prediction_drift is not None:
        all_statuses.append(prediction_drift["status"])

    overall_status: DriftStatus
    if any(s == "significant" for s in all_statuses):
        overall_status = "significant"
    elif any(s == "moderate" for s in all_statuses):
        overall_status = "moderate"
    else:
        overall_status = "stable"

    return {
        "overall_status": overall_status,
        "baseline_row_count": baseline_row_count,
        "batch_row_count": batch_row_count,
        "baseline_sampled": baseline_sampled,
        "features_evaluated": len(feature_items),
        "drifted_features_count": drifted_count,
        "moderate_features_count": moderate_count,
        "unseen_category_features_count": unseen_feature_count,
        "missing_spike_features_count": missing_spike_count,
        "prediction_drift": prediction_drift,
        "features": feature_items,
        "warnings": warnings,
    }
