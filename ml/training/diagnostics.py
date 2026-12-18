"""Compact held-out diagnostics, calibration, threshold curves, errors, and training bounds."""

import math
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

_BINARY_THRESHOLDS: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.99,
)
_MAX_CONTEXT_FEATURES = 6
_MAX_TOP_CATEGORIES = 12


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


def _format_cell_value(value: Any) -> str | int | float | bool | None:
    if value is None:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _safe_float(value, digits=4)
    text = str(value).strip()
    if len(text) > 40:
        return f"{text[:37].rstrip()}..."
    return text


def _to_binary_array(
    y_true: pd.Series | np.ndarray[Any, Any] | list[Any], positive_label: Any
) -> np.ndarray[Any, Any]:
    pos_str = str(positive_label)
    return np.asarray(
        [1 if (val == positive_label or str(val) == pos_str) else 0 for val in y_true],
        dtype=np.int32,
    )


def build_binary_threshold_curve(
    y_true: pd.Series | np.ndarray[Any, Any] | list[Any],
    y_proba_pos: pd.Series | np.ndarray[Any, Any] | list[Any],
    positive_label: Any,
    negative_label: Any,
) -> dict[str, Any] | None:
    """Evaluate 21 decision thresholds for binary probabilistic classification."""
    y_bin = _to_binary_array(y_true, positive_label)
    probs = np.asarray(y_proba_pos, dtype=np.float64).ravel()
    if y_bin.size == 0 or y_bin.size != probs.size:
        return None
    if not bool(np.all(np.isfinite(probs))):
        return None

    total = int(y_bin.size)
    points: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_threshold = 0.50

    for thresh in _BINARY_THRESHOLDS:
        preds = (probs >= thresh).astype(np.int32)
        tp = int(np.sum((preds == 1) & (y_bin == 1)))
        fp = int(np.sum((preds == 1) & (y_bin == 0)))
        tn = int(np.sum((preds == 0) & (y_bin == 0)))
        fn = int(np.sum((preds == 0) & (y_bin == 1)))

        precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
        recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
        f1 = (
            round((2.0 * precision * recall) / (precision + recall), 4)
            if (precision + recall) > 0.0
            else 0.0
        )
        positive_rate = round((tp + fp) / total, 4)

        points.append(
            {
                "threshold": round(float(thresh), 2),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "positive_rate": positive_rate,
            }
        )

        if f1 > best_f1 or (
            math.isclose(f1, best_f1, abs_tol=1e-9)
            and abs(thresh - 0.50) < abs(best_threshold - 0.50)
        ):
            best_f1 = f1
            best_threshold = round(float(thresh), 2)

    return {
        "positive_label": str(positive_label),
        "negative_label": str(negative_label),
        "optimal_f1_threshold": best_threshold,
        "points": points,
    }


def build_binary_calibration(
    y_true: pd.Series | np.ndarray[Any, Any] | list[Any],
    y_proba_pos: pd.Series | np.ndarray[Any, Any] | list[Any],
    positive_label: Any,
) -> dict[str, Any] | None:
    """Compute quantile calibration curve and Brier score for binary classification."""
    y_bin = _to_binary_array(y_true, positive_label)
    probs = np.asarray(y_proba_pos, dtype=np.float64).ravel()
    if y_bin.size < 10 or y_bin.size != probs.size:
        return None
    if len(np.unique(y_bin)) < 2:
        return None
    if not bool(np.all(np.isfinite(probs))):
        return None

    clipped = np.clip(probs, 0.0, 1.0)
    n_bins = min(10, max(2, int(y_bin.size) // 5))
    try:
        fraction_pos, mean_pred = calibration_curve(
            y_bin,
            clipped,
            n_bins=n_bins,
            strategy="quantile",
        )
        brier = round(float(brier_score_loss(y_bin, clipped)), 4)
    except ValueError:
        return None

    bins = [
        {
            "mean_predicted": round(float(mp), 4),
            "fraction_positive": round(float(fp), 4),
        }
        for mp, fp in zip(mean_pred, fraction_pos, strict=True)
        if math.isfinite(float(mp)) and math.isfinite(float(fp))
    ]
    if not bins:
        return None

    return {
        "brier_score": brier,
        "n_bins": len(bins),
        "strategy": "quantile",
        "bins": bins,
    }


def build_top_errors(
    x_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray[Any, Any] | list[Any],
    y_pred: pd.Series | np.ndarray[Any, Any] | list[Any],
    task_type: Literal["classification", "regression"],
    top_feature_names: list[str],
    *,
    y_proba: np.ndarray[Any, Any] | None = None,
    classes: list[str] | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Collect up to 20 worst held-out misclassifications or largest regression residuals."""
    n_rows = int(len(x_test))
    if n_rows == 0 or len(y_test) != n_rows or len(y_pred) != n_rows:
        return []

    context_cols = [
        col for col in top_feature_names[:_MAX_CONTEXT_FEATURES] if col in x_test.columns
    ]
    if len(context_cols) < _MAX_CONTEXT_FEATURES:
        for col in x_test.columns:
            col_name = str(col)
            if col_name not in context_cols:
                context_cols.append(col_name)
            if len(context_cols) >= _MAX_CONTEXT_FEATURES:
                break

    indices = list(x_test.index)
    y_true_list = list(y_test)
    y_pred_list = list(y_pred)

    def _row_idx_val(pos: int) -> int:
        raw_idx = indices[pos]
        if isinstance(raw_idx, (int, np.integer)):
            return int(raw_idx)
        return pos

    def _row_features(pos: int) -> dict[str, str | int | float | bool | None]:
        return {col: _format_cell_value(x_test[col].iloc[pos]) for col in context_cols}

    if task_type == "classification":
        class_to_col: dict[str, int] = (
            {str(lbl): idx for idx, lbl in enumerate(classes)} if classes else {}
        )
        proba_ok = (
            y_proba is not None
            and isinstance(y_proba, np.ndarray)
            and y_proba.ndim == 2
            and y_proba.shape[0] == n_rows
        )

        candidates: list[tuple[float, int, dict[str, Any]]] = []
        for pos in range(n_rows):
            actual_str = str(y_true_list[pos])
            pred_str = str(y_pred_list[pos])
            if actual_str == pred_str:
                continue

            confidence: float | None = None
            if proba_ok and y_proba is not None:
                if pred_str in class_to_col and class_to_col[pred_str] < y_proba.shape[1]:
                    confidence = _safe_float(y_proba[pos, class_to_col[pred_str]], digits=4)
                else:
                    confidence = _safe_float(np.max(y_proba[pos]), digits=4)

            row_idx = _row_idx_val(pos)
            sort_conf = -(confidence if confidence is not None else -1.0)
            candidates.append(
                (
                    sort_conf,
                    row_idx,
                    {
                        "row_index": row_idx,
                        "actual": actual_str,
                        "predicted": pred_str,
                        "confidence": confidence,
                        "features": _row_features(pos),
                    },
                )
            )

        candidates.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in candidates[:limit]]

    reg_candidates: list[tuple[float, int, dict[str, Any]]] = []
    for pos in range(n_rows):
        actual_num = _safe_float(y_true_list[pos], digits=4)
        pred_num = _safe_float(y_pred_list[pos], digits=4)
        if actual_num is None or pred_num is None:
            continue
        residual = round(actual_num - pred_num, 4)
        abs_error = round(abs(residual), 4)
        row_idx = _row_idx_val(pos)
        reg_candidates.append(
            (
                -abs_error,
                row_idx,
                {
                    "row_index": row_idx,
                    "actual": actual_num,
                    "predicted": pred_num,
                    "residual": residual,
                    "abs_error": abs_error,
                    "features": _row_features(pos),
                },
            )
        )

    reg_candidates.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in reg_candidates[:limit]]


def build_feature_bounds(
    x_train: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, dict[str, Any]]:
    """Compute compact training-only feature bounds for zero-leakage What-If & diagnostics."""
    bounds: dict[str, dict[str, Any]] = {}

    for col in numeric_features:
        if col not in x_train.columns:
            continue
        series = pd.to_numeric(x_train[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        clean = series.dropna().to_numpy(dtype=np.float64)
        if clean.size == 0:
            bounds[col] = {
                "type": "numeric",
                "min": None,
                "p05": None,
                "median": None,
                "p95": None,
                "max": None,
                "std": None,
                "is_integer": False,
            }
            continue

        is_int = bool(np.all(np.isclose(clean, np.round(clean), rtol=0.0, atol=1e-6)))
        std_val = float(np.std(clean, ddof=1)) if clean.size > 1 else 0.0
        bounds[col] = {
            "type": "numeric",
            "min": _safe_float(np.min(clean), digits=4),
            "p05": _safe_float(np.quantile(clean, 0.05), digits=4),
            "median": _safe_float(np.quantile(clean, 0.50), digits=4),
            "p95": _safe_float(np.quantile(clean, 0.95), digits=4),
            "max": _safe_float(np.max(clean), digits=4),
            "std": _safe_float(std_val, digits=4),
            "is_integer": is_int,
        }

    for col in categorical_features:
        if col not in x_train.columns:
            continue
        non_null = x_train[col].dropna()
        if non_null.empty:
            bounds[col] = {"type": "categorical", "top_values": []}
            continue
        cleaned_vals = non_null.map(lambda val: str(val).strip())
        cleaned_vals = cleaned_vals[cleaned_vals != ""]
        if cleaned_vals.empty:
            bounds[col] = {"type": "categorical", "top_values": []}
            continue
        top_vals = [
            (f"{lbl[:57].rstrip()}..." if len(lbl) > 60 else lbl)
            for lbl in (str(k) for k in cleaned_vals.value_counts().index[:_MAX_TOP_CATEGORIES])
        ]
        bounds[col] = {"type": "categorical", "top_values": top_vals}

    return bounds
