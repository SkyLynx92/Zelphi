"""Pure-NumPy finite-sample Split-Conformal calibration and inference utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

CONFORMAL_LEVELS: tuple[float, ...] = (0.80, 0.90, 0.95)
_VALID_LEVEL_KEYS: frozenset[str] = frozenset({"0.80", "0.90", "0.95"})
_MIN_LEVEL_KEY: dict[str, int] = {"0.80": 4, "0.90": 9, "0.95": 19}


def format_level_key(level: float) -> str:
    """Format a supported conformal confidence level (0.80, 0.90, 0.95) into its dict key."""
    key = f"{float(level):.2f}"
    if key not in _VALID_LEVEL_KEYS:
        raise ValueError(f"Unsupported conformal confidence level: {level!r}")
    return key


def min_samples_for_level(level: float) -> int:
    """Return minimum held-out sample size required for finite-sample conformal guarantees."""
    key = format_level_key(level)
    alpha = 1.0 - float(key)
    return int(math.ceil(round(float(key) / alpha, 9)))


def finite_sample_q_level(n: int, level: float) -> float | None:
    """Compute exact split-conformal quantile level ceil((n + 1) * (1 - alpha)) / n."""
    if n <= 0:
        return None
    alpha = 1.0 - float(level)
    k = math.ceil(round((n + 1) * (1.0 - alpha), 9))
    q_level = float(k) / float(n)
    if q_level > 1.0:
        return None
    return q_level


def build_regression_conformal(
    y_true: Sequence[Any] | np.ndarray[Any, Any],
    y_pred: Sequence[Any] | np.ndarray[Any, Any],
    *,
    non_exchangeable_warning: bool = False,
) -> dict[str, Any]:
    """Compute finite-sample residual split-conformal calibration across 80/90/95% levels."""
    yt_arr = np.asarray(y_true, dtype=np.float64).ravel()
    yp_arr = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt_arr.shape != yp_arr.shape:
        n = 0
        yt_valid = np.empty(0, dtype=np.float64)
        yp_valid = np.empty(0, dtype=np.float64)
    else:
        finite_mask = np.isfinite(yt_arr) & np.isfinite(yp_arr)
        yt_valid = yt_arr[finite_mask]
        yp_valid = yp_arr[finite_mask]
        n = int(len(yt_valid))

    scale_denom: float | None = None
    scale_ref: str | None = None
    if n >= 2:
        iqr = float(np.quantile(yt_valid, 0.75) - np.quantile(yt_valid, 0.25))
        std = float(np.std(yt_valid, ddof=0))
        if iqr > 1e-9:
            scale_denom = iqr
            scale_ref = "iqr"
        elif std > 1e-9:
            scale_denom = std
            scale_ref = "std"

    scores = np.abs(yt_valid - yp_valid) if n > 0 else np.empty(0, dtype=np.float64)
    levels: dict[str, dict[str, Any]] = {}
    for lvl in CONFORMAL_LEVELS:
        key = format_level_key(lvl)
        min_req = _MIN_LEVEL_KEY[key]
        q_lvl = finite_sample_q_level(n, lvl)
        if q_lvl is None or n == 0:
            levels[key] = {
                "level": lvl,
                "available": False,
                "min_samples_required": min_req,
                "q_hat": None,
                "avg_interval_width": None,
                "calibration_coverage": None,
                "relative_width_pct": None,
            }
        else:
            q_hat = float(np.quantile(scores, q_lvl, method="higher"))
            width = 2.0 * q_hat
            cov = float(np.mean(scores <= (q_hat + 1e-12)))
            rel_pct = round((width / scale_denom) * 100.0, 2) if scale_denom is not None else None
            levels[key] = {
                "level": lvl,
                "available": True,
                "min_samples_required": min_req,
                "q_hat": round(q_hat, 6),
                "avg_interval_width": round(width, 6),
                "calibration_coverage": round(cov, 4),
                "relative_width_pct": rel_pct,
            }

    any_available = any(bool(entry["available"]) for entry in levels.values())
    chrono_warning = (
        "Chronological time-series residuals are non-exchangeable; split-conformal intervals "
        "reflect unshuffled tail-window errors and assume stationary residual scale."
        if non_exchangeable_warning
        else None
    )
    unavail_reason = (
        None
        if any_available
        else (
            f"Held-out calibration split has {n} row(s); at least 4 are required for "
            "80% split-conformal intervals."
        )
    )
    return {
        "method": "split_conformal_residual",
        "task_type": "regression",
        "available": any_available,
        "unavailable_reason": unavail_reason,
        "calibration_n": n,
        "scale_reference": scale_ref,
        "non_exchangeable_warning": bool(non_exchangeable_warning),
        "warning": chrono_warning,
        "levels": levels,
    }


def _unavailable_classification_conformal(reason: str, calibration_n: int = 0) -> dict[str, Any]:
    levels: dict[str, dict[str, Any]] = {}
    for lvl in CONFORMAL_LEVELS:
        key = format_level_key(lvl)
        levels[key] = {
            "level": lvl,
            "available": False,
            "min_samples_required": _MIN_LEVEL_KEY[key],
            "q_hat": None,
            "prob_threshold": None,
            "calibration_coverage": None,
            "avg_set_size": None,
            "singleton_rate": None,
            "ambiguous_rate": None,
            "empty_set_rate": None,
        }
    return {
        "method": "split_conformal_lac",
        "task_type": "classification",
        "available": False,
        "unavailable_reason": reason,
        "calibration_n": calibration_n,
        "non_exchangeable_warning": False,
        "warning": None,
        "levels": levels,
    }


def build_classification_conformal(
    y_true: Sequence[Any] | np.ndarray[Any, Any],
    y_proba: np.ndarray[Any, Any] | None,
    est_classes: Sequence[str] | None,
) -> dict[str, Any]:
    """Compute finite-sample LAC split-conformal prediction-set calibration."""
    if y_proba is None or est_classes is None or len(est_classes) < 2:
        return _unavailable_classification_conformal(
            "Winning classifier does not expose calibrated class probabilities."
        )

    proba_arr = np.asarray(y_proba, dtype=np.float64)
    yt_str = [str(v) for v in y_true]
    if proba_arr.ndim != 2 or proba_arr.shape[0] != len(yt_str):
        return _unavailable_classification_conformal(
            "Winning classifier does not expose calibrated class probabilities."
        )
    if proba_arr.shape[1] != len(est_classes):
        return _unavailable_classification_conformal(
            "Winning classifier does not expose calibrated class probabilities."
        )

    class_to_idx = {str(lbl): idx for idx, lbl in enumerate(est_classes)}
    valid_indices = [
        idx
        for idx, lbl in enumerate(yt_str)
        if lbl in class_to_idx and bool(np.all(np.isfinite(proba_arr[idx])))
    ]
    n = len(valid_indices)
    if n == 0:
        return _unavailable_classification_conformal(
            "Winning classifier does not expose calibrated class probabilities."
        )

    proba_valid = proba_arr[valid_indices]
    true_col_idx = np.asarray([class_to_idx[yt_str[idx]] for idx in valid_indices], dtype=int)
    scores = 1.0 - proba_valid[np.arange(n), true_col_idx]

    levels: dict[str, dict[str, Any]] = {}
    for lvl in CONFORMAL_LEVELS:
        key = format_level_key(lvl)
        min_req = _MIN_LEVEL_KEY[key]
        q_lvl = finite_sample_q_level(n, lvl)
        if q_lvl is None:
            levels[key] = {
                "level": lvl,
                "available": False,
                "min_samples_required": min_req,
                "q_hat": None,
                "prob_threshold": None,
                "calibration_coverage": None,
                "avg_set_size": None,
                "singleton_rate": None,
                "ambiguous_rate": None,
                "empty_set_rate": None,
            }
        else:
            q_hat = float(np.quantile(scores, q_lvl, method="higher"))
            cutoff = 1.0 - q_hat
            prob_threshold = round(max(0.0, cutoff), 6)
            in_set = proba_valid >= (cutoff - 1e-12)
            set_sizes = np.sum(in_set, axis=1)
            cov = float(np.mean(scores <= (q_hat + 1e-12)))
            levels[key] = {
                "level": lvl,
                "available": True,
                "min_samples_required": min_req,
                "q_hat": round(q_hat, 6),
                "prob_threshold": prob_threshold,
                "calibration_coverage": round(cov, 4),
                "avg_set_size": round(float(np.mean(set_sizes)), 4),
                "singleton_rate": round(float(np.mean(set_sizes == 1)), 4),
                "ambiguous_rate": round(float(np.mean(set_sizes > 1)), 4),
                "empty_set_rate": round(float(np.mean(set_sizes == 0)), 4),
            }

    any_available = any(bool(entry["available"]) for entry in levels.values())
    unavail_reason = (
        None
        if any_available
        else (
            f"Held-out calibration split has {n} row(s); at least 4 are required for "
            "80% split-conformal prediction sets."
        )
    )
    return {
        "method": "split_conformal_lac",
        "task_type": "classification",
        "available": any_available,
        "unavailable_reason": unavail_reason,
        "calibration_n": n,
        "non_exchangeable_warning": False,
        "warning": None,
        "levels": levels,
    }


def resolve_conformal_level_entry(
    conformal_meta: dict[str, Any] | None,
    confidence_level: float = 0.9,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate conformal metadata availability for a requested confidence level."""
    if not isinstance(conformal_meta, dict):
        return (
            None,
            "Conformal uncertainty calibration is unavailable for this experiment; "
            "retrain to calibrate intervals or prediction sets.",
        )

    try:
        key = format_level_key(confidence_level)
        min_req_default = min_samples_for_level(confidence_level)
    except ValueError:
        return None, f"Unsupported conformal confidence level: {confidence_level!r}."

    levels = conformal_meta.get("levels")
    level_entry = levels.get(key) if isinstance(levels, dict) else None
    cal_n = int(conformal_meta.get("calibration_n") or 0)

    if not conformal_meta.get("available"):
        reason = str(
            conformal_meta.get("unavailable_reason")
            or f"Conformal calibration unavailable (held-out calibration rows: {cal_n})."
        )
        return None, reason

    if not isinstance(level_entry, dict) or not level_entry.get("available"):
        min_req = (
            int(level_entry.get("min_samples_required") or min_req_default)
            if isinstance(level_entry, dict)
            else min_req_default
        )
        pct = int(round(float(confidence_level) * 100))
        return (
            None,
            f"Requires at least {min_req} held-out test rows for {pct}% conformal "
            f"calibration (current: {cal_n}).",
        )

    return level_entry, None


def build_single_conformal_output(
    conformal_meta: dict[str, Any] | None,
    *,
    task_type: str,
    confidence_level: float = 0.9,
    predicted_value: Any = None,
    probabilities: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Build single-row calibrated conformal output without extra pipeline evaluations."""
    if not isinstance(conformal_meta, dict):
        return None

    cal_n = int(conformal_meta.get("calibration_n") or 0)
    non_exch = bool(conformal_meta.get("non_exchangeable_warning", False))
    base_warn = str(conformal_meta["warning"]) if conformal_meta.get("warning") else None

    level_entry, unavail_reason = resolve_conformal_level_entry(conformal_meta, confidence_level)
    if level_entry is None:
        return {
            "confidence_level": float(confidence_level),
            "available": False,
            "calibration_n": cal_n,
            "non_exchangeable_warning": non_exch,
            "warning": unavail_reason,
            "lower": None,
            "upper": None,
            "half_width": None,
            "prediction_set": None,
            "set_size": None,
            "is_singleton": None,
            "needs_review": None,
            "prob_threshold": None,
        }

    q_hat = float(level_entry["q_hat"])
    if task_type == "regression":
        pred_num = float(predicted_value)
        return {
            "confidence_level": float(confidence_level),
            "available": True,
            "calibration_n": cal_n,
            "non_exchangeable_warning": non_exch,
            "warning": base_warn,
            "lower": round(pred_num - q_hat, 6),
            "upper": round(pred_num + q_hat, 6),
            "half_width": round(q_hat, 6),
            "prediction_set": None,
            "set_size": None,
            "is_singleton": None,
            "needs_review": None,
            "prob_threshold": None,
        }

    if not isinstance(probabilities, list) or not probabilities:
        return {
            "confidence_level": float(confidence_level),
            "available": False,
            "calibration_n": cal_n,
            "non_exchangeable_warning": non_exch,
            "warning": "Classifier probabilities unavailable for conformal set construction.",
            "lower": None,
            "upper": None,
            "half_width": None,
            "prediction_set": None,
            "set_size": None,
            "is_singleton": None,
            "needs_review": None,
            "prob_threshold": None,
        }

    cutoff = 1.0 - q_hat
    prob_threshold = float(level_entry["prob_threshold"])
    pred_set = [
        str(entry["label"])
        for entry in probabilities
        if float(entry["probability"]) >= (cutoff - 1e-12)
    ]
    set_size = len(pred_set)
    is_singleton = bool(set_size == 1)
    needs_review = bool(set_size != 1)
    warning = base_warn
    if set_size == 0:
        warning = (
            "Empty conformal prediction set: all class probabilities fell below the calibrated "
            "threshold (potential out-of-distribution or low-confidence input; review recommended)."
        )

    return {
        "confidence_level": float(confidence_level),
        "available": True,
        "calibration_n": cal_n,
        "non_exchangeable_warning": non_exch,
        "warning": warning,
        "lower": None,
        "upper": None,
        "half_width": None,
        "prediction_set": pred_set,
        "set_size": set_size,
        "is_singleton": is_singleton,
        "needs_review": needs_review,
        "prob_threshold": prob_threshold,
    }


def build_batch_conformal_columns(
    conformal_meta: dict[str, Any] | None,
    *,
    task_type: str,
    confidence_level: float,
    preds: np.ndarray[Any, Any],
    proba: np.ndarray[Any, Any] | None = None,
    classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute vectorized batch conformal columns for a scored chunk."""
    level_entry, _ = resolve_conformal_level_entry(conformal_meta, confidence_level)
    if level_entry is None:
        return {}

    q_hat = float(level_entry["q_hat"])
    if task_type == "regression":
        preds_f = np.asarray(preds, dtype=np.float64)
        return {
            "conformal_lower": np.round(preds_f - q_hat, 6),
            "conformal_upper": np.round(preds_f + q_hat, 6),
        }

    if proba is None or classes is None:
        return {}
    proba_arr = np.asarray(proba, dtype=np.float64)
    if proba_arr.ndim != 2 or proba_arr.shape[1] != len(classes):
        return {}

    cutoff = 1.0 - q_hat
    in_set = proba_arr >= (cutoff - 1e-12)
    class_list = [str(c) for c in classes]

    sets_col: list[str] = []
    sizes_col: list[int] = []
    review_col: list[bool] = []
    for row_mask in in_set:
        idxs = np.flatnonzero(row_mask)
        lbls = [class_list[int(j)] for j in idxs]
        sz = len(lbls)
        sets_col.append("|".join(lbls))
        sizes_col.append(sz)
        review_col.append(sz != 1)

    return {
        "conformal_set": sets_col,
        "conformal_set_size": sizes_col,
        "needs_review": review_col,
    }
