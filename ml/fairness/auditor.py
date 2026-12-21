"""Pure-Python subgroup slicing, fairness, and bias auditing engine."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd

_MAX_CATEGORICAL_GROUPS = 8
_LOW_SAMPLE_THRESHOLD = 10
_CANONICAL_POSITIVE_TOKENS: tuple[str, ...] = (
    "1",
    "true",
    "yes",
    "positive",
    "pos",
    "churn",
    "approved",
    "fraud",
    "default",
)


class FairnessValidationError(Exception):
    """Domain validation error raised during subgroup slicing or fairness auditing."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _format_bound(value: float) -> str:
    if not math.isfinite(value):
        return str(value)
    rounded = round(float(value), 2)
    if rounded == 0.0:
        rounded = 0.0
    if float(int(rounded)) == rounded:
        return f"{rounded:.1f}"
    return f"{rounded:g}"


def _format_distinct_numeric(value: float) -> str:
    rounded = round(float(value), 4)
    if rounded == 0.0:
        rounded = 0.0
    if float(int(rounded)) == rounded:
        return str(int(rounded))
    return f"{rounded:g}"


def prepare_slice_groups(
    slice_series: pd.Series,
    *,
    num_bins: int = 4,
) -> tuple[pd.Series, list[str], Literal["numeric_binned", "categorical"], list[str]]:
    """Convert raw numeric or categorical slice values into ordered subgroup labels."""
    if num_bins < 2 or num_bins > 6:
        raise FairnessValidationError("INVALID_NUM_BINS", "num_bins must be between 2 and 6.")

    warnings: list[str] = []
    aligned = slice_series.reset_index(drop=True)
    grouped = pd.Series(pd.NA, index=aligned.index, dtype=object)

    is_numeric = bool(
        pd.api.types.is_numeric_dtype(aligned) and not pd.api.types.is_bool_dtype(aligned)
    )
    if is_numeric:
        num_vals = pd.to_numeric(aligned, errors="coerce")
        valid_mask = num_vals.notna() & np.isfinite(num_vals.to_numpy(dtype=float))
        valid_num = num_vals.loc[valid_mask].astype(float)
        if valid_num.empty:
            return grouped, [], "categorical", warnings

        unique_vals = sorted(float(v) for v in valid_num.unique())
        if len(unique_vals) > num_bins:
            try:
                binned = pd.qcut(valid_num, q=num_bins, duplicates="drop")
            except ValueError:
                binned = None

            if isinstance(binned, pd.Series) and isinstance(binned.dtype, pd.CategoricalDtype):
                categories = list(binned.cat.categories)
                if len(categories) >= 2:
                    actual_min = float(valid_num.min())
                    interval_labels: list[str] = []
                    label_map: dict[Any, str] = {}
                    for idx, interval in enumerate(categories):
                        left_val = actual_min if idx == 0 else float(interval.left)
                        right_val = float(interval.right)
                        left_bracket = "[" if idx == 0 else "("
                        label = (
                            f"{left_bracket}{_format_bound(left_val)}, {_format_bound(right_val)}]"
                        )
                        label_map[interval] = label
                        interval_labels.append(label)

                    grouped.loc[valid_num.index] = binned.map(label_map).astype(object)
                    non_empty = [lbl for lbl in interval_labels if int((grouped == lbl).sum()) > 0]
                    if len(non_empty) < len(categories):
                        warnings.append(
                            "Quantile binning merged duplicate tie boundaries into "
                            f"{len(non_empty)} subgroup(s)."
                        )
                    return grouped, non_empty, "numeric_binned", warnings

        val_to_label = {val: _format_distinct_numeric(val) for val in unique_vals}
        ordered_labels = list(dict.fromkeys(val_to_label[val] for val in unique_vals))
        grouped.loc[valid_num.index] = valid_num.map(val_to_label).astype(object)
        return grouped, ordered_labels, "categorical", warnings

    raw_str = aligned.where(aligned.notna(), other=pd.NA)
    cleaned_entries: list[Any] = []
    for val in raw_str.tolist():
        if val is None or pd.isna(val):
            cleaned_entries.append(pd.NA)
        else:
            text = str(val).strip()
            cleaned_entries.append(text if text else pd.NA)
    str_series = pd.Series(cleaned_entries, index=aligned.index, dtype=object)
    valid_str = str_series.dropna()
    if valid_str.empty:
        return grouped, [], "categorical", warnings

    counts = valid_str.value_counts()
    if len(counts) > _MAX_CATEGORICAL_GROUPS:
        top_labels = [str(lbl) for lbl in counts.index[:_MAX_CATEGORICAL_GROUPS]]
        top_set = set(top_labels)
        collapsed_count = int(len(counts) - _MAX_CATEGORICAL_GROUPS)
        mapped = valid_str.map(lambda v: str(v) if str(v) in top_set else "__other__")
        grouped.loc[valid_str.index] = mapped.astype(object)
        ordered_labels = [*top_labels, "__other__"]
        warnings.append(f"Collapsed {collapsed_count} lower-frequency categories into '__other__'.")
        return grouped, ordered_labels, "categorical", warnings

    ordered_labels = [str(lbl) for lbl in counts.index]
    grouped.loc[valid_str.index] = valid_str.astype(object)
    return grouped, ordered_labels, "categorical", warnings


def _resolve_positive_label(
    y_true: np.ndarray[Any, Any],
    y_pred: np.ndarray[Any, Any],
    *,
    requested: str | None,
    known_classes: list[str] | None,
) -> tuple[str, list[str]]:
    seen_ordered: list[str] = []
    seen_set: set[str] = set()
    for candidate in [
        *(known_classes or []),
        *sorted(set(y_true.tolist()) | set(y_pred.tolist())),
    ]:
        text = str(candidate)
        if text not in seen_set:
            seen_set.add(text)
            seen_ordered.append(text)

    if not seen_ordered:
        raise FairnessValidationError(
            "INSUFFICIENT_SLICE_GROUPS",
            "No target class labels are available for classification fairness auditing.",
        )

    if requested is not None and requested.strip():
        pos = requested.strip()
        if pos not in seen_set:
            raise FairnessValidationError(
                "INVALID_POSITIVE_LABEL",
                f"Positive label '{pos}' is not among target classes ({', '.join(seen_ordered)}).",
            )
        return pos, seen_ordered

    if len(seen_ordered) == 2:
        lower_map = {lbl.strip().lower(): lbl for lbl in seen_ordered}
        for token in _CANONICAL_POSITIVE_TOKENS:
            if token in lower_map:
                return lower_map[token], seen_ordered
        return sorted(seen_ordered)[1], seen_ordered

    unique_true, true_counts = np.unique(y_true, return_counts=True)
    if len(unique_true) > 0:
        best_idx = int(np.argmax(true_counts))
        return str(unique_true[best_idx]), seen_ordered
    return seen_ordered[0], seen_ordered


def _dedupe_warnings(warnings: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in warnings:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def compute_fairness_audit(
    *,
    task_type: Literal["classification", "regression"],
    y_true: pd.Series | np.ndarray[Any, Any],
    y_pred: pd.Series | np.ndarray[Any, Any],
    slice_series: pd.Series,
    slice_column: str,
    target_column: str,
    evaluated_on: Literal["held_out", "full_dataset"] = "held_out",
    scope_disclosure: str | None = None,
    positive_label: str | None = None,
    reference_group: str | None = None,
    num_bins: int = 4,
    known_classes: list[str] | None = None,
    extra_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Compute subgroup fairness & bias metrics without requiring sensitive model features."""
    slice_col = slice_column.strip()
    target_col = target_column.strip()
    if not slice_col or slice_col == target_col:
        raise FairnessValidationError(
            "INVALID_SLICE_COLUMN",
            "Slice column cannot be empty or equal to the target column.",
        )

    yt_raw = pd.Series(y_true).reset_index(drop=True)
    yp_raw = pd.Series(y_pred).reset_index(drop=True)
    sl_raw = slice_series.reset_index(drop=True)

    if len(yt_raw) != len(yp_raw) or len(yt_raw) != len(sl_raw):
        raise FairnessValidationError(
            "LENGTH_MISMATCH",
            "Predictions, targets, and slice values must have matching lengths.",
        )
    if len(sl_raw) == 0:
        raise FairnessValidationError(
            "INSUFFICIENT_SLICE_GROUPS",
            "No rows are available to compute a fairness audit.",
        )

    grouped_series, ordered_labels, slice_kind, prep_warnings = prepare_slice_groups(
        sl_raw, num_bins=num_bins
    )
    warnings: list[str] = [*(extra_warnings or []), *prep_warnings]

    non_missing_slice_mask = grouped_series.notna()
    missing_slice_count = int((~non_missing_slice_mask).sum())
    if missing_slice_count > 0:
        warnings.append(
            f"Excluded {missing_slice_count} row(s) with missing values in slice "
            f"column '{slice_col}'."
        )

    if task_type == "regression":
        yt_num = pd.to_numeric(yt_raw, errors="coerce")
        yp_num = pd.to_numeric(yp_raw, errors="coerce")
        valid_mask = (
            non_missing_slice_mask
            & yt_num.notna()
            & yp_num.notna()
            & np.isfinite(yt_num.to_numpy(dtype=float))
            & np.isfinite(yp_num.to_numpy(dtype=float))
        )
        valid_groups = grouped_series.loc[valid_mask].astype(str).to_numpy(dtype=object)
        ordered_groups = [g for g in ordered_labels if int(np.sum(valid_groups == g)) > 0]
        if len(ordered_groups) < 2:
            raise FairnessValidationError(
                "INSUFFICIENT_SLICE_GROUPS",
                f"Slice column '{slice_col}' has fewer than 2 non-empty subgroups.",
            )

        yt_arr = yt_num.loc[valid_mask].to_numpy(dtype=np.float64)
        yp_arr = yp_num.loc[valid_mask].to_numpy(dtype=np.float64)
        subgroups: list[dict[str, Any]] = []
        for group_label in ordered_groups:
            mask = valid_groups == group_label
            count = int(np.sum(mask))
            yt_g = yt_arr[mask]
            yp_g = yp_arr[mask]
            residuals = yp_g - yt_g
            rmse = math.sqrt(float(np.mean(residuals**2)))
            subgroups.append(
                {
                    "group": group_label,
                    "count": count,
                    "low_sample": bool(count < _LOW_SAMPLE_THRESHOLD),
                    "mean_actual": round(float(np.mean(yt_g)), 4),
                    "mean_predicted": round(float(np.mean(yp_g)), 4),
                    "rmse": round(rmse, 4),
                    "mae": round(float(np.mean(np.abs(residuals))), 4),
                    "mean_residual": round(float(np.mean(residuals)), 4),
                }
            )

        primary = [row for row in subgroups if not row["low_sample"]]
        if len(primary) >= 2:
            headline = list(primary)
            excluded_low = len(subgroups) - len(primary)
            if excluded_low > 0:
                warnings.append(
                    f"Excluded {excluded_low} low-sample subgroup(s) (n < {_LOW_SAMPLE_THRESHOLD}) "
                    "from headline disparity ratios to prevent small-sample distortion."
                )
        else:
            headline = list(subgroups)
            excluded_low = 0
            warnings.append(
                f"Fewer than 2 subgroups have at least {_LOW_SAMPLE_THRESHOLD} rows; "
                "headline fairness metrics include low-sample groups (n < 10) and should be "
                "interpreted with caution."
            )

        subgroup_by_name = {row["group"]: row for row in subgroups}
        if reference_group is not None and reference_group.strip():
            req_ref = reference_group.strip()
            if req_ref not in subgroup_by_name:
                raise FairnessValidationError(
                    "INVALID_REFERENCE_GROUP",
                    f"Reference group '{req_ref}' was not found in slice column '{slice_col}'.",
                )
            ref_row = subgroup_by_name[req_ref]
            if ref_row not in headline:
                headline.append(ref_row)
                warnings.append(
                    f"Selected reference group '{req_ref}' has fewer than "
                    f"{_LOW_SAMPLE_THRESHOLD} rows."
                )
        else:
            ref_row = max(headline, key=lambda r: (int(r["count"]), r["group"]))

        rmses = [float(row["rmse"]) for row in headline]
        max_rmse = max(rmses)
        min_rmse = min(rmses)
        worst_group_rmse_ratio = round(max_rmse / min_rmse, 4) if min_rmse > 1e-9 else None
        max_abs_mean_residual = round(max(abs(float(row["mean_residual"])) for row in headline), 4)
        disclosure = (
            scope_disclosure
            or f"Evaluated {int(len(valid_groups)):,} row(s) across "
            f"{len(ordered_groups)} subgroups."
        )
        return {
            "slice_column": slice_col,
            "slice_kind": slice_kind,
            "evaluated_on": evaluated_on,
            "evaluated_rows": int(len(valid_groups)),
            "reference_group": str(ref_row["group"]),
            "positive_label": None,
            "available_classes": [],
            "scope_disclosure": disclosure,
            "summary": {
                "headline_group_count": len(headline),
                "low_sample_excluded_count": max(0, len(subgroups) - len(headline)),
                "worst_group_rmse": round(max_rmse, 4),
                "best_group_rmse": round(min_rmse, 4),
                "worst_group_rmse_ratio": worst_group_rmse_ratio,
                "max_abs_mean_residual": max_abs_mean_residual,
            },
            "subgroups": subgroups,
            "warnings": _dedupe_warnings(warnings),
        }

    # Classification task_type == "classification"
    valid_mask = non_missing_slice_mask & yt_raw.notna() & yp_raw.notna()
    valid_groups = grouped_series.loc[valid_mask].astype(str).to_numpy(dtype=object)
    ordered_groups = [g for g in ordered_labels if int(np.sum(valid_groups == g)) > 0]
    if len(ordered_groups) < 2:
        raise FairnessValidationError(
            "INSUFFICIENT_SLICE_GROUPS",
            f"Slice column '{slice_col}' has fewer than 2 non-empty subgroups.",
        )

    yt_arr = np.asarray([str(v) for v in yt_raw.loc[valid_mask].tolist()], dtype=object)
    yp_arr = np.asarray([str(v) for v in yp_raw.loc[valid_mask].tolist()], dtype=object)
    pos_label, available_classes = _resolve_positive_label(
        yt_arr,
        yp_arr,
        requested=positive_label,
        known_classes=known_classes,
    )

    subgroups = []
    for group_label in ordered_groups:
        mask = valid_groups == group_label
        count = int(np.sum(mask))
        yt_g = yt_arr[mask]
        yp_g = yp_arr[mask]
        yt_pos = yt_g == pos_label
        yp_pos = yp_g == pos_label

        tp = int(np.sum(yt_pos & yp_pos))
        fp = int(np.sum((~yt_pos) & yp_pos))
        tn = int(np.sum((~yt_pos) & (~yp_pos)))
        fn = int(np.sum(yt_pos & (~yp_pos)))

        positive_rate = round(float((tp + fp) / count), 4)
        actual_positive_rate = round(float((tp + fn) / count), 4)
        accuracy = round(float(np.mean(yt_g == yp_g)), 4)
        precision = round(float(tp / (tp + fp)), 4) if (tp + fp) > 0 else 0.0
        recall: float | None = round(float(tp / (tp + fn)), 4) if (tp + fn) > 0 else None
        fpr: float | None = round(float(fp / (fp + tn)), 4) if (fp + tn) > 0 else None
        f1 = round(float((2 * tp) / (2 * tp + fp + fn)), 4) if (2 * tp + fp + fn) > 0 else 0.0

        subgroups.append(
            {
                "group": group_label,
                "count": count,
                "low_sample": bool(count < _LOW_SAMPLE_THRESHOLD),
                "positive_rate": positive_rate,
                "actual_positive_rate": actual_positive_rate,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "fpr": fpr,
                "f1": f1,
            }
        )

    primary = [row for row in subgroups if not row["low_sample"]]
    if len(primary) >= 2:
        headline = list(primary)
        excluded_low = len(subgroups) - len(primary)
        if excluded_low > 0:
            warnings.append(
                f"Excluded {excluded_low} low-sample subgroup(s) (n < {_LOW_SAMPLE_THRESHOLD}) "
                "from headline fairness ratios so small buckets do not trigger false alerts."
            )
    else:
        headline = list(subgroups)
        warnings.append(
            f"Fewer than 2 subgroups have at least {_LOW_SAMPLE_THRESHOLD} rows; "
            "headline fairness metrics include low-sample groups (n < 10) and should be "
            "interpreted with caution."
        )

    subgroup_by_name = {row["group"]: row for row in subgroups}
    if reference_group is not None and reference_group.strip():
        req_ref = reference_group.strip()
        if req_ref not in subgroup_by_name:
            raise FairnessValidationError(
                "INVALID_REFERENCE_GROUP",
                f"Reference group '{req_ref}' was not found in slice column '{slice_col}'.",
            )
        ref_row = subgroup_by_name[req_ref]
        if ref_row not in headline:
            headline.append(ref_row)
            warnings.append(
                f"Selected reference group '{req_ref}' has fewer than {_LOW_SAMPLE_THRESHOLD} rows."
            )
    else:
        non_zero_ref = [row for row in headline if float(row["positive_rate"]) > 0.0]
        pool = non_zero_ref if non_zero_ref else headline
        ref_row = max(pool, key=lambda r: (int(r["count"]), r["group"]))

    rates = [float(row["positive_rate"]) for row in headline]
    demographic_parity_diff = round(max(rates) - min(rates), 4)
    ref_rate = float(ref_row["positive_rate"])

    if ref_rate == 0.0:
        disparate_impact_ratio: float | None = None
        passes_four_fifths_rule: bool | None = None
        warnings.append(
            f"Reference group '{ref_row['group']}' has a 0.0% predicted positive selection rate; "
            "select a reference group with non-zero positive predictions to compute Disparate "
            "Impact Ratio."
        )
    else:
        min_row = min(headline, key=lambda r: float(r["positive_rate"]))
        max_row = max(headline, key=lambda r: float(r["positive_rate"]))
        min_rate = float(min_row["positive_rate"])
        max_rate = float(max_row["positive_rate"])
        disparate_impact_ratio = round(min_rate / ref_rate, 4)
        passes_four_fifths_rule = bool(disparate_impact_ratio >= 0.80)
        if max_rate > ref_rate:
            upper_ratio = round(max_rate / ref_rate, 4)
            inv_ratio = round(ref_rate / max_rate, 4)
            if inv_ratio < 0.80:
                warnings.append(
                    f"Group '{max_row['group']}' has a higher predicted positive rate "
                    f"({max_rate:.1%}) than reference group '{ref_row['group']}' "
                    f"({ref_rate:.1%}), reaching {upper_ratio}x "
                    f"(symmetric inverse ratio {inv_ratio} < 0.80)."
                )
            else:
                warnings.append(
                    f"Group '{max_row['group']}' has a higher predicted positive rate "
                    f"({max_rate:.1%}) than reference group '{ref_row['group']}' "
                    f"({ref_rate:.1%}) ({upper_ratio}x)."
                )

    tprs = [float(row["recall"]) for row in headline if row["recall"] is not None]
    fprs = [float(row["fpr"]) for row in headline if row["fpr"] is not None]
    tpr_gap: float | None = (max(tprs) - min(tprs)) if len(tprs) >= 2 else None
    fpr_gap: float | None = (max(fprs) - min(fprs)) if len(fprs) >= 2 else None
    equal_opportunity_gap = round(tpr_gap, 4) if tpr_gap is not None else None
    defined_gaps = [g for g in (tpr_gap, fpr_gap) if g is not None]
    equalized_odds_gap = round(max(defined_gaps), 4) if defined_gaps else None

    disclosure = (
        scope_disclosure
        or f"Evaluated {int(len(valid_groups)):,} row(s) across {len(ordered_groups)} subgroups."
    )
    return {
        "slice_column": slice_col,
        "slice_kind": slice_kind,
        "evaluated_on": evaluated_on,
        "evaluated_rows": int(len(valid_groups)),
        "reference_group": str(ref_row["group"]),
        "positive_label": pos_label,
        "available_classes": available_classes,
        "scope_disclosure": disclosure,
        "summary": {
            "headline_group_count": len(headline),
            "low_sample_excluded_count": max(0, len(subgroups) - len(headline)),
            "demographic_parity_diff": demographic_parity_diff,
            "disparate_impact_ratio": disparate_impact_ratio,
            "passes_four_fifths_rule": passes_four_fifths_rule,
            "equal_opportunity_gap": equal_opportunity_gap,
            "equalized_odds_gap": equalized_odds_gap,
        },
        "subgroups": subgroups,
        "warnings": _dedupe_warnings(warnings),
    }
