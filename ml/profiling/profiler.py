"""Deterministic dataset profiling using Pandas and NumPy."""

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.datasets.io import infer_schema
from ml.privacy import mask_pii_value, scan_dataframe_pii


def _safe_float(value: Any, *, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, digits)


def _build_histogram(clean_values: pd.Series, bins: int) -> list[dict[str, Any]]:
    if clean_values.empty:
        return []
    arr = clean_values.to_numpy(dtype=float)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if min_val == max_val:
        return [
            {
                "bin_start": round(min_val, 6),
                "bin_end": round(max_val, 6),
                "count": int(len(arr)),
            }
        ]
    counts, edges = np.histogram(arr, bins=min(bins, max(len(arr), 1)))
    result: list[dict[str, Any]] = []
    for idx, count in enumerate(counts):
        result.append(
            {
                "bin_start": round(float(edges[idx]), 6),
                "bin_end": round(float(edges[idx + 1]), 6),
                "count": int(count),
            }
        )
    return result


def _numeric_column_profile(
    series: pd.Series,
    *,
    iqr_multiplier: float,
    histogram_bins: int,
) -> dict[str, Any]:
    numeric_series = pd.to_numeric(series, errors="coerce")
    numeric_series = numeric_series.replace([np.inf, -np.inf], np.nan).dropna()
    if numeric_series.empty:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "q25": None,
            "q50": None,
            "q75": None,
            "iqr": None,
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "skewness": None,
            "histogram": [],
        }

    q25 = float(numeric_series.quantile(0.25))
    q50 = float(numeric_series.quantile(0.50))
    q75 = float(numeric_series.quantile(0.75))
    iqr = q75 - q25
    lower = q25 - iqr_multiplier * iqr
    upper = q75 + iqr_multiplier * iqr
    outlier_count = int(((numeric_series < lower) | (numeric_series > upper)).sum())
    outlier_pct = round((float(outlier_count) / float(len(numeric_series))) * 100.0, 2)
    std_val = float(numeric_series.std(ddof=1)) if len(numeric_series) > 1 else 0.0
    skew_val = numeric_series.skew() if len(numeric_series) >= 3 else None

    return {
        "mean": _safe_float(numeric_series.mean()),
        "median": _safe_float(q50),
        "std": _safe_float(std_val),
        "min": _safe_float(numeric_series.min()),
        "max": _safe_float(numeric_series.max()),
        "q25": _safe_float(q25),
        "q50": _safe_float(q50),
        "q75": _safe_float(q75),
        "iqr": _safe_float(iqr),
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "skewness": _safe_float(skew_val),
        "histogram": _build_histogram(numeric_series, bins=histogram_bins),
    }


def _categorical_column_profile(series: pd.Series, *, top_k: int) -> dict[str, Any]:
    non_null = series.dropna()
    if non_null.empty:
        return {"top_values": [], "other_count": 0}

    counts = non_null.astype(str).value_counts()
    total = int(len(non_null))
    top_counts = counts.iloc[:top_k]
    top_values = [
        {
            "value": str(val),
            "count": int(cnt),
            "pct": round((float(cnt) / float(total)) * 100.0, 2),
        }
        for val, cnt in top_counts.items()
    ]
    other_count = int(total - int(top_counts.sum()))
    return {"top_values": top_values, "other_count": other_count}


def _mask_categorical_top_values(
    cat_profile: dict[str, Any],
    *,
    pii_type: str,
    total_non_null: int,
) -> dict[str, Any]:
    raw_top = cat_profile.get("top_values")
    if not isinstance(raw_top, list) or not raw_top:
        return cat_profile
    aggregated: dict[str, int] = {}
    for entry in raw_top:
        if not isinstance(entry, dict):
            continue
        masked_label = str(mask_pii_value(entry.get("value"), pii_type))
        cnt = int(entry.get("count") or 0)
        aggregated[masked_label] = aggregated.get(masked_label, 0) + cnt
    merged = [
        {
            "value": label,
            "count": cnt,
            "pct": round((float(cnt) / float(total_non_null)) * 100.0, 2)
            if total_non_null > 0
            else 0.0,
        }
        for label, cnt in sorted(aggregated.items(), key=lambda item: item[1], reverse=True)
    ]
    return {"top_values": merged, "other_count": int(cat_profile.get("other_count") or 0)}


def _datetime_column_profile(series: pd.Series) -> dict[str, Any]:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed").dropna()
    if parsed.empty:
        return {"min_date": None, "max_date": None, "span_days": None}

    min_dt = parsed.min()
    max_dt = parsed.max()
    span_days = round((max_dt - min_dt).total_seconds() / 86400.0, 2)
    return {
        "min_date": min_dt.isoformat(),
        "max_date": max_dt.isoformat(),
        "span_days": span_days,
    }


def compute_dataset_profile(
    df: pd.DataFrame,
    *,
    schema_columns: list[dict[str, Any]] | None = None,
    iqr_multiplier: float = 1.5,
    top_k: int = 15,
    histogram_bins: int = 15,
) -> dict[str, Any]:
    """Compute dataset-level and column-level profiling statistics deterministically."""
    row_count = int(df.shape[0])
    column_count = int(df.shape[1])
    total_cells = row_count * column_count

    duplicate_row_count = int(df.duplicated().sum()) if row_count > 0 else 0
    duplicate_row_pct = (
        round((float(duplicate_row_count) / float(row_count)) * 100.0, 2) if row_count > 0 else 0.0
    )

    inferred = infer_schema(df)
    type_by_name: dict[str, dict[str, Any]] = {}
    if schema_columns:
        for item in schema_columns:
            if isinstance(item, dict) and "name" in item:
                type_by_name[str(item["name"])] = item

    column_profiles: list[dict[str, Any]] = []
    constant_columns: list[str] = []
    potential_id_columns: list[str] = []
    high_missing_columns: list[str] = []
    total_missing_cells = 0

    pii_findings = scan_dataframe_pii(df, schema_info=schema_columns)
    pii_by_col: dict[str, dict[str, Any]] = {
        str(item["column"]): item for item in pii_findings if "column" in item
    }

    for idx, inferred_col in enumerate(inferred["columns"]):
        col_name = str(inferred_col["name"])
        override_meta = type_by_name.get(col_name, {})
        effective_type = str(override_meta.get("effective_type") or inferred_col["effective_type"])
        safe_name = str(override_meta.get("safe_name") or inferred_col["safe_name"])

        series = df.iloc[:, idx]
        missing_count = int(series.isna().sum())
        total_missing_cells += missing_count
        non_null_count = row_count - missing_count
        missing_pct = (
            round((float(missing_count) / float(row_count)) * 100.0, 2) if row_count > 0 else 0.0
        )
        unique_count = int(series.nunique(dropna=True))
        cardinality_ratio = (
            round(float(unique_count) / float(non_null_count), 4) if non_null_count > 0 else 0.0
        )

        is_constant = unique_count <= 1 and non_null_count > 0
        is_potential_id = (
            row_count >= 10
            and non_null_count == row_count
            and unique_count == row_count
            and effective_type in ("numeric", "categorical", "text")
        )
        if is_constant:
            constant_columns.append(col_name)
        if is_potential_id:
            potential_id_columns.append(col_name)
        if missing_pct >= 50.0:
            high_missing_columns.append(col_name)

        col_pii = pii_by_col.get(col_name)
        col_entry: dict[str, Any] = {
            "name": col_name,
            "safe_name": safe_name,
            "effective_type": effective_type,
            "non_null_count": non_null_count,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "cardinality_ratio": cardinality_ratio,
            "is_constant": is_constant,
            "is_potential_id": is_potential_id,
            "pii_finding": col_pii,
            "numeric_stats": None,
            "categorical_stats": None,
            "datetime_stats": None,
        }

        if effective_type == "numeric":
            col_entry["numeric_stats"] = _numeric_column_profile(
                series,
                iqr_multiplier=iqr_multiplier,
                histogram_bins=histogram_bins,
            )
        elif effective_type == "datetime":
            col_entry["datetime_stats"] = _datetime_column_profile(series)
        else:
            cat_stats = _categorical_column_profile(series, top_k=top_k)
            if col_pii is not None and col_pii.get("pii_type") != "name_hint":
                cat_stats = _mask_categorical_top_values(
                    cat_stats,
                    pii_type=str(col_pii["pii_type"]),
                    total_non_null=non_null_count,
                )
            col_entry["categorical_stats"] = cat_stats

        column_profiles.append(col_entry)

    total_missing_pct = (
        round((float(total_missing_cells) / float(total_cells)) * 100.0, 2)
        if total_cells > 0
        else 0.0
    )

    return {
        "summary": {
            "row_count": row_count,
            "column_count": column_count,
            "duplicate_row_count": duplicate_row_count,
            "duplicate_row_pct": duplicate_row_pct,
            "total_missing_cells": total_missing_cells,
            "total_missing_pct": total_missing_pct,
            "memory_estimate_bytes": int(df.memory_usage(deep=True).sum()),
            "iqr_multiplier": iqr_multiplier,
            "constant_columns": constant_columns,
            "potential_id_columns": potential_id_columns,
            "high_missing_columns": high_missing_columns,
            "pii_findings": pii_findings,
        },
        "columns": column_profiles,
    }
