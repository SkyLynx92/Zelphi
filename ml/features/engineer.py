"""Safe, zero-eval vectorized derived feature transformations for Zelphi."""

import warnings
from typing import Any

import numpy as np
import pandas as pd

from ml.preprocessing.config import (
    BINARY_DERIVED_OPS,
    DATETIME_DERIVED_OPS,
    DerivedFeatureSpec,
    PreprocessingValidationError,
)

_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _sanitize_to_float32(values: np.ndarray[Any, Any], index: pd.Index) -> pd.Series:
    arr = np.asarray(values, dtype=np.float64)
    invalid = ~np.isfinite(arr) | (np.abs(arr) > _FLOAT32_MAX)
    if bool(np.any(invalid)):
        arr = np.where(invalid, np.nan, arr)
    return pd.Series(arr.astype(np.float32), index=index, dtype=np.float32)


def _compute_binary_numeric(
    working: pd.DataFrame,
    spec: DerivedFeatureSpec,
) -> pd.Series:
    a = pd.to_numeric(working[spec.source_col], errors="coerce").to_numpy(dtype=np.float64)
    assert spec.secondary_col is not None
    b = pd.to_numeric(working[spec.secondary_col], errors="coerce").to_numpy(dtype=np.float64)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if spec.op == "ratio":
            out = np.where(np.abs(b) > 1e-12, a / b, np.nan)
        elif spec.op == "difference":
            out = a - b
        elif spec.op == "sum":
            out = a + b
        elif spec.op == "product":
            out = a * b
        else:  # pragma: no cover - guarded by BINARY_DERIVED_OPS
            raise PreprocessingValidationError(
                "UNSUPPORTED_DERIVED_OP",
                f"Unsupported binary derived feature operation '{spec.op}'.",
            )
    return _sanitize_to_float32(out, working.index)


def _compute_unary_numeric(
    working: pd.DataFrame,
    spec: DerivedFeatureSpec,
) -> pd.Series:
    a = pd.to_numeric(working[spec.source_col], errors="coerce").to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if spec.op == "log1p":
            out = np.where(a >= 0.0, np.log1p(np.maximum(a, 0.0)), np.nan)
        elif spec.op == "square":
            out = np.square(a)
        elif spec.op == "abs":
            out = np.abs(a)
        else:  # pragma: no cover - guarded by DerivedFeatureOp
            raise PreprocessingValidationError(
                "UNSUPPORTED_DERIVED_OP",
                f"Unsupported unary derived feature operation '{spec.op}'.",
            )
    return _sanitize_to_float32(out, working.index)


def _compute_datetime_component(
    working: pd.DataFrame,
    spec: DerivedFeatureSpec,
) -> pd.Series:
    raw_series = working[spec.source_col]
    if pd.api.types.is_bool_dtype(raw_series) or pd.api.types.is_numeric_dtype(raw_series):
        parsed = pd.Series(pd.NaT, index=working.index, dtype="datetime64[ns, UTC]")
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(raw_series, errors="coerce", utc=True, format="mixed")

    if spec.op == "date_year":
        out = parsed.dt.year.to_numpy(dtype=np.float64, na_value=np.nan)
    elif spec.op == "date_month":
        out = parsed.dt.month.to_numpy(dtype=np.float64, na_value=np.nan)
    elif spec.op == "date_dayofweek":
        out = parsed.dt.day_of_week.to_numpy(dtype=np.float64, na_value=np.nan)
    elif spec.op == "date_is_weekend":
        dow = parsed.dt.day_of_week.to_numpy(dtype=np.float64, na_value=np.nan)
        valid_mask = parsed.notna().to_numpy(dtype=bool)
        out = np.where(valid_mask, np.where(dow >= 5.0, 1.0, 0.0), np.nan)
    else:  # pragma: no cover - guarded by DATETIME_DERIVED_OPS
        raise PreprocessingValidationError(
            "UNSUPPORTED_DERIVED_OP",
            f"Unsupported datetime derived feature operation '{spec.op}'.",
        )
    return _sanitize_to_float32(out, working.index)


def apply_derived_features(
    df: pd.DataFrame,
    specs: list[DerivedFeatureSpec],
    *,
    allow_missing_sources: bool = False,
) -> pd.DataFrame:
    """Compute allowlisted derived feature columns safely without eval() or memory bloat."""
    if not specs:
        return df

    working = df.copy()
    working.columns = [str(col) for col in working.columns]
    raw_existing = set(working.columns)

    seen_names: set[str] = set()
    for spec in specs:
        if spec.name in seen_names:
            raise PreprocessingValidationError(
                "DUPLICATE_DERIVED_FEATURE",
                f"Duplicate derived feature name '{spec.name}'.",
            )
        seen_names.add(spec.name)
        if not allow_missing_sources and spec.name in raw_existing:
            raise PreprocessingValidationError(
                "DERIVED_NAME_COLLISION",
                f"Derived feature '{spec.name}' collides with an existing dataset column.",
            )

    available_cols = set(working.columns)
    for spec in specs:
        required_cols = [spec.source_col]
        if spec.secondary_col is not None:
            required_cols.append(spec.secondary_col)
        missing = [col for col in required_cols if col not in available_cols]
        if missing:
            if not allow_missing_sources:
                raise PreprocessingValidationError(
                    "COLUMN_NOT_FOUND",
                    f"Derived feature '{spec.name}' source column(s) not found in dataset: "
                    f"{', '.join(missing)}.",
                )
            if spec.name in working.columns:
                existing_vals = pd.to_numeric(working[spec.name], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                working[spec.name] = _sanitize_to_float32(existing_vals, working.index)
            else:
                working[spec.name] = pd.Series(np.nan, index=working.index, dtype=np.float32)
            available_cols.add(spec.name)
            continue

        if spec.op in BINARY_DERIVED_OPS:
            working[spec.name] = _compute_binary_numeric(working, spec)
        elif spec.op in DATETIME_DERIVED_OPS:
            working[spec.name] = _compute_datetime_component(working, spec)
        else:
            working[spec.name] = _compute_unary_numeric(working, spec)
        available_cols.add(spec.name)

    return working
