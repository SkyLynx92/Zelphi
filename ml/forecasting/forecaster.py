"""Leak-free chronological time-series detection, feature synthesis, and forecasting."""

from __future__ import annotations

import gc
import io
import math
import warnings as py_warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

from ml.conformal import build_regression_conformal
from ml.evaluation.metrics import evaluate_regression
from ml.preprocessing.pipeline import (
    PreprocessingValidationError,
    _compute_train_iqr_bounds,
    _prepare_feature_frame,
    apply_stateless_row_cleaning,
    build_preprocessing_pipeline,
    resolve_feature_groups,
)
from ml.preprocessing.transformers import Float32Transformer
from ml.training.config import TrainingConfig
from ml.training.diagnostics import build_feature_bounds, build_top_errors
from ml.training.explainability import (
    compute_held_out_permutation_importance,
    derive_positive_importances_from_permutation,
    extract_feature_importances,
)

MIN_CHRONOLOGICAL_ROWS = 20
MAX_TIMELINE_TRAIN_POINTS = 90
MAX_TIMELINE_HELD_OUT_POINTS = 90


def _parse_utc_timestamps(series: pd.Series) -> pd.Series:
    """Parse datetimes leniently as UTC without emitting format-fallback warnings."""
    with py_warnings.catch_warnings():
        py_warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(series, errors="coerce", utc=True, format="mixed")


def infer_frequency_from_timestamps(unique_ts: np.ndarray[Any, Any]) -> tuple[str, float, float]:
    """Infer cadence label, median positive step seconds, and regularity ratio."""
    if len(unique_ts) < 2:
        return "irregular", 86400.0, 0.0

    dt_idx = pd.DatetimeIndex(unique_ts)
    diffs = (dt_idx[1:] - dt_idx[:-1]).total_seconds().to_numpy(dtype=np.float64)
    pos_diffs = diffs[diffs > 0]
    if len(pos_diffs) == 0:
        return "irregular", 86400.0, 0.0

    median_step = float(np.median(pos_diffs))
    if not math.isfinite(median_step) or median_step <= 0:
        return "irregular", 86400.0, 0.0

    within_band = (pos_diffs >= 0.75 * median_step) & (pos_diffs <= 1.25 * median_step)
    regularity_ratio = round(float(np.mean(within_band)), 4)

    if regularity_ratio < 0.55:
        freq = "irregular"
    elif 2_700 <= median_step <= 5_400:
        freq = "hourly"
    elif median_step < 72_000:
        freq = "sub_daily"
    elif 72_000 <= median_step <= 129_600:
        freq = "daily"
    elif 475_200 <= median_step <= 734_400:
        freq = "weekly"
    elif 2_246_400 <= median_step <= 2_851_200:
        freq = "monthly"
    elif 6_912_000 <= median_step <= 8_640_000:
        freq = "quarterly"
    elif 30_240_000 <= median_step <= 32_832_000:
        freq = "yearly"
    else:
        freq = "irregular"

    return freq, median_step, regularity_ratio


def detect_time_candidates(
    df: pd.DataFrame,
    target_column: str,
    type_map: dict[str, str],
) -> tuple[list[dict[str, Any]], str | None]:
    """Detect parseable non-numeric datetime columns, infer cadence, and flag duplicates."""
    if df.empty or target_column not in df.columns:
        return [], None

    valid_target_df = df.loc[df[target_column].notna()]
    if valid_target_df.empty:
        valid_target_df = df

    denom = int(len(valid_target_df))
    if denom < 12:
        return [], None

    scored_candidates: list[tuple[tuple[int, int, float, int], dict[str, Any]]] = []
    for col in df.columns:
        col_str = str(col)
        if col_str == target_column:
            continue

        raw_series = valid_target_df[col]
        col_type = type_map.get(col_str, "categorical")
        # Skip raw numeric/boolean columns so integer IDs like 1, 2, 3 are never coerced to epoch.
        if (
            col_type in ("numeric", "boolean")
            or pd.api.types.is_bool_dtype(raw_series)
            or pd.api.types.is_numeric_dtype(raw_series)
        ):
            continue

        parsed = _parse_utc_timestamps(raw_series)
        valid_count = int(parsed.notna().sum())
        valid_ratio = float(valid_count) / float(max(denom, 1))
        if valid_ratio < 0.80:
            continue

        unique_ts = np.sort(parsed.dropna().to_numpy())
        unique_ts = np.unique(unique_ts)
        unique_count = int(len(unique_ts))
        if unique_count < 12:
            continue

        freq, median_step_seconds, regularity_ratio = infer_frequency_from_timestamps(unique_ts)
        duplicate_count = max(0, valid_count - unique_count)
        has_duplicates = duplicate_count > 0
        panel_warning = (
            f"Column '{col_str}' has {duplicate_count} duplicate timestamp(s), which often "
            "indicates multi-entity panel data. Autoregressive lags across interleaved rows may "
            "mix series unless aggregated or filtered."
            if has_duplicates
            else None
        )

        candidate = {
            "column": col_str,
            "valid_ratio": round(valid_ratio, 4),
            "unique_timestamps": unique_count,
            "min_timestamp": pd.Timestamp(unique_ts[0]).isoformat(),
            "max_timestamp": pd.Timestamp(unique_ts[-1]).isoformat(),
            "inferred_frequency": freq,
            "median_step_seconds": round(median_step_seconds, 2),
            "regularity_ratio": regularity_ratio,
            "has_duplicates": has_duplicates,
            "duplicate_count": duplicate_count,
            "panel_warning": panel_warning,
        }
        sort_key = (
            1 if col_type == "datetime" else 0,
            1 if not has_duplicates else 0,
            valid_ratio,
            unique_count,
        )
        scored_candidates.append((sort_key, candidate))

    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    candidates = [item[1] for item in scored_candidates]
    recommended = candidates[0]["column"] if candidates else None
    return candidates, recommended


def _has_subdaily_variance(ts_series: pd.Series, inferred_frequency: str) -> bool:
    if inferred_frequency in ("hourly", "sub_daily"):
        return True
    non_null = ts_series.dropna()
    if non_null.empty:
        return False
    return int(non_null.dt.hour.nunique()) > 1 or int(non_null.dt.minute.nunique()) > 1


def build_calendar_features(
    ts_series: pd.Series,
    *,
    include_hour: bool,
) -> dict[str, np.ndarray[Any, Any]]:
    """Derive leak-free calendar and cyclical sin/cos encodings from a UTC timestamp Series."""
    year = ts_series.dt.year.to_numpy(dtype=np.float32, na_value=np.nan)
    month = ts_series.dt.month.to_numpy(dtype=np.float32, na_value=np.nan)
    day = ts_series.dt.day.to_numpy(dtype=np.float32, na_value=np.nan)
    dow = ts_series.dt.day_of_week.to_numpy(dtype=np.float32, na_value=np.nan)
    is_weekend = np.where(np.isnan(dow), np.nan, (dow >= 5.0).astype(np.float32)).astype(np.float32)

    features: dict[str, np.ndarray[Any, Any]] = {
        "ts_year": year,
        "ts_month": month,
        "ts_day": day,
        "ts_dayofweek": dow,
        "ts_is_weekend": is_weekend,
        "ts_month_sin": np.sin(2.0 * np.pi * month / 12.0).astype(np.float32),
        "ts_month_cos": np.cos(2.0 * np.pi * month / 12.0).astype(np.float32),
        "ts_dow_sin": np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32),
        "ts_dow_cos": np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32),
    }
    if include_hour:
        hour = ts_series.dt.hour.to_numpy(dtype=np.float32, na_value=np.nan)
        features["ts_hour"] = hour
        features["ts_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
        features["ts_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    return features


def select_safe_lags_and_window(n_train: int) -> tuple[list[int], int | None]:
    """Filter target lags strictly below n_train // 3 while keeping lag_1."""
    cap = max(2, n_train // 3)
    lags = [lag for lag in (1, 2, 3, 7, 14) if lag < cap]
    if 1 not in lags:
        lags.insert(0, 1)
    rolling_window = 7 if cap > 7 else (3 if cap > 3 else None)
    return lags, rolling_window


def compute_smape(y_true: np.ndarray[Any, Any], y_pred: np.ndarray[Any, Any]) -> float:
    """Compute bounded symmetric MAPE (0..200%), safely treating 0/0 as 0.0."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    denom = np.abs(y_t) + np.abs(y_p)
    mask = denom > 1e-9
    terms = np.zeros_like(denom, dtype=np.float64)
    terms[mask] = 200.0 * np.abs(y_t[mask] - y_p[mask]) / denom[mask]
    val = float(np.mean(terms)) if terms.size > 0 else 0.0
    if not math.isfinite(val):
        return 0.0
    return round(val, 4)


def _format_timeline_timestamp(ts: pd.Timestamp, *, include_hour: bool) -> str:
    utc_ts = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    return str(utc_ts.strftime("%Y-%m-%d %H:%M" if include_hour else "%Y-%m-%d"))


def _advance_timestamp(
    last_ts: pd.Timestamp,
    step: int,
    *,
    inferred_frequency: str,
    median_step_seconds: float,
) -> pd.Timestamp:
    if inferred_frequency == "monthly":
        return last_ts + pd.DateOffset(months=step)
    if inferred_frequency == "quarterly":
        return last_ts + pd.DateOffset(months=3 * step)
    if inferred_frequency == "yearly":
        return last_ts + pd.DateOffset(years=step)
    if inferred_frequency == "weekly":
        return last_ts + pd.Timedelta(days=7 * step)
    if inferred_frequency == "daily":
        return last_ts + pd.Timedelta(days=step)
    if inferred_frequency == "hourly":
        return last_ts + pd.Timedelta(hours=step)
    return last_ts + pd.Timedelta(seconds=max(1.0, median_step_seconds) * step)


def _scalar_for_step(value: Any) -> float | str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        num = float(value)
        if not math.isfinite(num):
            return None
        return round(num, 6)
    if pd.isna(value):
        return None
    return str(value)


def _resolve_exogenous_carry_forward(
    feature_df: pd.DataFrame,
    x_train: pd.DataFrame,
    exogenous_columns: list[str],
    numeric_set: set[str],
) -> dict[str, Any]:
    carried: dict[str, Any] = {}
    for col in exogenous_columns:
        non_null = feature_df[col].dropna()
        val: Any = non_null.iloc[-1] if not non_null.empty else None
        if val is None or (not isinstance(val, str) and pd.isna(val)):
            train_non_null = x_train[col].dropna()
            if not train_non_null.empty:
                if col in numeric_set:
                    val = float(train_non_null.median())
                else:
                    modes = train_non_null.mode()
                    val = str(modes.iloc[0]) if not modes.empty else None
        if col in numeric_set:
            if val is not None and not isinstance(val, bool):
                try:
                    num = float(val)
                    carried[col] = np.float32(num) if math.isfinite(num) else np.nan
                except (TypeError, ValueError):
                    carried[col] = np.nan
            else:
                carried[col] = np.nan
        else:
            carried[col] = None if val is None or pd.isna(val) else str(val)
    return carried


def augment_forecast_dataframe(
    df: pd.DataFrame,
    config_json: dict[str, Any],
    expected_features: list[str],
) -> pd.DataFrame:
    """Synthesize calendar (and causal lag when target present) ts_* features on raw CSVs."""
    out = df.copy(deep=True)
    out.columns = [str(c).strip() for c in out.columns]
    time_col = str(config_json.get("time_column") or "").strip()
    target_col = str(config_json.get("target_column") or "").strip()
    ts_expected = [col for col in expected_features if col.startswith("ts_")]
    if not ts_expected:
        return out

    has_time_col = bool(time_col and time_col in out.columns)
    has_other_expected = any(col in out.columns for col in expected_features)
    if not has_time_col and not has_other_expected:
        return out

    if has_time_col:
        parsed_ts = _parse_utc_timestamps(out[time_col])
        if int(parsed_ts.notna().sum()) > 0:
            include_hour = any(col.startswith("ts_hour") for col in ts_expected)
            cal_map = build_calendar_features(parsed_ts, include_hour=include_hour)
            for col, values in cal_map.items():
                if col in ts_expected and col not in out.columns:
                    out[col] = values

        lag_cols = [col for col in ts_expected if col.startswith(("ts_lag_", "ts_rolling_"))]
        if lag_cols and target_col and target_col in out.columns:
            y_num = pd.to_numeric(out[target_col], errors="coerce")
            valid_mask = parsed_ts.notna()
            if int(valid_mask.sum()) > 0:
                ordered = pd.DataFrame(
                    {"__ts": parsed_ts[valid_mask], "__y": y_num[valid_mask]},
                    index=out.index[valid_mask],
                ).sort_values("__ts", kind="mergesort")
                shifted_1 = ordered["__y"].shift(1)
                for col in lag_cols:
                    if col in out.columns:
                        continue
                    series_vals: pd.Series | None = None
                    if col.startswith("ts_lag_"):
                        try:
                            lag_k = int(col.removeprefix("ts_lag_"))
                        except ValueError:
                            lag_k = 0
                        if lag_k >= 1:
                            series_vals = ordered["__y"].shift(lag_k).astype(np.float32)
                    elif col.startswith("ts_rolling_mean_"):
                        try:
                            win = int(col.removeprefix("ts_rolling_mean_"))
                        except ValueError:
                            win = 0
                        if win >= 2:
                            series_vals = (
                                shifted_1.rolling(win, min_periods=2).mean().astype(np.float32)
                            )
                    elif col.startswith("ts_rolling_std_"):
                        try:
                            win = int(col.removeprefix("ts_rolling_std_"))
                        except ValueError:
                            win = 0
                        if win >= 2:
                            raw_std = shifted_1.rolling(win, min_periods=2).std(ddof=0)
                            # Preserve initial all-NaN warmup row as NaN while treating single-value
                            # or constant windows as 0.0 std so imputer matches trainer.
                            valid_count = shifted_1.rolling(win, min_periods=1).count()
                            raw_rolling = raw_std.where(valid_count < 2, raw_std.fillna(0.0))
                            series_vals = raw_rolling.astype(np.float32)
                    if series_vals is not None:
                        target_col_arr = pd.Series(
                            np.nan, index=out.index, dtype=np.float32, name=col
                        )
                        target_col_arr.loc[ordered.index] = series_vals
                        out[col] = target_col_arr

    for col in ts_expected:
        if col not in out.columns:
            out[col] = np.full(len(out), np.nan, dtype=np.float32)

    return out


def _compute_timeseries_cv_scores(
    model_name: str,
    numeric_features: list[str],
    categorical_features: list[str],
    config: TrainingConfig,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    splitter: TimeSeriesSplit,
    warnings: list[str],
    display_name: str,
    estimator: Any,
) -> tuple[float | None, float | None]:
    """Run expanding-window TimeSeriesSplit CV strictly inside the chronological training window."""
    prep_pipe = build_preprocessing_pipeline(
        numeric_features,
        categorical_features,
        config.preprocessing,
    )
    needs_dense = model_name == "hist_gradient_boosting_regressor"
    cv_pipe = Pipeline(
        steps=[
            ("preprocessing", prep_pipe),
            ("cast", Float32Transformer(to_dense=needs_dense)),
            ("model", estimator),
        ]
    )
    try:
        scores = -cross_val_score(
            cv_pipe,
            x_train,
            y_train,
            cv=splitter,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            error_score="raise",
        )
        if len(scores) == 0 or not bool(np.all(np.isfinite(scores))):
            warnings.append(f"TimeSeriesSplit CV for '{display_name}' produced non-finite scores.")
            return None, None
        return round(float(np.mean(scores)), 6), round(float(np.std(scores)), 6)
    except Exception:
        warnings.append(f"TimeSeriesSplit CV failed for '{display_name}' and was omitted.")
        return None, None
    finally:
        del cv_pipe


def train_chronological_forecast(
    df: pd.DataFrame,
    config: TrainingConfig,
    *,
    schema_columns: list[dict[str, Any]] | None = None,
    max_training_rows: int | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Train leak-free chronological forecasting models, evaluate vs. Naive, and project horizon."""
    from ml.training.trainer import (
        TrainingValidationError,
        _build_estimator,
        _display_model_name,
        _model_rank_key,
        _safe_float,
    )

    working = df.copy(deep=True)
    working.columns = [str(col) for col in working.columns]

    if config.target_column not in working.columns:
        raise TrainingValidationError(
            "TARGET_NOT_FOUND",
            f"Target column '{config.target_column}' was not found in this dataset.",
        )

    time_col = config.time_column
    if not time_col or time_col not in working.columns:
        raise TrainingValidationError(
            "TIME_COLUMN_NOT_FOUND",
            f"Time column '{time_col or ''}' was not found in this dataset.",
        )

    if pd.api.types.is_bool_dtype(working[time_col]) or pd.api.types.is_numeric_dtype(
        working[time_col]
    ):
        raise TrainingValidationError(
            "INVALID_TIME_COLUMN",
            (
                f"Time column '{time_col}' must contain parseable date/datetime strings, "
                "not raw numeric values."
            ),
        )

    cleaning_prep = config.preprocessing
    if (
        cleaning_prep.selected_features is not None
        and time_col not in cleaning_prep.selected_features
    ):
        cleaning_prep = cleaning_prep.model_copy(
            update={"selected_features": [*cleaning_prep.selected_features, time_col]}
        )

    try:
        cleaned_df, clean_stats = apply_stateless_row_cleaning(working, cleaning_prep)
    except PreprocessingValidationError as exc:
        raise TrainingValidationError(exc.code, exc.message) from exc

    parsed_ts = _parse_utc_timestamps(cleaned_df[time_col])
    y_numeric = pd.to_numeric(cleaned_df[config.target_column], errors="coerce")

    valid_ts_mask = parsed_ts.notna()
    valid_target_mask = y_numeric.notna() & np.isfinite(y_numeric.to_numpy(dtype=float))
    invalid_ts_dropped = int((~valid_ts_mask).sum())
    invalid_target_dropped = int((valid_ts_mask & ~valid_target_mask).sum())
    keep_mask = valid_ts_mask & valid_target_mask

    cleaned_df = cleaned_df.loc[keep_mask].copy()
    parsed_ts = parsed_ts.loc[keep_mask].copy()
    y_target = y_numeric.loc[keep_mask].copy()

    if len(cleaned_df) < MIN_CHRONOLOGICAL_ROWS:
        raise TrainingValidationError(
            "INSUFFICIENT_TIME_SERIES_ROWS",
            (
                f"Chronological forecasting requires at least {MIN_CHRONOLOGICAL_ROWS} rows with "
                "valid timestamps and numeric targets."
            ),
        )
    if y_target.nunique() < 2:
        raise TrainingValidationError(
            "INVALID_TARGET",
            (
                f"Regression target '{config.target_column}' must have at least 2 distinct "
                "numeric values."
            ),
        )

    cleaned_df["__zelphi_ts__"] = parsed_ts.to_numpy()
    cleaned_df["__zelphi_y__"] = y_target.to_numpy(dtype=np.float64)
    cleaned_df = cleaned_df.sort_values("__zelphi_ts__", kind="mergesort").reset_index(drop=True)

    forecast_warnings: list[str] = []
    if invalid_ts_dropped > 0:
        forecast_warnings.append(
            f"Dropped {invalid_ts_dropped} row(s) with unparseable timestamps in '{time_col}'."
        )
    if invalid_target_dropped > 0:
        forecast_warnings.append(
            f"Dropped {invalid_target_dropped} row(s) with missing or non-numeric target values."
        )

    training_sampled = False
    if max_training_rows is not None and len(cleaned_df) > max_training_rows:
        original_rows = int(len(cleaned_df))
        # Always retain the most recent window in chronological mode (never random sampling).
        cleaned_df = cleaned_df.iloc[-max_training_rows:].reset_index(drop=True)
        training_sampled = True
        forecast_warnings.append(
            f"Retained the most recent {max_training_rows:,} of {original_rows:,} chronological "
            "rows to keep training within memory limits."
        )

    parsed_ts = pd.Series(cleaned_df.pop("__zelphi_ts__"), index=cleaned_df.index)
    y_target = pd.Series(cleaned_df.pop("__zelphi_y__"), index=cleaned_df.index, dtype=np.float64)

    unique_ts = np.unique(parsed_ts.to_numpy())
    inferred_frequency, median_step_seconds, regularity_ratio = infer_frequency_from_timestamps(
        unique_ts
    )
    duplicate_count = max(0, int(len(parsed_ts)) - int(len(unique_ts)))
    has_duplicates = duplicate_count > 0
    if has_duplicates:
        forecast_warnings.append(
            f"Detected {duplicate_count} duplicate timestamp(s) in '{time_col}'. If this is "
            "multi-entity panel data, consider aggregating by timestamp or disabling lag features."
        )
    if inferred_frequency == "irregular":
        forecast_warnings.append(
            f"Timestamps in '{time_col}' follow an irregular cadence (regularity ratio "
            f"{regularity_ratio:.0%}); horizon steps use the median positive interval."
        )

    total_rows = int(len(cleaned_df))
    n_test = max(3, int(round(total_rows * config.test_size)))
    n_test = min(n_test, total_rows - 12)
    n_train_raw = total_rows - n_test

    include_hour = _has_subdaily_variance(parsed_ts, inferred_frequency)
    cal_map = build_calendar_features(parsed_ts, include_hour=include_hour)
    calendar_col_names = list(cal_map.keys())
    for col_name, arr in cal_map.items():
        cleaned_df[col_name] = arr

    lags: list[int] = []
    rolling_window: int | None = None
    lag_col_names: list[str] = []
    warmup = 0
    if config.enable_lag_features:
        lags, rolling_window = select_safe_lags_and_window(n_train_raw)
        warmup = max(lags)
        for lag_k in lags:
            col_name = f"ts_lag_{lag_k}"
            cleaned_df[col_name] = y_target.shift(lag_k).astype(np.float32)
            lag_col_names.append(col_name)
        if rolling_window is not None:
            shifted_y = y_target.shift(1)
            mean_col = f"ts_rolling_mean_{rolling_window}"
            std_col = f"ts_rolling_std_{rolling_window}"
            cleaned_df[mean_col] = (
                shifted_y.rolling(rolling_window, min_periods=2).mean().astype(np.float32)
            )
            valid_cnt = shifted_y.rolling(rolling_window, min_periods=1).count()
            raw_std = shifted_y.rolling(rolling_window, min_periods=2).std(ddof=0)
            cleaned_df[std_col] = raw_std.where(valid_cnt < 2, raw_std.fillna(0.0)).astype(
                np.float32
            )
            lag_col_names.extend([mean_col, std_col])

    # Drop raw timestamp string column so ColumnTransformer never one-hot encodes raw dates.
    feature_source_df = cleaned_df.drop(columns=[time_col])
    synthesized_ts_cols = [*calendar_col_names, *lag_col_names]
    synthesized_ts_set = set(synthesized_ts_cols)

    forecaster_prep = config.preprocessing
    if forecaster_prep.selected_features is not None:
        exo_selected = [
            c
            for c in forecaster_prep.selected_features
            if c != time_col and c not in synthesized_ts_set
        ]
        forecaster_prep = forecaster_prep.model_copy(
            update={"selected_features": [*exo_selected, *synthesized_ts_cols]}
        )

    try:
        numeric_features, categorical_features, prep_warnings = resolve_feature_groups(
            feature_source_df,
            forecaster_prep,
            schema_columns=schema_columns,
        )
    except PreprocessingValidationError as exc:
        raise TrainingValidationError(exc.code, exc.message) from exc

    # Guarantee all synthesized ts_* features remain numeric.
    categorical_features = [c for c in categorical_features if c not in synthesized_ts_set]
    numeric_set = set(numeric_features)
    for ts_col in synthesized_ts_cols:
        if ts_col not in numeric_set:
            numeric_features.append(ts_col)
            numeric_set.add(ts_col)

    warnings = [*forecast_warnings, *prep_warnings]
    if categorical_features and forecaster_prep.categorical_encoding == "none":
        raise TrainingValidationError(
            "INVALID_PREPROCESSING",
            "Categorical features require onehot or ordinal encoding before model training.",
        )

    exogenous_columns = [
        col for col in [*numeric_features, *categorical_features] if col not in synthesized_ts_set
    ]

    # Drop initial max_lag warmup rows only inside training split; test split warm-starts
    # cleanly from observed training tail with zero future leakage.
    train_start = min(warmup, max(0, n_train_raw - 10)) if warmup > 0 else 0
    train_df = feature_source_df.iloc[train_start:n_train_raw].copy()
    test_df = feature_source_df.iloc[n_train_raw:].copy()
    y_train = y_target.iloc[train_start:n_train_raw].copy()
    y_test = y_target.iloc[n_train_raw:].copy()

    outlier_summary, train_keep_mask = _compute_train_iqr_bounds(
        train_df,
        test_df,
        numeric_features,
        forecaster_prep.outlier_iqr_multiplier,
    )
    train_outliers_removed = 0
    if forecaster_prep.outlier_method == "iqr_drop_train":
        train_df = train_df.loc[train_keep_mask].copy()
        y_train = y_train.loc[train_keep_mask].copy()
        train_outliers_removed = int((~train_keep_mask).sum())
        if len(train_df) < 4:
            raise TrainingValidationError(
                "INSUFFICIENT_ROWS",
                "Too few training rows remain after dropping training outliers.",
            )

    x_train = _prepare_feature_frame(train_df, numeric_features, categorical_features)
    x_test = _prepare_feature_frame(test_df, numeric_features, categorical_features)
    for col in numeric_features:
        x_train[col] = x_train[col].astype(np.float32)
        x_test[col] = x_test[col].astype(np.float32)

    feature_bounds = build_feature_bounds(x_train, numeric_features, categorical_features)
    exogenous_carried = _resolve_exogenous_carry_forward(
        feature_source_df, x_train, exogenous_columns, numeric_set
    )
    if exogenous_columns:
        exogenous_strategy = "carry_forward_last_observed"
        warnings.append(
            "Future horizon predictions carry forward each exogenous feature's latest observed "
            "value while updating calendar and autoregressive lag features recursively."
        )
    else:
        exogenous_strategy = "pure_autoregressive_calendar"

    rows_after_cleaning = int(total_rows)
    del working, cleaned_df, train_df, test_df

    # Evaluate Naive Last-Value Persistence baseline on the exact held-out window.
    y_test_arr = y_test.to_numpy(dtype=np.float64)
    y_naive = y_target.shift(1).iloc[n_train_raw:].to_numpy(dtype=np.float64)
    naive_eval = evaluate_regression(y_test_arr, y_naive)
    naive_rmse = _safe_float(naive_eval.get("rmse"))
    naive_mae = _safe_float(naive_eval.get("mae"))
    naive_smape = compute_smape(y_test_arr, y_naive)

    # Expanding-window TimeSeriesSplit CV strictly inside x_train/y_train.
    ts_splitter: TimeSeriesSplit | None = None
    cv_metric_name: str | None = "rmse" if config.cv_folds is not None else None
    if config.cv_folds is not None:
        n_splits = int(config.cv_folds)
        if len(x_train) < (n_splits + 1) * 4:
            warnings.append(
                f"Expanding-window TimeSeriesSplit skipped because training split has "
                f"{len(x_train)} row(s), fewer than {(n_splits + 1) * 4} needed for "
                f"{n_splits} folds."
            )
        else:
            ts_splitter = TimeSeriesSplit(n_splits=n_splits)

    results: list[dict[str, Any]] = []
    best_rank_key: tuple[Any, ...] | None = None
    best_artifact_bytes = b""
    best_pipeline: Pipeline | None = None
    best_feature_importances: list[dict[str, Any]] = []
    best_feature_importance_method: str | None = None
    best_y_pred: np.ndarray[Any, Any] | None = None

    for model_name in config.models:
        prep_pipe = build_preprocessing_pipeline(
            numeric_features,
            categorical_features,
            forecaster_prep,
        )
        estimator = _build_estimator(model_name, config.random_seed)
        needs_dense = model_name == "hist_gradient_boosting_regressor"
        full_pipe = Pipeline(
            steps=[
                ("preprocessing", prep_pipe),
                ("cast", Float32Transformer(to_dense=needs_dense)),
                ("model", estimator),
            ]
        )
        full_pipe.fit(x_train, y_train)
        y_pred_arr = np.asarray(full_pipe.predict(x_test), dtype=np.float64)

        metrics = evaluate_regression(y_test_arr, y_pred_arr)
        model_smape = compute_smape(y_test_arr, y_pred_arr)
        model_rmse = metrics.get("rmse")
        skill_pct: float | None = None
        if naive_rmse is not None and naive_rmse > 1e-9 and model_rmse is not None:
            skill_pct = round((1.0 - float(model_rmse) / float(naive_rmse)) * 100.0, 2)
        metrics["smape"] = model_smape
        metrics["skill_vs_naive_pct"] = skill_pct

        cv_mean: float | None = None
        cv_std: float | None = None
        display_name = _display_model_name(model_name)
        if ts_splitter is not None:
            cv_mean, cv_std = _compute_timeseries_cv_scores(
                model_name,
                numeric_features,
                categorical_features,
                config.model_copy(update={"preprocessing": forecaster_prep}),
                x_train,
                y_train,
                ts_splitter,
                warnings,
                display_name,
                _build_estimator(model_name, config.random_seed),
            )

        is_baseline = model_name == "dummy_regressor"
        results.append(
            {
                "model_name": model_name,
                "display_name": display_name,
                "is_baseline": is_baseline,
                "metrics": metrics,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
            }
        )

        rank_key = _model_rank_key("regression", metrics, is_baseline)
        if best_rank_key is None or rank_key > best_rank_key:
            buffer = io.BytesIO()
            joblib.dump(full_pipe, buffer, compress=3)
            best_artifact_bytes = buffer.getvalue()
            buffer.close()
            best_rank_key = rank_key
            best_pipeline = full_pipe
            best_y_pred = y_pred_arr.copy()
        else:
            del full_pipe
        del y_pred_arr
        gc.collect()

    assert best_pipeline is not None and best_y_pred is not None

    perm_importance_payload = compute_held_out_permutation_importance(
        best_pipeline,
        x_test,
        y_test,
        task_type="regression",
        random_seed=config.random_seed,
        is_chronological=True,
    )
    if isinstance(best_pipeline.named_steps.get("model"), HistGradientBoostingRegressor):
        best_feature_importances = derive_positive_importances_from_permutation(
            perm_importance_payload,
            top_k=15,
        )
        best_feature_importance_method = "permutation" if best_feature_importances else None
    else:
        best_feature_importances, best_feature_importance_method = extract_feature_importances(
            best_pipeline,
            X_eval=x_test,
            y_eval=y_test,
            random_state=config.random_seed,
            top_k=15,
        )

    top_feature_names = [str(item["feature"]) for item in best_feature_importances]
    top_errors = build_top_errors(
        x_test,
        y_test,
        best_y_pred,
        "regression",
        top_feature_names,
        limit=20,
    )

    residuals_arr = y_test_arr - best_y_pred
    if len(residuals_arr) >= 2:
        raw_resid_std = float(np.std(residuals_arr, ddof=1))
        residual_std = raw_resid_std if math.isfinite(raw_resid_std) else 0.0
    else:
        residual_std = 0.0

    # Recursive multi-step future forecasting from last observed timestamp.
    last_ts = pd.Timestamp(parsed_ts.iloc[-1])
    history_window = max(20, (max(lags) if lags else 1) + (rolling_window or 1))
    history = [float(v) for v in y_target.iloc[-history_window:].to_numpy(dtype=np.float64)]
    next_step_defaults: dict[str, Any] = {}
    future_points: list[dict[str, Any]] = []

    for step in range(1, config.forecast_horizon + 1):
        step_ts = _advance_timestamp(
            last_ts,
            step,
            inferred_frequency=inferred_frequency,
            median_step_seconds=median_step_seconds,
        )
        cal_vals = build_calendar_features(pd.Series([step_ts]), include_hour=include_hour)
        step_row: dict[str, Any] = {col: np.float32(arr[0]) for col, arr in cal_vals.items()}
        for lag_k in lags:
            step_row[f"ts_lag_{lag_k}"] = (
                np.float32(history[-lag_k]) if lag_k <= len(history) else np.nan
            )
        if rolling_window is not None:
            recent = np.asarray(history[-rolling_window:], dtype=np.float64)
            step_row[f"ts_rolling_mean_{rolling_window}"] = (
                np.float32(np.mean(recent)) if recent.size > 0 else np.nan
            )
            step_row[f"ts_rolling_std_{rolling_window}"] = (
                np.float32(np.std(recent, ddof=0)) if recent.size > 0 else np.nan
            )
        for exo_col, exo_val in exogenous_carried.items():
            step_row[exo_col] = exo_val

        if step == 1:
            for feat_name in [*numeric_features, *categorical_features]:
                if feat_name in step_row:
                    next_step_defaults[feat_name] = _scalar_for_step(step_row[feat_name])

        step_df = _prepare_feature_frame(
            pd.DataFrame([step_row]), numeric_features, categorical_features
        )
        for col in numeric_features:
            step_df[col] = step_df[col].astype(np.float32)

        pred_val = float(best_pipeline.predict(step_df)[0])
        history.append(pred_val)

        half_width = 1.96 * residual_std * min(2.0, math.sqrt(1.0 + 0.08 * float(step - 1)))
        future_points.append(
            {
                "step": step,
                "timestamp": _format_timeline_timestamp(step_ts, include_hour=include_hour),
                "forecast": _safe_float(pred_val),
                "lower_95": _safe_float(pred_val - half_width),
                "upper_95": _safe_float(pred_val + half_width),
            }
        )

    del best_pipeline
    gc.collect()

    # Compact timeline series (capped <= 180 train tail + 180 held-out + 60 future points).
    train_tail_start = max(0, n_train_raw - MAX_TIMELINE_TRAIN_POINTS)
    train_tail_points = [
        {
            "timestamp": _format_timeline_timestamp(
                pd.Timestamp(parsed_ts.iloc[idx]), include_hour=include_hour
            ),
            "actual": _safe_float(float(y_target.iloc[idx])),
        }
        for idx in range(train_tail_start, n_train_raw)
    ]

    n_held_out = int(len(y_test_arr))
    if n_held_out > MAX_TIMELINE_HELD_OUT_POINTS:
        held_indices = np.unique(
            np.linspace(0, n_held_out - 1, num=MAX_TIMELINE_HELD_OUT_POINTS, dtype=int)
        )
    else:
        held_indices = np.arange(n_held_out, dtype=int)

    held_out_points = [
        {
            "timestamp": _format_timeline_timestamp(
                pd.Timestamp(parsed_ts.iloc[n_train_raw + int(idx)]), include_hour=include_hour
            ),
            "actual": _safe_float(float(y_test_arr[idx])),
            "predicted": _safe_float(float(best_y_pred[idx])),
        }
        for idx in held_indices
    ]

    conformal = build_regression_conformal(
        y_test_arr,
        best_y_pred,
        non_exchangeable_warning=True,
    )
    del best_y_pred
    gc.collect()

    results.sort(
        key=lambda item: _model_rank_key(
            "regression",
            item["metrics"],
            bool(item["is_baseline"]),
        ),
        reverse=True,
    )
    best_entry = results[0]
    best_model_name = str(best_entry["model_name"])
    baseline_entry = next((r for r in results if r["is_baseline"]), results[-1])

    forecast_payload: dict[str, Any] = {
        "time_column": time_col,
        "inferred_frequency": inferred_frequency,
        "median_step_seconds": round(median_step_seconds, 2),
        "regularity_ratio": regularity_ratio,
        "has_duplicates": has_duplicates,
        "duplicate_count": duplicate_count,
        "forecast_horizon": config.forecast_horizon,
        "enable_lag_features": config.enable_lag_features,
        "include_hour": include_hour,
        "calendar_columns": calendar_col_names,
        "lag_columns": lag_col_names,
        "expected_ts_features": [*calendar_col_names, *lag_col_names],
        "exogenous_columns": exogenous_columns,
        "exogenous_strategy": exogenous_strategy,
        "split_timestamp": held_out_points[0]["timestamp"],
        "forecast_start_timestamp": future_points[0]["timestamp"],
        "residual_std": _safe_float(residual_std),
        "best_smape": best_entry["metrics"].get("smape"),
        "skill_vs_naive_pct": best_entry["metrics"].get("skill_vs_naive_pct"),
        "naive_baseline": {
            "rmse": naive_rmse,
            "mae": naive_mae,
            "smape": naive_smape,
        },
        "next_step_defaults": next_step_defaults,
        "train_tail": train_tail_points,
        "held_out": held_out_points,
        "future": future_points,
    }

    metrics_payload: dict[str, Any] = {
        "task_type": config.task_type,
        "target_column": config.target_column,
        "primary_metric": "rmse",
        "cv_folds": config.cv_folds,
        "cv_metric": cv_metric_name,
        "best_model_name": best_model_name,
        "best_model_display_name": best_entry["display_name"],
        "baseline_model_name": baseline_entry["model_name"],
        "split": {
            "split_strategy": "chronological",
            "rows_before_cleaning": clean_stats["rows_before"],
            "rows_after_cleaning": rows_after_cleaning,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "train_outliers_removed": train_outliers_removed,
            "test_size": config.test_size,
            "random_seed": config.random_seed,
            "stratified": False,
            "fitted_on_train_only": True,
            "training_sampled": training_sampled,
        },
        "class_distribution": [],
        "outlier_summary": outlier_summary,
        "models": results,
        "feature_importances": best_feature_importances,
        "feature_importance_method": best_feature_importance_method,
        "permutation_importance": perm_importance_payload,
        "threshold_curve": None,
        "calibration": None,
        "top_errors": top_errors,
        "feature_bounds": feature_bounds,
        "conformal": conformal,
        "forecast": forecast_payload,
        "warnings": warnings,
        "disclosure": (
            "Chronological evaluation uses an unshuffled tail split with strictly past-only "
            "calendar and shifted lag features fit on training data only."
        ),
    }
    return metrics_payload, best_artifact_bytes
