"""Unit tests for leak-free chronological time-series candidate detection and forecasting."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.forecasting import (
    augment_forecast_dataframe,
    compute_smape,
    detect_time_candidates,
)
from ml.training import (
    TrainingConfig,
    TrainingValidationError,
    extract_feature_groups,
    inspect_target_column,
    train_and_evaluate,
)


def _daily_series(
    n_rows: int = 80,
    *,
    start: str = "2026-01-01",
    with_exogenous: bool = False,
    jump_tail_from: int | None = None,
) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=n_rows, freq="D", tz="UTC")
    idx = np.arange(n_rows, dtype=np.float64)
    sales = 100.0 + 1.2 * idx + 8.0 * np.sin(2.0 * np.pi * (idx % 7.0) / 7.0)
    if jump_tail_from is not None:
        sales[jump_tail_from:] += 10_000.0
    data: dict[str, object] = {
        "row_id": list(range(1, n_rows + 1)),
        "order_date": [d.strftime("%Y-%m-%d") for d in dates],
        "sales": np.round(sales, 3),
    }
    if with_exogenous:
        data["promo"] = [1 if i % 5 == 0 else 0 for i in range(n_rows)]
        data["region"] = ["east" if i % 2 == 0 else "west" for i in range(n_rows)]
    return pd.DataFrame(data)


def test_detect_time_candidates_skips_numeric_ids_and_flags_panel_duplicates() -> None:
    df = _daily_series(30)
    inspection = inspect_target_column(df, "sales")
    assert inspection["recommended_time_column"] == "order_date"
    assert [c["column"] for c in inspection["time_candidates"]] == ["order_date"]
    cand = inspection["time_candidates"][0]
    assert cand["inferred_frequency"] == "daily"
    assert cand["has_duplicates"] is False
    assert cand["panel_warning"] is None

    # Duplicate timestamps (panel table) emit explicit duplicate/panel warning.
    panel_df = pd.concat([df.iloc[:15], df.iloc[:15]], ignore_index=True)
    panel_df["sales"] = np.arange(len(panel_df), dtype=float) + 10.0
    panel_inspect = inspect_target_column(panel_df, "sales")
    assert len(panel_inspect["time_candidates"]) == 1
    panel_cand = panel_inspect["time_candidates"][0]
    assert panel_cand["has_duplicates"] is True
    assert panel_cand["duplicate_count"] == 15
    assert panel_cand["panel_warning"] is not None

    # Hourly strings infer hourly frequency while integer IDs remain ignored.
    hours = pd.date_range("2026-02-01", periods=24, freq="h", tz="UTC")
    hourly_df = pd.DataFrame(
        {
            "seq_id": list(range(1, 25)),
            "event_ts": [h.isoformat() for h in hours],
            "load": np.linspace(10.0, 45.0, 24),
        }
    )
    hourly_cands, rec = detect_time_candidates(
        hourly_df,
        "load",
        {"seq_id": "numeric", "event_ts": "datetime", "load": "numeric"},
    )
    assert rec == "event_ts"
    assert len(hourly_cands) == 1
    assert hourly_cands[0]["inferred_frequency"] == "hourly"


def test_chronological_forecast_zero_future_leakage_and_tail_split() -> None:
    # Shuffled input with extreme regime jump (+10,000) strictly in last 20% rows (64..79).
    df = _daily_series(80, jump_tail_from=64)
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    cfg = TrainingConfig(
        task_type="regression",
        target_column="sales",
        models=["dummy_regressor", "ridge_regression"],
        test_size=0.2,
        split_strategy="chronological",
        time_column="order_date",
        forecast_horizon=7,
        enable_lag_features=True,
        cv_folds=3,
    )
    assert cfg.stratify is False

    metrics, artifact_bytes = train_and_evaluate(shuffled, cfg)
    forecast = metrics["forecast"]

    # Training imputer & bounds must never include +10,000 future target values.
    lag1_bounds = metrics["feature_bounds"]["ts_lag_1"]
    assert lag1_bounds["max"] < 300.0
    assert "sales" not in metrics["feature_bounds"]

    # Held-out split starts strictly at row index 64 (2026-03-06).
    assert forecast["split_timestamp"] == "2026-03-06"
    assert forecast["forecast_start_timestamp"] == "2026-03-22"
    assert forecast["exogenous_strategy"] == "carry_forward_last_observed"
    assert forecast["next_step_defaults"]["ts_lag_1"] > 10_000.0
    assert metrics["split"]["split_strategy"] == "chronological"
    assert metrics["split"]["stratified"] is False
    assert all(m["cv_mean"] is not None for m in metrics["models"])
    assert len(artifact_bytes) > 0

    pipe = joblib.load(pd.io.common.BytesIO(artifact_bytes))
    num_feats, cat_feats = extract_feature_groups(pipe)
    assert "order_date" not in [*num_feats, *cat_feats]
    assert "ts_lag_1" in num_feats


def test_chronological_forecast_retains_most_recent_rows_and_json_budget() -> None:
    df = _daily_series(5_500, start="2010-01-01")
    cfg = TrainingConfig(
        task_type="regression",
        target_column="sales",
        models=["ridge_regression", "random_forest_regressor"],
        test_size=0.2,
        split_strategy="chronological",
        time_column="order_date",
        forecast_horizon=60,
        enable_lag_features=True,
    )
    metrics, _ = train_and_evaluate(df, cfg, max_training_rows=5_000)
    forecast = metrics["forecast"]

    # Retaining most recent 5,000 rows from 2010-01-01 + 5500 days => ends around 2025-01-21.
    expected_last_ts = (datetime(2010, 1, 1, tzinfo=UTC) + timedelta(days=5499)).strftime(
        "%Y-%m-%d"
    )
    expected_first_retained = (datetime(2010, 1, 1, tzinfo=UTC) + timedelta(days=500)).strftime(
        "%Y-%m-%d"
    )
    assert metrics["split"]["rows_after_cleaning"] == 5_000
    assert metrics["split"]["training_sampled"] is True
    assert forecast["held_out"][-1]["timestamp"] == expected_last_ts
    assert forecast["train_tail"][0]["timestamp"] >= expected_first_retained
    assert len(forecast["future"]) == 60
    assert len(forecast["train_tail"]) <= 180
    assert len(forecast["held_out"]) <= 180
    for pt in forecast["future"]:
        assert pt["lower_95"] <= pt["forecast"] <= pt["upper_95"]

    payload_bytes = len(json.dumps(forecast).encode("utf-8"))
    assert payload_bytes <= 20 * 1024


def test_chronological_short_series_and_smape_edge_cases() -> None:
    short_df = _daily_series(19)
    cfg = TrainingConfig(
        task_type="regression",
        target_column="sales",
        models=["ridge_regression"],
        split_strategy="chronological",
        time_column="order_date",
    )
    with pytest.raises(TrainingValidationError) as exc_info:
        train_and_evaluate(short_df, cfg)
    assert exc_info.value.code == "INSUFFICIENT_TIME_SERIES_ROWS"

    # Zero/zero and negative-target stability for bounded sMAPE.
    zero_smape = compute_smape(np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    assert zero_smape == 0.0
    mixed_smape = compute_smape(np.array([-10.0, 0.0, 10.0]), np.array([-5.0, 0.0, 15.0]))
    assert 0.0 <= mixed_smape <= 200.0

    # Pure linear trend without exogenous cols beats naive persistence baseline cleanly.
    trend_df = pd.DataFrame(
        {
            "date": [
                d.strftime("%Y-%m-%d") for d in pd.date_range("2026-01-01", periods=60, freq="D")
            ],
            "value": np.arange(60, dtype=float) * 5.0 + 10.0,
        }
    )
    trend_cfg = TrainingConfig(
        task_type="regression",
        target_column="value",
        models=["ridge_regression"],
        split_strategy="chronological",
        time_column="date",
        forecast_horizon=5,
        enable_lag_features=True,
    )
    trend_metrics, _ = train_and_evaluate(trend_df, trend_cfg)
    assert trend_metrics["forecast"]["exogenous_strategy"] == "pure_autoregressive_calendar"
    assert trend_metrics["forecast"]["skill_vs_naive_pct"] > 50.0


def test_augment_forecast_dataframe_compatibility() -> None:
    expected = [
        "ts_year",
        "ts_month",
        "ts_day",
        "ts_dayofweek",
        "ts_is_weekend",
        "ts_month_sin",
        "ts_month_cos",
        "ts_dow_sin",
        "ts_dow_cos",
        "ts_lag_1",
        "ts_rolling_mean_7",
    ]
    cfg = {"time_column": "order_date", "target_column": "sales"}

    # Raw batch CSV without target column derives calendar cols & NaN lags for imputation.
    batch_df = pd.DataFrame({"order_date": ["2026-05-01", "2026-05-02"]})
    aug_batch = augment_forecast_dataframe(batch_df, cfg, expected)
    assert aug_batch["ts_year"].tolist() == [2026.0, 2026.0]
    assert bool(aug_batch["ts_lag_1"].isna().all())

    # Baseline drift CSV with target column computes causal lag_1 in chronological order.
    base_df = pd.DataFrame(
        {
            "order_date": ["2026-05-02", "2026-05-01"],
            "sales": [200.0, 100.0],
        }
    )
    aug_base = augment_forecast_dataframe(base_df, cfg, expected)
    # Row 0 (2026-05-02) must receive row 1's value (100.0) as lag_1; row 1 gets NaN.
    assert aug_base.loc[0, "ts_lag_1"] == 100.0
    assert pd.isna(aug_base.loc[1, "ts_lag_1"])

    # Completely unrelated CSV remains untouched so validation properly rejects it.
    unrelated = pd.DataFrame({"foo": [1, 2], "bar": ["a", "b"]})
    aug_unrelated = augment_forecast_dataframe(unrelated, cfg, expected)
    assert list(aug_unrelated.columns) == ["foo", "bar"]
