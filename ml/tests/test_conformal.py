"""Unit tests for ml.conformal finite-sample split-conformal calibration & inference."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ml.conformal import (
    build_batch_conformal_columns,
    build_classification_conformal,
    build_regression_conformal,
    build_single_conformal_output,
    finite_sample_q_level,
    min_samples_for_level,
)
from ml.forecasting import train_chronological_forecast
from ml.training.config import TrainingConfig


def test_finite_sample_sample_size_thresholds_never_clamp() -> None:
    """Exact minimum held-out rows n=4 (80%), n=9 (90%), n=19 (95%) gate availability."""
    assert min_samples_for_level(0.80) == 4
    assert min_samples_for_level(0.90) == 9
    assert min_samples_for_level(0.95) == 19

    assert finite_sample_q_level(3, 0.80) is None
    assert finite_sample_q_level(4, 0.80) == pytest.approx(1.0)
    assert finite_sample_q_level(8, 0.90) is None
    assert finite_sample_q_level(9, 0.90) == pytest.approx(1.0)
    assert finite_sample_q_level(18, 0.95) is None
    assert finite_sample_q_level(19, 0.95) == pytest.approx(1.0)

    for n, expected in (
        (3, (False, False, False)),
        (4, (True, False, False)),
        (8, (True, False, False)),
        (9, (True, True, False)),
        (18, (True, True, False)),
        (19, (True, True, True)),
    ):
        yt = np.arange(n, dtype=float)
        yp = yt + 0.5
        res = build_regression_conformal(yt, yp)
        assert (
            res["levels"]["0.80"]["available"],
            res["levels"]["0.90"]["available"],
            res["levels"]["0.95"]["available"],
        ) == expected
        assert res["available"] is any(expected)


def test_regression_conformal_intervals_coverage_and_size_cap() -> None:
    """Verify monotonic q_hat widths, IQR scaling, single-row & batch outputs, and <=2KB cap."""
    rng = np.random.default_rng(7)
    y_true = rng.normal(loc=100.0, scale=15.0, size=60)
    y_pred = y_true + rng.normal(loc=0.0, scale=2.5, size=60)

    cal = build_regression_conformal(y_true, y_pred)
    assert cal["method"] == "split_conformal_residual"
    assert cal["available"] is True
    assert cal["calibration_n"] == 60
    assert cal["scale_reference"] == "iqr"
    assert cal["non_exchangeable_warning"] is False
    assert len(json.dumps(cal)) <= 2048

    q80 = cal["levels"]["0.80"]["q_hat"]
    q90 = cal["levels"]["0.90"]["q_hat"]
    q95 = cal["levels"]["0.95"]["q_hat"]
    assert 0.0 < q80 <= q90 <= q95
    assert cal["levels"]["0.80"]["calibration_coverage"] >= 0.80
    assert cal["levels"]["0.90"]["calibration_coverage"] >= 0.90
    assert cal["levels"]["0.95"]["calibration_coverage"] >= 0.95

    single = build_single_conformal_output(
        cal,
        task_type="regression",
        confidence_level=0.9,
        predicted_value=110.0,
    )
    assert single is not None
    assert single["available"] is True
    assert single["half_width"] == pytest.approx(q90)
    assert single["lower"] == pytest.approx(110.0 - q90)
    assert single["upper"] == pytest.approx(110.0 + q90)

    batch_cols = build_batch_conformal_columns(
        cal,
        task_type="regression",
        confidence_level=0.8,
        preds=np.array([100.0, 120.0]),
    )
    assert set(batch_cols) == {"conformal_lower", "conformal_upper"}
    assert batch_cols["conformal_lower"][0] == pytest.approx(100.0 - q80)
    assert batch_cols["conformal_upper"][1] == pytest.approx(120.0 + q80)


def test_classification_lac_sets_singleton_ambiguous_empty_and_non_probabilistic() -> None:
    """Verify LAC prediction sets across singleton, ambiguous, empty OOD, and y_proba=None."""
    # Uncalibrated None guard
    unavail = build_classification_conformal(["a", "b"], None, ["a", "b"])
    assert unavail["available"] is False
    assert "probabilities" in unavail["unavailable_reason"]

    # 20 calibration samples with max nonconformity score ~0.40
    # So at 90%/95% (q_hat = 0.40 -> cutoff = 0.60):
    # - probs [0.85, 0.10, 0.05] -> {"a"} (singleton, needs_review=False)
    # - probs [0.45, 0.45, 0.10] -> [] (empty at cutoff 0.60 -> needs_review=True)
    classes = ["a", "b", "c"]
    y_true = ["a"] * 10 + ["b"] * 10
    proba_rows = [[0.85, 0.10, 0.05]] * 9 + [[0.60, 0.30, 0.10]] + [[0.10, 0.85, 0.05]] * 10
    y_proba = np.asarray(proba_rows, dtype=np.float32)

    cal = build_classification_conformal(y_true, y_proba, classes)
    assert cal["method"] == "split_conformal_lac"
    assert cal["available"] is True
    assert len(json.dumps(cal)) <= 2048

    # Lower cutoff test for multi-label ambiguity: q_hat=0.65 -> prob cutoff=0.35
    ambiguous_probs = [
        {"label": "a", "probability": 0.48},
        {"label": "b", "probability": 0.47},
        {"label": "c", "probability": 0.05},
    ]
    cal_ambig = {
        **cal,
        "levels": {
            **cal["levels"],
            "0.90": {
                **cal["levels"]["0.90"],
                "available": True,
                "q_hat": 0.65,
                "prob_threshold": 0.35,
            },
        },
    }

    singleton_out = build_single_conformal_output(
        cal,
        task_type="classification",
        confidence_level=0.9,
        probabilities=[
            {"label": "a", "probability": 0.90},
            {"label": "b", "probability": 0.08},
            {"label": "c", "probability": 0.02},
        ],
    )
    assert singleton_out is not None
    assert singleton_out["prediction_set"] == ["a"]
    assert singleton_out["set_size"] == 1
    assert singleton_out["is_singleton"] is True
    assert singleton_out["needs_review"] is False

    ambig_out = build_single_conformal_output(
        cal_ambig,
        task_type="classification",
        confidence_level=0.9,
        probabilities=ambiguous_probs,
    )
    assert ambig_out is not None
    assert ambig_out["prediction_set"] == ["a", "b"]
    assert ambig_out["set_size"] == 2
    assert ambig_out["is_singleton"] is False
    assert ambig_out["needs_review"] is True

    empty_out = build_single_conformal_output(
        cal,
        task_type="classification",
        confidence_level=0.95,
        probabilities=[
            {"label": "a", "probability": 0.35},
            {"label": "b", "probability": 0.33},
            {"label": "c", "probability": 0.32},
        ],
    )
    assert empty_out is not None
    assert empty_out["prediction_set"] == []
    assert empty_out["set_size"] == 0
    assert empty_out["is_singleton"] is False
    assert empty_out["needs_review"] is True
    assert "Empty conformal prediction set" in (empty_out["warning"] or "")

    batch_cols = build_batch_conformal_columns(
        cal_ambig,
        task_type="classification",
        confidence_level=0.9,
        preds=np.array(["a", "a", "a"]),
        proba=np.array(
            [
                [0.90, 0.08, 0.02],
                [0.48, 0.47, 0.05],
                [0.34, 0.33, 0.33],
            ]
        ),
        classes=classes,
    )
    assert batch_cols["conformal_set"] == ["a", "a|b", ""]
    assert batch_cols["conformal_set_size"] == [1, 2, 0]
    assert batch_cols["needs_review"] == [False, True, True]


def test_chronological_forecast_emits_non_exchangeable_conformal() -> None:
    """Chronological forecasting emits split-conformal intervals with non_exchangeable_warning."""
    dates = [
        (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(60)
    ]
    df = pd.DataFrame(
        {
            "date": dates,
            "sales": [100.0 + i * 1.5 + (i % 4) * 2.0 for i in range(60)],
        }
    )
    cfg = TrainingConfig(
        task_type="regression",
        target_column="sales",
        models=["dummy_regressor", "ridge_regression"],
        split_strategy="chronological",
        time_column="date",
        test_size=0.35,
        forecast_horizon=5,
        enable_lag_features=True,
    )
    metrics, _ = train_chronological_forecast(df, cfg)
    conformal = metrics.get("conformal")
    assert isinstance(conformal, dict)
    assert conformal["available"] is True
    assert conformal["non_exchangeable_warning"] is True
    assert conformal["calibration_n"] >= 19
    assert conformal["levels"]["0.95"]["available"] is True
    assert "non-exchangeable" in (conformal["warning"] or "")
