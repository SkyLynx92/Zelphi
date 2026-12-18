"""Unit tests for deep diagnostics builders and trainer diagnostics payload size."""

import json

import numpy as np
import pandas as pd

from ml.preprocessing.config import PreprocessingConfig
from ml.training import (
    TrainingConfig,
    build_binary_calibration,
    build_binary_threshold_curve,
    build_feature_bounds,
    build_top_errors,
    train_and_evaluate,
)


def test_binary_threshold_curve_and_calibration_handle_string_and_tiny_splits() -> None:
    """Threshold curve evaluates 21 points cleanly; calibration skips tiny/single-class splits."""
    y_true = np.array(
        ["no", "no", "yes", "yes", "no", "yes", "no", "yes", "yes", "no", "no", "yes"],
        dtype=object,
    )
    probs = np.array(
        [0.12, 0.25, 0.78, 0.85, 0.42, 0.65, 0.18, 0.91, 0.55, 0.31, 0.09, 0.88],
        dtype=float,
    )

    curve = build_binary_threshold_curve(y_true, probs, positive_label="yes", negative_label="no")
    assert curve is not None
    assert curve["positive_label"] == "yes"
    assert curve["negative_label"] == "no"
    assert len(curve["points"]) == 21
    assert curve["points"][0]["threshold"] == 0.01
    assert curve["points"][-1]["threshold"] == 0.99
    assert 0.01 <= curve["optimal_f1_threshold"] <= 0.99

    # Verify numeric 0/1 labels also work identically
    y_num = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1], dtype=int)
    num_curve = build_binary_threshold_curve(y_num, probs, positive_label=1, negative_label=0)
    assert num_curve is not None
    assert num_curve["optimal_f1_threshold"] == curve["optimal_f1_threshold"]

    cal = build_binary_calibration(y_true, probs, positive_label="yes")
    assert cal is not None
    assert 0.0 <= cal["brier_score"] <= 1.0
    assert cal["strategy"] == "quantile"
    assert len(cal["bins"]) >= 2

    # Tiny split (<10 rows) or single class skips calibration cleanly
    assert build_binary_calibration(y_true[:8], probs[:8], positive_label="yes") is None
    assert build_binary_calibration(np.array(["no"] * 12), np.linspace(0.1, 0.9, 12), "yes") is None


def test_top_errors_and_feature_bounds_preserve_indices_and_integer_flags() -> None:
    """Top errors rank worst misses/residuals; feature bounds detect int vs. float strictly."""
    x_train = pd.DataFrame(
        {
            "age": [22, 30, 45, 51, 38],
            "spend": [12.5, 45.25, 99.1, 15.0, 62.75],
            "segment": ["free", "pro", "pro", "enterprise", "free"],
        }
    )
    bounds = build_feature_bounds(
        x_train, numeric_features=["age", "spend"], categorical_features=["segment"]
    )
    assert bounds["age"]["type"] == "numeric"
    assert bounds["age"]["is_integer"] is True
    assert bounds["age"]["min"] == 22.0
    assert bounds["age"]["max"] == 51.0
    assert bounds["spend"]["is_integer"] is False
    assert bounds["segment"]["type"] == "categorical"
    assert bounds["segment"]["top_values"][0] in {"pro", "free"}

    x_test = pd.DataFrame(
        {
            "age": [25, 40, 60],
            "spend": [10.5, 50.0, 120.25],
            "segment": ["free", "pro", "enterprise"],
            "extra_1": [1, 2, 3],
            "extra_2": [4, 5, 6],
            "extra_3": [7, 8, 9],
            "extra_4": [10, 11, 12],
        },
        index=[101, 205, 309],
    )
    cls_errors = build_top_errors(
        x_test,
        y_test=pd.Series(["no", "yes", "no"], index=x_test.index),
        y_pred=np.array(["yes", "yes", "yes"], dtype=object),
        task_type="classification",
        top_feature_names=["age", "spend"],
        y_proba=np.array([[0.30, 0.70], [0.10, 0.90], [0.05, 0.95]]),
        classes=["no", "yes"],
        limit=20,
    )
    assert len(cls_errors) == 2
    assert cls_errors[0]["row_index"] == 309
    assert cls_errors[0]["confidence"] == 0.95
    assert len(cls_errors[0]["features"]) == 6

    reg_errors = build_top_errors(
        x_test,
        y_test=pd.Series([100.0, 200.0, 300.0], index=x_test.index),
        y_pred=np.array([98.0, 250.0, 290.0]),
        task_type="regression",
        top_feature_names=["spend", "age"],
        limit=20,
    )
    assert reg_errors[0]["row_index"] == 205
    assert reg_errors[0]["residual"] == -50.0
    assert reg_errors[0]["abs_error"] == 50.0


def test_trainer_diagnostics_payload_size_cap_and_multiclass_guard() -> None:
    """Binary runs persist bounded diagnostics <=12KB; multiclass omits binary-only curves."""
    rng = np.random.default_rng(42)
    n = 120
    age = rng.integers(20, 65, size=n)
    income = (age * 1500 + rng.normal(0, 5000, size=n)).round(2)
    plan = rng.choice(["free", "pro", "team"], size=n)
    churn = np.where((age > 45) | (plan == "free"), "yes", "no")

    binary_df = pd.DataFrame({"age": age, "income": income, "plan": plan, "churn": churn})
    bin_cfg = TrainingConfig(
        task_type="classification",
        target_column="churn",
        models=["dummy_classifier", "logistic_regression"],
        test_size=0.25,
        random_seed=42,
        preprocessing=PreprocessingConfig(target_column="churn"),
    )
    bin_metrics, _ = train_and_evaluate(binary_df, config=bin_cfg)
    assert bin_metrics["threshold_curve"] is not None
    assert bin_metrics["calibration"] is not None
    assert isinstance(bin_metrics["top_errors"], list)
    assert "age" in bin_metrics["feature_bounds"]
    assert bin_metrics["feature_bounds"]["age"]["is_integer"] is True

    diag_bytes = len(
        json.dumps(
            {
                "threshold_curve": bin_metrics["threshold_curve"],
                "calibration": bin_metrics["calibration"],
                "top_errors": bin_metrics["top_errors"],
                "feature_bounds": bin_metrics["feature_bounds"],
            }
        ).encode("utf-8")
    )
    assert diag_bytes <= 12 * 1024

    # Multiclass omits binary-only curves while keeping top_errors and bounds
    tier_target = rng.choice(["bronze", "silver", "gold"], size=n)
    multi_df = pd.DataFrame({"age": age, "income": income, "plan": plan, "tier": tier_target})
    multi_cfg = TrainingConfig(
        task_type="classification",
        target_column="tier",
        models=["dummy_classifier", "logistic_regression"],
        test_size=0.25,
        random_seed=42,
        preprocessing=PreprocessingConfig(target_column="tier"),
    )
    multi_metrics, _ = train_and_evaluate(multi_df, config=multi_cfg)
    assert multi_metrics["threshold_curve"] is None
    assert multi_metrics["calibration"] is None
    assert isinstance(multi_metrics["top_errors"], list)
    assert "age" in multi_metrics["feature_bounds"]
