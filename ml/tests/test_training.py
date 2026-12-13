"""Unit tests for Milestone 5 ML training, evaluation, leakage, and reproducibility."""

import io

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.evaluation import evaluate_classification, evaluate_regression
from ml.preprocessing import PreprocessingConfig
from ml.training import (
    TrainingConfig,
    TrainingValidationError,
    inspect_target_column,
    train_and_evaluate,
)
from ml.training.trainer import _build_estimator


def _classification_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 40
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = np.where(x1 > 0, rng.normal(2.0, 0.5, size=n), rng.normal(-2.0, 0.5, size=n))
    city = np.where(np.arange(n) % 2 == 0, "NYC", "LA")
    target = np.where(x1 + 0.5 * x2 > 0, "yes", "no")
    df = pd.DataFrame({"x1": x1, "x2": x2, "city": city, "purchased": target})
    df.loc[3, "x1"] = np.nan
    df.loc[5, "city"] = None
    df.loc[7, "purchased"] = None
    return df


def _regression_df() -> pd.DataFrame:
    x1 = np.linspace(1.0, 20.0, num=30)
    x2 = (np.arange(30) % 3).astype(float)
    cat = ["A", "B", "C"] * 10
    y = 3.0 * x1 - 2.0 * x2 + 10.0
    return pd.DataFrame({"x1": x1, "x2": x2, "group": cat, "price": y})


def test_classification_training_reproducibility_immutability_and_artifact() -> None:
    """Verify leak-free classification training, baseline inclusion, and joblib artifact."""
    df = _classification_df()
    snapshot = df.copy(deep=True)
    cfg = TrainingConfig(
        task_type="classification",
        target_column="purchased",
        models=["logistic_regression", "random_forest_classifier"],
        test_size=0.25,
        random_seed=42,
        stratify=True,
        preprocessing=PreprocessingConfig(
            numeric_imputation="median",
            numeric_scaling="standard",
            categorical_imputation="most_frequent",
            categorical_encoding="onehot",
        ),
    )

    metrics_1, artifact_1 = train_and_evaluate(df, cfg)
    metrics_2, _ = train_and_evaluate(df, cfg)

    pd.testing.assert_frame_equal(df, snapshot)
    assert metrics_1 == metrics_2
    assert metrics_1["split"]["fitted_on_train_only"] is True
    assert metrics_1["baseline_model_name"] == "dummy_classifier"
    model_names = [m["model_name"] for m in metrics_1["models"]]
    assert "dummy_classifier" in model_names
    assert "logistic_regression" in model_names
    assert "random_forest_classifier" in model_names

    best = metrics_1["models"][0]["metrics"]
    assert best["accuracy"] is not None
    assert best["f1_weighted"] is not None
    assert best["confusion_matrix"]["labels"] == ["no", "yes"]

    loaded_pipe = joblib.load(io.BytesIO(artifact_1))
    preds = loaded_pipe.predict(df.dropna().drop(columns=["purchased"]).iloc[:3])
    assert len(preds) == 3


def test_regression_training_and_safe_unavailable_metrics() -> None:
    """Verify regression metrics and ensure invalid/degenerate metrics return None safely."""
    df = _regression_df()
    cfg = TrainingConfig(
        task_type="regression",
        target_column="price",
        models=["ridge_regression", "hist_gradient_boosting_regressor"],
        test_size=0.2,
        random_seed=42,
    )
    metrics, _ = train_and_evaluate(df, cfg)
    assert metrics["primary_metric"] == "rmse"
    assert metrics["baseline_model_name"] == "dummy_regressor"
    best = metrics["models"][0]["metrics"]
    assert best["rmse"] is not None
    assert best["mae"] is not None
    assert best["r2"] is not None
    assert len(best["actual_vs_predicted"]) == metrics["split"]["test_rows"]

    # Degenerate single-class y_true -> ROC-AUC must be None (never fabricated)
    cls_deg = evaluate_classification(
        ["yes", "yes"], ["yes", "yes"], [[0.2, 0.8], [0.1, 0.9]], labels=["no", "yes"]
    )
    assert cls_deg["roc_auc"] is None
    assert "fewer than 2 classes" in str(cls_deg["roc_auc_note"])

    # Constant regression target -> R2 must be None
    reg_deg = evaluate_regression([5.0, 5.0, 5.0], [4.9, 5.0, 5.1])
    assert reg_deg["r2"] is None


def test_target_inspection_leakage_warnings_and_invalid_targets() -> None:
    """Verify target inspection detects leakage columns and rejects invalid/constant targets."""
    df = pd.DataFrame(
        {
            "f1": np.linspace(1.0, 15.0, 15),
            "leaky_copy": np.linspace(1.0, 15.0, 15) * 2.0,
            "target": np.linspace(1.0, 15.0, 15) * 2.0,
            "const_col": ["same"] * 15,
        }
    )
    info = inspect_target_column(df, "target")
    assert info["suggested_task"] == "regression"
    assert any("leaky_copy" in w for w in info["leakage_warnings"])

    with pytest.raises(TrainingValidationError) as exc_const:
        inspect_target_column(df, "const_col")
    assert exc_const.value.code == "INVALID_TARGET"

    with pytest.raises(TrainingValidationError) as exc_missing:
        inspect_target_column(df, "missing_col")
    assert exc_missing.value.code == "TARGET_NOT_FOUND"


def test_training_deterministically_caps_rows_when_exceeding_max_training_rows() -> None:
    """Deterministic seed sampling bounds training rows without mutating input DataFrame."""
    df = _regression_df()
    cfg = TrainingConfig(
        task_type="regression",
        target_column="price",
        models=["ridge_regression"],
        test_size=0.2,
        random_seed=42,
    )
    metrics_1, _ = train_and_evaluate(df, cfg, max_training_rows=20)
    metrics_2, _ = train_and_evaluate(df, cfg, max_training_rows=20)

    assert metrics_1 == metrics_2
    assert metrics_1["split"]["training_sampled"] is True
    assert metrics_1["split"]["train_rows"] + metrics_1["split"]["test_rows"] == 20
    assert any("Deterministically sampled 20 of 30 rows" in w for w in metrics_1["warnings"])


def test_bounded_estimators_and_high_cardinality_rf_hgb_training() -> None:
    """Verify bounded RAM hyperparameters and RF/HGB training with high-cardinality onehot."""
    rf_cls = _build_estimator("random_forest_classifier", 42)
    assert rf_cls.n_estimators == 40
    assert rf_cls.max_depth == 12
    assert rf_cls.min_samples_leaf == 2
    assert rf_cls.max_features == "sqrt"
    assert rf_cls.n_jobs == 1

    rf_reg = _build_estimator("random_forest_regressor", 42)
    assert rf_reg.n_estimators == 40
    assert rf_reg.max_depth == 12
    assert rf_reg.min_samples_leaf == 2
    assert rf_reg.max_features == "sqrt"
    assert rf_reg.n_jobs == 1

    hgb_cls = _build_estimator("hist_gradient_boosting_classifier", 42)
    assert hgb_cls.max_iter == 60
    assert hgb_cls.max_depth == 8
    assert hgb_cls.max_bins == 128

    hgb_reg = _build_estimator("hist_gradient_boosting_regressor", 42)
    assert hgb_reg.max_iter == 60
    assert hgb_reg.max_depth == 8
    assert hgb_reg.max_bins == 128

    assert _build_estimator("logistic_regression", 42).max_iter == 300
    assert _build_estimator("ridge_regression", 42).max_iter == 300

    emails = [f"id_{i}@example.com" for i in range(500)] + [
        "vip@example.com",
        "std@example.com",
    ] * 12
    n = len(emails)
    rng = np.random.default_rng(23)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.uniform(0.0, 10.0, size=n)
    cls_target = np.where(x1 + (x2 - 5.0) * 0.3 > 0, "yes", "no")
    reg_target = 2.5 * x1 + 0.8 * x2 + 5.0

    cls_df = pd.DataFrame({"x1": x1, "x2": x2, "email": emails, "label": cls_target})
    cls_cfg = TrainingConfig(
        task_type="classification",
        target_column="label",
        models=["random_forest_classifier", "hist_gradient_boosting_classifier"],
        test_size=0.2,
        random_seed=42,
    )
    cls_metrics, cls_artifact = train_and_evaluate(cls_df, cls_cfg)
    cls_names = {m["model_name"] for m in cls_metrics["models"]}
    assert {
        "dummy_classifier",
        "random_forest_classifier",
        "hist_gradient_boosting_classifier",
    } <= cls_names
    cls_pipe = joblib.load(io.BytesIO(cls_artifact))
    assert "cast" in cls_pipe.named_steps
    assert len(cls_pipe.predict(cls_df.drop(columns=["label"]).iloc[:4])) == 4

    reg_df = pd.DataFrame({"x1": x1, "x2": x2, "email": emails, "price": reg_target})
    reg_cfg = TrainingConfig(
        task_type="regression",
        target_column="price",
        models=["random_forest_regressor", "hist_gradient_boosting_regressor"],
        test_size=0.2,
        random_seed=42,
    )
    reg_metrics, reg_artifact = train_and_evaluate(reg_df, reg_cfg)
    reg_names = {m["model_name"] for m in reg_metrics["models"]}
    assert {
        "dummy_regressor",
        "random_forest_regressor",
        "hist_gradient_boosting_regressor",
    } <= reg_names
    reg_pipe = joblib.load(io.BytesIO(reg_artifact))
    assert "cast" in reg_pipe.named_steps
    assert len(reg_pipe.predict(reg_df.drop(columns=["price"]).iloc[:4])) == 4


def test_extra_trees_sgd_and_elastic_net_models_and_config_validation() -> None:
    """Verify 4 new models hyperparameters, task allowlists, and sparse high-cardinality fit."""
    et_cls = _build_estimator("extra_trees_classifier", 42)
    assert et_cls.n_estimators == 40
    assert et_cls.max_depth == 12
    assert et_cls.min_samples_leaf == 2
    assert et_cls.max_features == "sqrt"
    assert et_cls.n_jobs == 1

    sgd_cls = _build_estimator("sgd_classifier", 42)
    assert sgd_cls.loss == "log_loss"
    assert sgd_cls.penalty == "l2"
    assert sgd_cls.max_iter == 1000
    assert sgd_cls.tol == 1e-3

    et_reg = _build_estimator("extra_trees_regressor", 42)
    assert et_reg.n_estimators == 40
    assert et_reg.max_depth == 12
    assert et_reg.min_samples_leaf == 2
    assert et_reg.max_features == "sqrt"
    assert et_reg.n_jobs == 1

    enet = _build_estimator("elastic_net", 42)
    assert enet.alpha == 0.1
    assert enet.l1_ratio == 0.5
    assert enet.max_iter == 500

    # Opposite task types must be rejected
    with pytest.raises(ValueError, match="not supported"):
        TrainingConfig(
            task_type="regression",
            target_column="price",
            models=["sgd_classifier"],
        )
    with pytest.raises(ValueError, match="not supported"):
        TrainingConfig(
            task_type="classification",
            target_column="label",
            models=["elastic_net"],
        )

    emails = [f"user_{i}@example.com" for i in range(500)] + [
        "vip@example.com",
        "std@example.com",
    ] * 12
    n = len(emails)
    rng = np.random.default_rng(31)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.uniform(0.0, 10.0, size=n)
    cls_target = np.where(x1 + (x2 - 5.0) * 0.4 > 0, "yes", "no")
    reg_target = 3.0 * x1 + 1.2 * x2 + 4.0

    cls_df = pd.DataFrame({"x1": x1, "x2": x2, "email": emails, "label": cls_target})
    cls_metrics, cls_artifact = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="label",
            models=["extra_trees_classifier", "sgd_classifier"],
            test_size=0.2,
            random_seed=42,
        ),
    )
    cls_names = {m["model_name"] for m in cls_metrics["models"]}
    assert {"dummy_classifier", "extra_trees_classifier", "sgd_classifier"} <= cls_names
    cls_pipe = joblib.load(io.BytesIO(cls_artifact))
    assert len(cls_pipe.predict(cls_df.drop(columns=["label"]).iloc[:4])) == 4

    reg_df = pd.DataFrame({"x1": x1, "x2": x2, "email": emails, "price": reg_target})
    reg_metrics, reg_artifact = train_and_evaluate(
        reg_df,
        TrainingConfig(
            task_type="regression",
            target_column="price",
            models=["extra_trees_regressor", "elastic_net"],
            test_size=0.2,
            random_seed=42,
        ),
    )
    reg_names = {m["model_name"] for m in reg_metrics["models"]}
    assert {"dummy_regressor", "extra_trees_regressor", "elastic_net"} <= reg_names
    reg_pipe = joblib.load(io.BytesIO(reg_artifact))
    assert len(reg_pipe.predict(reg_df.drop(columns=["price"]).iloc[:4])) == 4


def test_kfold_cross_validation_classification_and_regression() -> None:
    """Verify optional 3-Fold CV for classification/regression and default None behavior."""
    cls_df = _classification_df()
    off_cfg = TrainingConfig(
        task_type="classification",
        target_column="purchased",
        models=["logistic_regression"],
        test_size=0.25,
        random_seed=42,
    )
    off_metrics, _ = train_and_evaluate(cls_df, off_cfg)
    assert off_metrics["cv_folds"] is None
    assert off_metrics["cv_metric"] is None
    for entry in off_metrics["models"]:
        assert entry["cv_mean"] is None
        assert entry["cv_std"] is None

    cls_cv_cfg = TrainingConfig(
        task_type="classification",
        target_column="purchased",
        models=["logistic_regression", "random_forest_classifier"],
        test_size=0.25,
        random_seed=42,
        cv_folds=3,
    )
    cls_cv_metrics, cls_cv_artifact = train_and_evaluate(cls_df, cls_cv_cfg)
    assert cls_cv_metrics["cv_folds"] == 3
    assert cls_cv_metrics["cv_metric"] == "f1_weighted"
    assert cls_cv_metrics["split"]["fitted_on_train_only"] is True
    for entry in cls_cv_metrics["models"]:
        assert isinstance(entry["cv_mean"], float)
        assert isinstance(entry["cv_std"], float)
        assert 0.0 <= entry["cv_mean"] <= 1.0
        assert entry["cv_std"] >= 0.0
    # Held-out test artifact and metrics remain intact
    assert joblib.load(io.BytesIO(cls_cv_artifact)).predict(
        cls_df.dropna().drop(columns=["purchased"]).iloc[:2]
    ).shape == (2,)

    reg_df = _regression_df()
    reg_cv_cfg = TrainingConfig(
        task_type="regression",
        target_column="price",
        models=["ridge_regression"],
        test_size=0.2,
        random_seed=42,
        cv_folds=3,
    )
    reg_cv_metrics, _ = train_and_evaluate(reg_df, reg_cv_cfg)
    assert reg_cv_metrics["cv_folds"] == 3
    assert reg_cv_metrics["cv_metric"] == "rmse"
    for entry in reg_cv_metrics["models"]:
        assert isinstance(entry["cv_mean"], float)
        assert isinstance(entry["cv_std"], float)
        assert entry["cv_mean"] >= 0.0
        assert entry["cv_std"] >= 0.0


def test_kfold_validation_edge_cases_and_invalid_values() -> None:
    """Reject invalid cv_folds and handle minority-class fallback and small splits safely."""
    from pydantic import ValidationError

    for invalid_folds in (2, 4, 10):
        with pytest.raises(ValidationError):
            TrainingConfig(
                task_type="classification",
                target_column="purchased",
                models=["logistic_regression"],
                cv_folds=invalid_folds,
            )

    # Minority class has only 2 samples in training split -> StratifiedKFold falls back to KFold
    df_minority = pd.DataFrame(
        {
            "x1": np.linspace(-3.0, 3.0, 24),
            "x2": np.arange(24, dtype=float),
            "target": ["A"] * 22 + ["B", "B"],
        }
    )
    minority_cfg = TrainingConfig(
        task_type="classification",
        target_column="target",
        models=["logistic_regression"],
        test_size=0.2,
        random_seed=42,
        stratify=False,
        cv_folds=5,
    )
    minority_metrics, _ = train_and_evaluate(df_minority, minority_cfg)
    assert minority_metrics["cv_folds"] == 5
    assert minority_metrics["cv_metric"] == "f1_weighted"
    assert any(
        "StratifiedKFold fell back to standard KFold" in w for w in minority_metrics["warnings"]
    )
    for entry in minority_metrics["models"]:
        assert isinstance(entry["cv_mean"], float)
        assert isinstance(entry["cv_std"], float)

    # Small training split (< cv_folds after iqr_drop_train) -> graceful skip with warning
    small_reg_df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 500.0],
            "x2": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
            "price": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0],
        }
    )
    small_cfg = TrainingConfig(
        task_type="regression",
        target_column="price",
        models=["ridge_regression"],
        test_size=0.5,
        random_seed=42,
        cv_folds=5,
        preprocessing=PreprocessingConfig(outlier_method="iqr_drop_train"),
    )
    small_metrics, _ = train_and_evaluate(small_reg_df, small_cfg)
    assert small_metrics["cv_folds"] == 5
    assert any("Cross-validation skipped" in w for w in small_metrics["warnings"])
    for entry in small_metrics["models"]:
        assert entry["cv_mean"] is None
        assert entry["cv_std"] is None
