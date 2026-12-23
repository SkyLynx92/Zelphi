"""Unit tests for global feature importances and local single-prediction drivers."""

import numpy as np
import pandas as pd

from ml.forecasting import train_chronological_forecast
from ml.preprocessing import PreprocessingConfig
from ml.training import (
    TrainingConfig,
    compute_held_out_permutation_importance,
    extract_feature_importances,
    extract_inference_schema,
    load_pipeline_from_bytes,
    run_single_prediction,
    train_and_evaluate,
)


def _classification_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 80
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = np.where(x1 > 0, rng.normal(2.2, 0.4, size=n), rng.normal(-2.2, 0.4, size=n))
    city = np.where(np.arange(n) % 2 == 0, "NYC", "LA")
    target = np.where(x1 + 0.6 * x2 > 0, "yes", "no")
    return pd.DataFrame({"x1": x1, "x2": x2, "city": city, "purchased": target})


def _regression_df() -> pd.DataFrame:
    rng = np.random.default_rng(13)
    n = 60
    x1 = np.linspace(1.0, 30.0, num=n)
    x2 = rng.uniform(0.0, 4.0, size=n)
    cat = ["A", "B", "C"] * 20
    bonus = np.where(np.array(cat) == "A", 12.0, 0.0)
    y = 3.5 * x1 - 1.5 * x2 + bonus + 10.0
    return pd.DataFrame({"x1": x1, "x2": x2, "group": cat, "price": y})


def test_global_importances_rollup_across_linear_tree_and_permutation_models() -> None:
    """Verify coefficients, impurity, permutation, and dummy baseline extraction."""
    cls_df = _classification_df()
    reg_df = _regression_df()
    prep_cfg = PreprocessingConfig(
        numeric_imputation="median",
        numeric_scaling="standard",
        categorical_imputation="most_frequent",
        categorical_encoding="onehot",
    )

    # 1. LogisticRegression -> coefficients rolled up to original features
    lr_metrics, lr_bytes = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="purchased",
            models=["logistic_regression"],
            preprocessing=prep_cfg,
        ),
    )
    assert lr_metrics["feature_importance_method"] == "coefficients"
    lr_imps = lr_metrics["feature_importances"]
    assert {item["feature"] for item in lr_imps} <= {"x1", "x2", "city"}
    assert abs(sum(item["normalized_importance"] for item in lr_imps) - 1.0) < 1e-4
    # On-demand extraction from artifact bytes matches coefficients
    lr_pipe = load_pipeline_from_bytes(lr_bytes)
    schema_imps, schema_method = extract_feature_importances(lr_pipe)
    assert schema_method == "coefficients"
    assert len(schema_imps) == len(lr_imps)

    # 2. RandomForestClassifier -> impurity rolled up to original features
    rf_metrics, rf_bytes = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="purchased",
            models=["random_forest_classifier"],
            preprocessing=prep_cfg,
        ),
    )
    assert rf_metrics["feature_importance_method"] == "impurity"
    rf_imps = rf_metrics["feature_importances"]
    assert {item["feature"] for item in rf_imps} <= {"x1", "x2", "city"}
    assert abs(sum(item["normalized_importance"] for item in rf_imps) - 1.0) < 1e-4
    rf_schema = extract_inference_schema(load_pipeline_from_bytes(rf_bytes))
    assert rf_schema["feature_importance_method"] == "impurity"
    assert len(rf_schema["feature_importances"]) >= 1

    # 3. Ridge -> regression coefficients
    ridge_metrics, _ = train_and_evaluate(
        reg_df,
        TrainingConfig(
            task_type="regression",
            target_column="price",
            models=["ridge_regression"],
            preprocessing=prep_cfg,
        ),
    )
    assert ridge_metrics["feature_importance_method"] == "coefficients"
    assert {item["feature"] for item in ridge_metrics["feature_importances"]} <= {
        "x1",
        "x2",
        "group",
    }

    # 4. HistGradientBoostingClassifier & Regressor -> permutation importance
    hgb_cls_metrics, _ = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="purchased",
            models=["hist_gradient_boosting_classifier"],
            preprocessing=prep_cfg,
        ),
    )
    assert hgb_cls_metrics["feature_importance_method"] == "permutation"
    assert {item["feature"] for item in hgb_cls_metrics["feature_importances"]} <= {
        "x1",
        "x2",
        "city",
    }

    hgb_reg_metrics, _ = train_and_evaluate(
        reg_df,
        TrainingConfig(
            task_type="regression",
            target_column="price",
            models=["hist_gradient_boosting_regressor"],
            preprocessing=prep_cfg,
        ),
    )
    assert hgb_reg_metrics["feature_importance_method"] == "permutation"
    assert {item["feature"] for item in hgb_reg_metrics["feature_importances"]} <= {
        "x1",
        "x2",
        "group",
    }

    # 5. Dummy baseline -> empty importances, None method
    dummy_metrics, dummy_bytes = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="purchased",
            models=["dummy_classifier"],
            preprocessing=prep_cfg,
        ),
    )
    assert dummy_metrics["feature_importances"] == []
    assert dummy_metrics["feature_importance_method"] is None
    assert extract_feature_importances(load_pipeline_from_bytes(dummy_bytes)) == ([], None)


def test_local_batched_contributions_for_classification_and_regression() -> None:
    """Verify single-row batched local contributions compute signed baseline shifts."""
    cls_cfg = TrainingConfig(
        task_type="classification",
        target_column="purchased",
        models=["logistic_regression"],
    )
    _, cls_bytes = train_and_evaluate(_classification_df(), cls_cfg)
    cls_pipe = load_pipeline_from_bytes(cls_bytes)

    cls_pred = run_single_prediction(
        cls_pipe,
        "classification",
        {"x1": 3.0, "x2": 3.5, "city": "NYC"},
    )
    assert cls_pred["predicted_value"] == "yes"
    cls_contribs = cls_pred["contributions"]
    assert len(cls_contribs) >= 2
    # High x1 and x2 push positively toward "yes"
    by_feat = {c["feature"]: c for c in cls_contribs}
    assert by_feat["x2"]["direction"] == "positive"
    assert by_feat["x2"]["impact"] > 0
    assert by_feat["x2"]["baseline_value"] is not None
    # Ordered by descending abs(impact)
    abs_impacts = [abs(c["impact"]) for c in cls_contribs]
    assert abs_impacts == sorted(abs_impacts, reverse=True)

    # Regression contributions (large x1 should have strong positive impact over baseline)
    reg_cfg = TrainingConfig(
        task_type="regression",
        target_column="price",
        models=["ridge_regression"],
    )
    _, reg_bytes = train_and_evaluate(_regression_df(), reg_cfg)
    reg_pipe = load_pipeline_from_bytes(reg_bytes)
    reg_pred = run_single_prediction(
        reg_pipe,
        "regression",
        {"x1": 29.0, "x2": 3.8, "group": "C"},
    )
    reg_contribs = reg_pred["contributions"]
    assert len(reg_contribs) >= 2
    reg_map = {c["feature"]: c for c in reg_contribs}
    assert reg_map["x1"]["direction"] == "positive"
    assert reg_map["x1"]["impact"] > 0
    assert reg_map["x2"]["direction"] == "negative"
    assert reg_map["x2"]["impact"] < 0


def test_explainability_for_extra_trees_sgd_and_elastic_net() -> None:
    """Verify ExtraTrees impurity and SGD/ElasticNet coefficient rollups."""
    cls_df = _classification_df()
    reg_df = _regression_df()
    prep_cfg = PreprocessingConfig(
        numeric_imputation="median",
        numeric_scaling="standard",
        categorical_imputation="most_frequent",
        categorical_encoding="onehot",
    )

    et_cls_metrics, _ = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="purchased",
            models=["extra_trees_classifier"],
            preprocessing=prep_cfg,
        ),
    )
    assert et_cls_metrics["feature_importance_method"] == "impurity"
    assert {item["feature"] for item in et_cls_metrics["feature_importances"]} <= {
        "x1",
        "x2",
        "city",
    }
    assert len(et_cls_metrics["feature_importances"]) >= 1

    et_reg_metrics, _ = train_and_evaluate(
        reg_df,
        TrainingConfig(
            task_type="regression",
            target_column="price",
            models=["extra_trees_regressor"],
            preprocessing=prep_cfg,
        ),
    )
    assert et_reg_metrics["feature_importance_method"] == "impurity"
    assert len(et_reg_metrics["feature_importances"]) >= 1

    sgd_metrics, _ = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="purchased",
            models=["sgd_classifier"],
            preprocessing=prep_cfg,
        ),
    )
    assert sgd_metrics["feature_importance_method"] == "coefficients"
    assert {item["feature"] for item in sgd_metrics["feature_importances"]} <= {"x1", "x2", "city"}
    assert len(sgd_metrics["feature_importances"]) >= 1

    enet_metrics, _ = train_and_evaluate(
        reg_df,
        TrainingConfig(
            task_type="regression",
            target_column="price",
            models=["elastic_net"],
            preprocessing=prep_cfg,
        ),
    )
    assert enet_metrics["feature_importance_method"] == "coefficients"
    assert {item["feature"] for item in enet_metrics["feature_importances"]} <= {
        "x1",
        "x2",
        "group",
    }
    assert len(enet_metrics["feature_importances"]) >= 1


def test_held_out_permutation_importance_metrics_noisy_features_and_budget() -> None:
    """Verify held-out permutation importance scores, noisy <= 0 retention, and budgets."""
    rng = np.random.default_rng(101)
    n = 120
    signal = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    target = np.where(signal > 0.0, "yes", "no")
    cls_df = pd.DataFrame({"signal": signal, "noise": noise, "purchased": target})

    cls_metrics, _ = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="purchased",
            models=["hist_gradient_boosting_classifier"],
        ),
    )
    perm_cls = cls_metrics["permutation_importance"]
    assert perm_cls is not None
    assert perm_cls["metric"] == "f1_weighted"
    assert perm_cls["n_repeats"] == 5
    assert perm_cls["total_features"] == 2
    by_feat = {item["feature"]: item for item in perm_cls["items"]}
    assert by_feat["signal"]["importance_mean"] > 0.1
    assert by_feat["signal"]["importance_std"] >= 0.0
    assert by_feat["noise"]["importance_mean"] <= 0.0
    # HGB derives positive feature_importances from the single permutation pass
    assert cls_metrics["feature_importance_method"] == "permutation"
    assert [f["feature"] for f in cls_metrics["feature_importances"]] == ["signal"]

    # Dummy baseline skips permutation importance cleanly
    dummy_metrics, _ = train_and_evaluate(
        cls_df,
        TrainingConfig(
            task_type="classification",
            target_column="purchased",
            models=["dummy_classifier"],
        ),
    )
    assert dummy_metrics["permutation_importance"] is None

    # Wide feature count (>40 cols) shrinks budget to n_repeats=2 and max_rows=300
    wide_n = 420
    wide_cols = {
        f"f_{i:02d}": rng.normal(0.0, 1.0, size=wide_n).astype(np.float32) for i in range(42)
    }
    wide_y = 2.0 * wide_cols["f_00"] + rng.normal(0.0, 0.1, size=wide_n)
    wide_x = pd.DataFrame(wide_cols)
    reg_metrics, reg_bytes = train_and_evaluate(
        pd.concat([wide_x, pd.Series(wide_y, name="y")], axis=1),
        TrainingConfig(
            task_type="regression",
            target_column="y",
            models=["ridge_regression"],
        ),
    )
    assert reg_metrics["permutation_importance"] is not None
    assert reg_metrics["permutation_importance"]["metric"] == "rmse"
    wide_pipe = load_pipeline_from_bytes(reg_bytes)
    budget_perm = compute_held_out_permutation_importance(
        wide_pipe,
        wide_x,
        pd.Series(wide_y),
        task_type="regression",
        random_seed=42,
    )
    assert budget_perm is not None
    assert budget_perm["n_repeats"] == 2
    assert budget_perm["sample_size"] == 300
    assert budget_perm["total_features"] == 42
    assert len(budget_perm["items"]) == 25

    # Chronological forecast persists permutation_importance using tail rows
    ts_dates = pd.date_range("2026-01-01", periods=45, freq="D").strftime("%Y-%m-%d")
    ts_df = pd.DataFrame(
        {
            "order_date": ts_dates,
            "promo": [float(i % 3) for i in range(45)],
            "sales": [50.0 + i * 2.0 + float(i % 3) * 5.0 for i in range(45)],
        }
    )
    ts_metrics, _ = train_chronological_forecast(
        ts_df,
        TrainingConfig(
            task_type="regression",
            target_column="sales",
            split_strategy="chronological",
            time_column="order_date",
            forecast_horizon=5,
            models=["ridge_regression"],
        ),
    )
    assert ts_metrics["permutation_importance"] is not None
    assert ts_metrics["permutation_importance"]["metric"] == "rmse"
