"""Unit tests for safe vectorized derived feature engineering and validation rules."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from ml.features import apply_derived_features
from ml.preprocessing import (
    DerivedFeatureSpec,
    PreprocessingConfig,
    PreprocessingValidationError,
    apply_stateless_row_cleaning,
    build_cleaned_dataframe,
    preview_preprocessing_pipeline,
)
from ml.training import TrainingConfig, train_and_evaluate


def test_derived_feature_spec_and_config_validation() -> None:
    """Enforce identifier safety, reserved prefixes, arity, leakage, and conflict rules."""
    with pytest.raises(ValidationError):
        DerivedFeatureSpec(name="123_invalid", op="abs", source_col="price")

    for bad_prefix in ("ts_lag_1", "predicted_churn", "Conformal_Upper"):
        with pytest.raises(ValidationError):
            DerivedFeatureSpec(name=bad_prefix, op="abs", source_col="price")

    with pytest.raises(ValidationError):
        DerivedFeatureSpec(name="bad_ratio", op="ratio", source_col="price")

    with pytest.raises(ValidationError):
        DerivedFeatureSpec(name="bad_log", op="log1p", source_col="price", secondary_col="qty")

    # Max 15 rules
    sixteen_rules = [
        DerivedFeatureSpec(name=f"f_{i}", op="abs", source_col="price") for i in range(16)
    ]
    with pytest.raises(ValidationError):
        PreprocessingConfig(derived_features=sixteen_rules)

    # Duplicate names rejected
    with pytest.raises(ValidationError):
        PreprocessingConfig(
            derived_features=[
                DerivedFeatureSpec(name="dup_col", op="abs", source_col="price"),
                DerivedFeatureSpec(name="dup_col", op="square", source_col="price"),
            ]
        )

    # Target leakage rejected on PreprocessingConfig and TrainingConfig
    with pytest.raises(ValidationError):
        PreprocessingConfig(
            target_column="y",
            derived_features=[
                DerivedFeatureSpec(name="r", op="ratio", source_col="y", secondary_col="b")
            ],
        )
    with pytest.raises(ValidationError):
        PreprocessingConfig(
            target_column="y",
            derived_features=[DerivedFeatureSpec(name="y", op="abs", source_col="a")],
        )
    with pytest.raises(ValidationError):
        TrainingConfig(
            task_type="regression",
            target_column="y",
            models=["ridge_regression"],
            preprocessing=PreprocessingConfig(
                derived_features=[
                    DerivedFeatureSpec(name="bad", op="sum", source_col="a", secondary_col="y")
                ]
            ),
        )

    # Conflicts with drop_columns and pii_actions rejected
    with pytest.raises(ValidationError):
        PreprocessingConfig(
            drop_columns=["secret_id"],
            derived_features=[DerivedFeatureSpec(name="f1", op="abs", source_col="secret_id")],
        )
    for action in ("drop", "mask", "hash"):
        with pytest.raises(ValidationError):
            PreprocessingConfig(
                pii_actions={"email": action},
                derived_features=[
                    DerivedFeatureSpec(name="f1", op="date_month", source_col="email")
                ],
            )


def test_apply_derived_features_all_11_ops_edge_cases_and_float32() -> None:
    """Verify all 11 operations handle zero division, negatives, overflow, NaT, and float32."""
    raw = pd.DataFrame(
        {
            "a": [10.0, 5.0, -4.0, 1e25, np.nan],
            "b": [2.0, 0.0, 1e-15, 3.0, 4.0],
            "ts": [
                "2026-01-03",  # Saturday -> is_weekend=1, dayofweek=5, month=1
                "2026-06-15",  # Monday -> is_weekend=0, dayofweek=0, month=6
                "not-a-date",
                None,
                "2026-12-25",
            ],
        }
    )
    specs = [
        DerivedFeatureSpec(name="ab_ratio", op="ratio", source_col="a", secondary_col="b"),
        DerivedFeatureSpec(name="ab_diff", op="difference", source_col="a", secondary_col="b"),
        DerivedFeatureSpec(name="ab_sum", op="sum", source_col="a", secondary_col="b"),
        DerivedFeatureSpec(name="ab_prod", op="product", source_col="a", secondary_col="b"),
        DerivedFeatureSpec(name="a_log1p", op="log1p", source_col="a"),
        DerivedFeatureSpec(name="a_sq", op="square", source_col="a"),
        DerivedFeatureSpec(name="a_abs", op="abs", source_col="a"),
        DerivedFeatureSpec(name="dt_y", op="date_year", source_col="ts"),
        DerivedFeatureSpec(name="dt_m", op="date_month", source_col="ts"),
        DerivedFeatureSpec(name="dt_dow", op="date_dayofweek", source_col="ts"),
        DerivedFeatureSpec(name="dt_wknd", op="date_is_weekend", source_col="ts"),
    ]
    out = apply_derived_features(raw, specs, allow_missing_sources=False)

    for spec in specs:
        assert out[spec.name].dtype == np.float32

    # ratio divide-by-zero & ~1e-15 guarded to NaN
    assert out["ab_ratio"].iloc[0] == pytest.approx(5.0)
    assert pd.isna(out["ab_ratio"].iloc[1])
    assert pd.isna(out["ab_ratio"].iloc[2])
    # difference / sum / product
    assert out["ab_diff"].iloc[0] == pytest.approx(8.0)
    assert out["ab_sum"].iloc[0] == pytest.approx(12.0)
    assert out["ab_prod"].iloc[0] == pytest.approx(20.0)
    # log1p negative -> NaN
    assert out["a_log1p"].iloc[0] == pytest.approx(np.log1p(10.0), rel=1e-5)
    assert pd.isna(out["a_log1p"].iloc[2])
    # square float32 overflow (1e25 ** 2 = 1e50 > float32 max) -> NaN
    assert out["a_sq"].iloc[0] == pytest.approx(100.0)
    assert pd.isna(out["a_sq"].iloc[3])
    # abs
    assert out["a_abs"].iloc[2] == pytest.approx(4.0)
    # datetime extraction & NaT preservation
    assert out["dt_y"].iloc[0] == pytest.approx(2026.0)
    assert out["dt_m"].iloc[1] == pytest.approx(6.0)
    assert out["dt_dow"].iloc[0] == pytest.approx(5.0)
    assert out["dt_wknd"].iloc[0] == pytest.approx(1.0)
    assert out["dt_wknd"].iloc[1] == pytest.approx(0.0)
    assert pd.isna(out["dt_y"].iloc[2])
    assert pd.isna(out["dt_wknd"].iloc[3])

    # Name collision rejected when allow_missing_sources=False
    with pytest.raises(PreprocessingValidationError) as exc_info:
        apply_derived_features(
            raw,
            [DerivedFeatureSpec(name="a", op="abs", source_col="b")],
            allow_missing_sources=False,
        )
    assert exc_info.value.code == "DERIVED_NAME_COLLISION"


def test_derived_features_integrate_with_cleaning_preview_and_training() -> None:
    """Verify selected_features union, Cleaned CSV, preview, and supervised training."""
    rng = np.random.default_rng(11)
    n = 40
    price = np.linspace(20.0, 200.0, num=n)
    qty = np.array([1.0, 2.0, 4.0, 5.0] * 10)
    order_date = [f"2026-{(i % 12) + 1:02d}-10" for i in range(n)]
    revenue = (price / qty) * 2.0 + rng.normal(0.0, 0.1, size=n)
    df = pd.DataFrame({"price": price, "qty": qty, "order_date": order_date, "revenue": revenue})

    specs = [
        DerivedFeatureSpec(name="unit_price", op="ratio", source_col="price", secondary_col="qty"),
        DerivedFeatureSpec(name="order_month", op="date_month", source_col="order_date"),
    ]
    prep_cfg = PreprocessingConfig(
        target_column="revenue",
        selected_features=["unit_price", "order_month"],
        derived_features=specs,
    )

    cleaned, stats = apply_stateless_row_cleaning(df, prep_cfg)
    assert stats["derived_features_added"] == 2
    assert "unit_price" in cleaned.columns
    assert "order_month" in cleaned.columns

    exported = build_cleaned_dataframe(df, prep_cfg)
    assert list(exported.columns) == ["revenue", "unit_price", "order_month"]

    preview = preview_preprocessing_pipeline(df, prep_cfg)
    assert preview["summary"]["derived_features_added"] == 2
    assert set(preview["output_columns"]) == {"unit_price", "order_month"}
    assert any("Feature engineering (2 derived cols)" in step for step in preview["pipeline_steps"])

    metrics, _ = train_and_evaluate(
        df,
        TrainingConfig(
            task_type="regression",
            target_column="revenue",
            models=["ridge_regression"],
            preprocessing=prep_cfg,
        ),
    )
    assert metrics["best_model_name"] == "ridge_regression"
    assert metrics["permutation_importance"] is not None
    assert {item["feature"] for item in metrics["permutation_importance"]["items"]} == {
        "unit_price",
        "order_month",
    }
