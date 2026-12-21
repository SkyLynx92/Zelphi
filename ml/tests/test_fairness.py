"""Unit tests for ml.fairness subgroup slicing and bias auditing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.fairness import FairnessValidationError, compute_fairness_audit


def test_binary_classification_fairness_pass_and_disparity() -> None:
    """Verify binary classification selection rate, disparate impact, and TPR/FPR gaps."""
    # Group A (n=12): 8/12 = 0.6667 pred pos rate, TP=6, FP=2, FN=0, TN=4 -> TPR=1.0, FPR=0.3333
    # Group B (n=12): 4/12 = 0.3333 pred pos rate -> ratio = 0.5 < 0.80 (fails 4/5 rule)
    y_true = pd.Series(
        ["1"] * 6 + ["0"] * 6 + ["1"] * 6 + ["0"] * 6,
    )
    y_pred = pd.Series(
        ["1"] * 6 + ["1"] * 2 + ["0"] * 4 + ["1"] * 4 + ["0"] * 2 + ["0"] * 6,
    )
    slice_series = pd.Series(["Group_A"] * 12 + ["Group_B"] * 12)

    audit = compute_fairness_audit(
        task_type="classification",
        y_true=y_true,
        y_pred=y_pred,
        slice_series=slice_series,
        slice_column="region",
        target_column="approved",
        reference_group="Group_A",
    )

    assert audit["evaluated_rows"] == 24
    assert audit["positive_label"] == "1"
    assert audit["reference_group"] == "Group_A"
    summary = audit["summary"]
    assert summary["demographic_parity_diff"] == pytest.approx(0.3334, abs=1e-3)
    assert summary["disparate_impact_ratio"] == pytest.approx(0.5, abs=1e-3)
    assert summary["passes_four_fifths_rule"] is False
    assert summary["equal_opportunity_gap"] == pytest.approx(0.3333, abs=1e-3)
    assert summary["equalized_odds_gap"] == pytest.approx(0.3333, abs=1e-3)


def test_multiclass_classification_uses_one_vs_rest_positive_label() -> None:
    """Verify multiclass slicing computes one-vs-rest metrics for requested positive_label."""
    y_true = pd.Series(["gold"] * 6 + ["silver"] * 6 + ["bronze"] * 12)
    y_pred = pd.Series(["gold"] * 5 + ["silver"] * 7 + ["bronze"] * 12)
    slice_series = pd.Series(["urban"] * 12 + ["rural"] * 12)

    audit = compute_fairness_audit(
        task_type="classification",
        y_true=y_true,
        y_pred=y_pred,
        slice_series=slice_series,
        slice_column="tier_area",
        target_column="plan",
        positive_label="gold",
    )

    assert audit["positive_label"] == "gold"
    assert set(audit["available_classes"]) == {"gold", "silver", "bronze"}
    by_group = {row["group"]: row for row in audit["subgroups"]}
    assert by_group["urban"]["positive_rate"] == pytest.approx(5 / 12, abs=1e-3)
    assert by_group["rural"]["positive_rate"] == 0.0
    assert by_group["rural"]["recall"] is None


def test_regression_fairness_residual_direction_and_rmse_ratio() -> None:
    """Verify regression subgroup RMSE, MAE, signed mean_residual, and worst/best ratio."""
    # Group north (n=10): predicted is consistently +2 above actual (over-prediction bias)
    # Group south (n=10): predicted is consistently -1 below actual (under-prediction bias)
    y_true = np.array([10.0] * 10 + [20.0] * 10)
    y_pred = np.array([12.0] * 10 + [19.0] * 10)
    slice_series = pd.Series(["north"] * 10 + ["south"] * 10)

    audit = compute_fairness_audit(
        task_type="regression",
        y_true=y_true,
        y_pred=y_pred,
        slice_series=slice_series,
        slice_column="zone",
        target_column="price",
    )

    by_group = {row["group"]: row for row in audit["subgroups"]}
    assert by_group["north"]["rmse"] == pytest.approx(2.0)
    assert by_group["north"]["mean_residual"] == pytest.approx(2.0)
    assert by_group["south"]["rmse"] == pytest.approx(1.0)
    assert by_group["south"]["mean_residual"] == pytest.approx(-1.0)
    assert audit["summary"]["worst_group_rmse"] == pytest.approx(2.0)
    assert audit["summary"]["best_group_rmse"] == pytest.approx(1.0)
    assert audit["summary"]["worst_group_rmse_ratio"] == pytest.approx(2.0)
    assert audit["summary"]["max_abs_mean_residual"] == pytest.approx(2.0)


def test_numeric_quantile_binning_creates_clean_intervals() -> None:
    """Numeric slice columns with > num_bins unique values are binned into clean intervals."""
    ages = np.linspace(20, 60, 40)
    y_true = pd.Series(["1" if i % 2 == 0 else "0" for i in range(40)])
    y_pred = y_true.copy()

    audit = compute_fairness_audit(
        task_type="classification",
        y_true=y_true,
        y_pred=y_pred,
        slice_series=pd.Series(ages),
        slice_column="age",
        target_column="approved",
        num_bins=4,
    )

    assert audit["slice_kind"] == "numeric_binned"
    assert len(audit["subgroups"]) == 4
    assert audit["subgroups"][0]["group"].startswith("[20.0,")
    assert all(row["count"] == 10 for row in audit["subgroups"])


def test_top8_capping_and_low_sample_exclusion_prevent_false_four_fifths_failure() -> None:
    """Low-sample '< 10' __other__ buckets are tagged and excluded from headline disparity."""
    groups: list[str] = []
    y_true: list[str] = []
    y_pred: list[str] = []

    # 8 main groups (n=10 each) with identical 60% positive prediction rate
    for idx in range(8):
        grp = f"C{idx}"
        groups.extend([grp] * 10)
        y_true.extend(["1"] * 6 + ["0"] * 4)
        y_pred.extend(["1"] * 6 + ["0"] * 4)

    # 2 rare categories -> collapsed into '__other__' with n=4 and 0% predicted rate
    for grp in ("RareX", "RareY"):
        groups.extend([grp] * 2)
        y_true.extend(["0", "0"])
        y_pred.extend(["0", "0"])

    audit = compute_fairness_audit(
        task_type="classification",
        y_true=pd.Series(y_true),
        y_pred=pd.Series(y_pred),
        slice_series=pd.Series(groups),
        slice_column="country",
        target_column="converted",
    )

    subgroups_by_name = {row["group"]: row for row in audit["subgroups"]}
    assert "__other__" in subgroups_by_name
    assert subgroups_by_name["__other__"]["count"] == 4
    assert subgroups_by_name["__other__"]["low_sample"] is True
    assert subgroups_by_name["__other__"]["positive_rate"] == 0.0

    # Headline ratios ignore '__other__' because 8 groups have n >= 10
    assert audit["summary"]["low_sample_excluded_count"] == 1
    assert audit["summary"]["disparate_impact_ratio"] == pytest.approx(1.0)
    assert audit["summary"]["passes_four_fifths_rule"] is True
    assert any("__other__" in w for w in audit["warnings"])


def test_zero_positive_reference_group_returns_none_with_warning() -> None:
    """Explicit zero-rate reference group yields None disparate_impact_ratio and clear warning."""
    y_true = pd.Series(["0"] * 10 + ["1"] * 5 + ["0"] * 5)
    y_pred = pd.Series(["0"] * 10 + ["1"] * 5 + ["0"] * 5)
    slice_series = pd.Series(["zero_grp"] * 10 + ["active_grp"] * 10)

    audit = compute_fairness_audit(
        task_type="classification",
        y_true=y_true,
        y_pred=y_pred,
        slice_series=slice_series,
        slice_column="segment",
        target_column="outcome",
        reference_group="zero_grp",
    )

    assert audit["reference_group"] == "zero_grp"
    assert audit["summary"]["disparate_impact_ratio"] is None
    assert audit["summary"]["passes_four_fifths_rule"] is None
    assert any("non-zero positive predictions" in w for w in audit["warnings"])


def test_validation_rejects_target_slice_and_single_subgroup() -> None:
    """Reject slice_column == target_column and single-group slices cleanly."""
    with pytest.raises(FairnessValidationError) as exc_same:
        compute_fairness_audit(
            task_type="classification",
            y_true=pd.Series(["0", "1"]),
            y_pred=pd.Series(["0", "1"]),
            slice_series=pd.Series(["a", "b"]),
            slice_column="target",
            target_column="target",
        )
    assert exc_same.value.code == "INVALID_SLICE_COLUMN"

    with pytest.raises(FairnessValidationError) as exc_one:
        compute_fairness_audit(
            task_type="classification",
            y_true=pd.Series(["0", "1", "0"]),
            y_pred=pd.Series(["0", "1", "0"]),
            slice_series=pd.Series(["only_one", "only_one", "only_one"]),
            slice_column="group_col",
            target_column="target",
        )
    assert exc_one.value.code == "INSUFFICIENT_SLICE_GROUPS"
