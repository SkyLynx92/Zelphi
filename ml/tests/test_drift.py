"""Unit tests for the ML Data Drift & Batch Observability Engine."""

import numpy as np
import pandas as pd

from ml.drift import MAX_BASELINE_ROWS, compute_batch_drift


def _make_baseline(n: int = 200, *, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ages = rng.normal(loc=35.0, scale=6.0, size=n).round(2)
    segments = rng.choice(["free", "pro", "enterprise"], size=n, p=[0.5, 0.35, 0.15])
    const_col = np.full(n, 1.0)
    churn = np.where((ages > 38) | (segments == "free"), "yes", "no")
    spend = (ages * 120.0 + rng.normal(0.0, 200.0, size=n)).round(2)
    return pd.DataFrame(
        {
            "age": ages,
            "segment": segments,
            "const_flag": const_col,
            "churn": churn,
            "spend": spend,
        }
    )


def test_stable_distributions_classification_and_regression() -> None:
    """Matching batch distributions produce overall_status='stable' and low PSI."""
    baseline = _make_baseline(500, seed=10)
    batch = _make_baseline(400, seed=11)

    cls_report = compute_batch_drift(
        baseline_df=baseline,
        batch_df=batch.drop(columns=["churn", "spend"]),
        numeric_features=["age", "const_flag"],
        categorical_features=["segment"],
        task_type="classification",
        target_column="churn",
        batch_predictions=batch["churn"].to_numpy(),
    )
    assert cls_report["overall_status"] == "stable"
    assert cls_report["drifted_features_count"] == 0
    assert cls_report["unseen_category_features_count"] == 0
    assert cls_report["prediction_drift"]["status"] == "stable"
    assert cls_report["prediction_drift"]["psi"] < 0.10

    reg_report = compute_batch_drift(
        baseline_df=baseline,
        batch_df=batch.drop(columns=["churn", "spend"]),
        numeric_features=["age"],
        categorical_features=["segment"],
        task_type="regression",
        target_column="spend",
        batch_predictions=batch["spend"].to_numpy(dtype=np.float32),
    )
    assert reg_report["overall_status"] == "stable"
    assert reg_report["prediction_drift"]["psi"] < 0.10
    assert reg_report["prediction_drift"]["ks_pvalue"] is not None


def test_shifted_numeric_unseen_categories_and_constant_out_of_range() -> None:
    """Shifted numerics, unseen categoricals, and out-of-range constants are flagged cleanly."""
    baseline = _make_baseline(240, seed=7)
    rng = np.random.default_rng(99)
    batch = pd.DataFrame(
        {
            "age": rng.normal(loc=68.0, scale=4.0, size=60).round(2),
            "segment": rng.choice(["free", "vip_platinum", "partner_x"], size=60),
            "const_flag": np.concatenate([np.full(50, 1.0), np.full(10, 9.0)]),
        }
    )

    report = compute_batch_drift(
        baseline_df=baseline,
        batch_df=batch,
        numeric_features=["age", "const_flag"],
        categorical_features=["segment"],
        task_type="classification",
        target_column="churn",
        batch_predictions=np.full(60, "yes", dtype=object),
    )
    assert report["overall_status"] == "significant"
    assert report["drifted_features_count"] >= 2
    assert report["unseen_category_features_count"] == 1

    by_name = {item["feature"]: item for item in report["features"]}
    age_drift = by_name["age"]
    assert age_drift["status"] == "significant"
    assert age_drift["psi"] is not None and age_drift["psi"] >= 0.25
    assert age_drift["ks_stat"] is not None and age_drift["ks_stat"] > 0.7

    seg_drift = by_name["segment"]
    assert seg_drift["unseen_count"] == 2
    assert seg_drift["unseen_row_pct"] > 0.0
    assert set(seg_drift["unseen_values"]) == {"vip_platinum", "partner_x"}
    assert any(bin_row["label"] == "__other__" for bin_row in seg_drift["bins"])

    const_drift = by_name["const_flag"]
    assert const_drift["psi"] is not None and const_drift["psi"] >= 0.25
    assert [b["label"] for b in const_drift["bins"]] == ["= 1", "Out of range"]

    # Prediction drift should also detect strong shift toward "yes"
    assert report["prediction_drift"]["status"] == "significant"


def test_all_null_column_and_tiny_batch_guardrails() -> None:
    """All-null columns and <10-row batches degrade cleanly without dividing by zero."""
    baseline = _make_baseline(100, seed=1)
    tiny_batch = pd.DataFrame(
        {
            "age": [np.nan, np.nan, np.nan, np.nan, np.nan],
            "segment": ["free", None, "pro", None, "enterprise"],
            "const_flag": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )

    report = compute_batch_drift(
        baseline_df=baseline,
        batch_df=tiny_batch,
        numeric_features=["age", "const_flag"],
        categorical_features=["segment"],
        task_type="regression",
        target_column="spend",
        batch_predictions=np.array([4000.0, 4200.0, 4100.0, 4300.0, 4150.0], dtype=np.float32),
    )

    assert any("fewer than 10 rows" in w for w in report["warnings"])
    by_name = {item["feature"]: item for item in report["features"]}
    age_drift = by_name["age"]
    assert age_drift["missing_rate_batch"] == 1.0
    assert age_drift["missing_rate_delta"] == 1.0
    assert age_drift["psi"] is None
    assert age_drift["ks_stat"] is None
    assert all(b["batch_pct"] == 0.0 for b in age_drift["bins"])
    assert report["missing_spike_features_count"] >= 2


def test_legacy_large_baseline_is_deterministically_sampled() -> None:
    """Baselines above 5,000 rows are capped deterministically with a warning."""
    legacy_baseline = _make_baseline(MAX_BASELINE_ROWS + 350, seed=3)
    batch = _make_baseline(80, seed=4)

    report = compute_batch_drift(
        baseline_df=legacy_baseline,
        batch_df=batch.drop(columns=["churn", "spend"]),
        numeric_features=["age"],
        categorical_features=["segment"],
        task_type="classification",
        target_column="churn",
        batch_predictions=batch["churn"].to_numpy(),
    )
    assert report["baseline_sampled"] is True
    assert report["baseline_row_count"] == MAX_BASELINE_ROWS
    assert any("5,000" in w for w in report["warnings"])
