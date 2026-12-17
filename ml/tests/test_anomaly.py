"""Unit tests for unsupervised IsolationForest anomaly detection and sparse TruncatedSVD."""

import io

import numpy as np
import pandas as pd
import pytest

from ml.anomaly import AnomalyValidationError, iter_anomaly_csv_chunks, run_anomaly_detection
from ml.preprocessing import PreprocessingConfig


def _outlier_df(
    rows: int = 120,
    *,
    n_outliers: int = 4,
    high_cardinality: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(17)
    inliers = max(0, rows - n_outliers)
    spend = np.concatenate(
        [
            rng.normal(50.0, 4.0, size=inliers),
            np.full(n_outliers, 480.0),
        ]
    )
    frequency = np.concatenate(
        [
            rng.normal(10.0, 1.2, size=inliers),
            np.full(n_outliers, 65.0),
        ]
    )
    tier = np.concatenate(
        [
            rng.choice(["bronze", "silver", "gold"], size=inliers),
            np.repeat("enterprise", n_outliers),
        ]
    )
    data: dict[str, object] = {"spend": spend, "frequency": frequency, "tier": tier}
    if high_cardinality:
        data["account_code"] = [f"acct_{i % 65}" for i in range(rows)]
    df = pd.DataFrame(data)
    if rows > 10:
        df.loc[2, "spend"] = np.nan
        df.loc[4, "tier"] = None
    return df


def test_anomaly_determinism_outlier_recall_deviations_and_csv_parity() -> None:
    """Deterministic IsolationForest detects planted outliers, z-shifts, and streamed CSV parity."""
    df = _outlier_df(rows=100, n_outliers=4)
    snapshot = df.copy(deep=True)

    res_a = run_anomaly_detection(df, contamination=0.05, random_seed=42)
    res_b = run_anomaly_detection(df, contamination=0.05, random_seed=42)

    pd.testing.assert_frame_equal(df, snapshot)
    assert res_a == res_b
    assert res_a["row_count"] == 100
    assert res_a["anomaly_count"] == 5
    assert res_a["anomaly_rate_pct"] == 5.0
    assert res_a["score_threshold"] == 0.0
    assert res_a["sampled_for_scatter"] is False
    assert res_a["scatter_point_count"] == 100
    assert len(res_a["explained_variance_ratio"]) == 2
    assert len(res_a["feature_deviations"]) >= 2
    assert res_a["feature_deviations"][0]["direction"] == "higher"
    assert abs(res_a["feature_deviations"][0]["z_shift"]) > 5.0

    flagged_indices = {row["row_index"] for row in res_a["top_anomalies"]}
    assert {96, 97, 98, 99}.issubset(flagged_indices)
    assert res_a["top_anomalies"][0]["rank"] == 1
    assert res_a["top_anomalies"][0]["anomaly_score"] > 0.0

    csv_text = "".join(
        iter_anomaly_csv_chunks(
            df,
            contamination=0.05,
            random_seed=42,
            chunk_size=30,
        )
    )
    exported = pd.read_csv(io.StringIO(csv_text))
    assert len(exported) == 100
    assert "is_anomaly" in exported.columns
    assert "anomaly_score" in exported.columns
    assert int(exported["is_anomaly"].sum()) == res_a["anomaly_count"]
    assert float(exported["anomaly_score"].max()) == pytest.approx(
        res_a["max_anomaly_score"],
        abs=1e-6,
    )


def test_scatter_prioritizes_anomalies_and_handles_sparse_high_cardinality() -> None:
    """Downsampling to 600 points preserves planted anomalies and handles high-cardinality cols."""
    df = _outlier_df(rows=1_000, n_outliers=5, high_cardinality=True)
    res = run_anomaly_detection(df, contamination=0.02, random_seed=7)

    assert res["row_count"] == 1_000
    assert res["sampled_for_scatter"] is True
    assert res["scatter_point_count"] == 600
    assert res["feature_count"] <= 35

    scatter_anomalies = {pt["row_index"] for pt in res["points"] if pt["is_anomaly"]}
    assert {995, 996, 997, 998, 999}.issubset(scatter_anomalies)


def test_forced_outlier_none_warning_and_zero_anomaly_auto_case() -> None:
    """IQR outlier config is bypassed with warning and uniform auto runs tolerate 0 anomalies."""
    uniform_df = pd.DataFrame(
        {
            "metric_a": np.linspace(1.0, 2.0, 40),
            "metric_b": np.linspace(10.0, 11.0, 40),
        }
    )
    cfg = PreprocessingConfig(outlier_method="iqr_clip")

    res = run_anomaly_detection(
        uniform_df,
        contamination="auto",
        preprocessing_config=cfg,
        random_seed=42,
    )
    assert any("Bypassed configured outlier_method='iqr_clip'" in w for w in res["warnings"])
    assert res["row_count"] == 40
    if res["anomaly_count"] == 0:
        assert res["feature_deviations"] == []
        assert res["top_anomalies"] == []


def test_validation_guards_and_single_feature_svd_fallback() -> None:
    """Guard <8 cleaned rows, invalid contamination, and 1-feature 2D SVD fallback."""
    tiny = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]})
    with pytest.raises(AnomalyValidationError) as tiny_exc:
        run_anomaly_detection(tiny)
    assert tiny_exc.value.code == "INSUFFICIENT_ROWS"

    df = _outlier_df(rows=24, n_outliers=2)
    with pytest.raises(AnomalyValidationError) as bad_rate:
        run_anomaly_detection(df, contamination=0.5)
    assert bad_rate.value.code == "INVALID_CONTAMINATION"

    single_feat = run_anomaly_detection(df, selected_features=["spend"], contamination=0.1)
    assert single_feat["feature_count"] == 1
    assert single_feat["explained_variance_ratio"] == [1.0, 0.0]
    assert all(pt["y"] == 0.0 for pt in single_feat["points"])
