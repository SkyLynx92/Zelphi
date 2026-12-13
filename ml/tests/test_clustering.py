"""Unit tests for unsupervised MiniBatchKMeans clustering and sparse TruncatedSVD."""

import io

import numpy as np
import pandas as pd
import pytest

from ml.clustering import ClusteringValidationError, iter_clustered_csv_chunks, run_clustering
from ml.preprocessing import PreprocessingConfig


def _segment_df(rows: int = 120, *, high_cardinality: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(17)
    per_cluster = rows // 3
    rem = rows - (per_cluster * 3)
    c0_n = per_cluster + rem
    c1_n = per_cluster
    c2_n = per_cluster

    f1 = np.concatenate(
        [
            rng.normal(-6.0, 0.5, size=c0_n),
            rng.normal(0.0, 0.5, size=c1_n),
            rng.normal(6.0, 0.5, size=c2_n),
        ]
    )
    f2 = np.concatenate(
        [
            rng.normal(-5.0, 0.5, size=c0_n),
            rng.normal(5.0, 0.5, size=c1_n),
            rng.normal(-4.0, 0.5, size=c2_n),
        ]
    )
    tier = np.concatenate(
        [
            np.repeat("bronze", c0_n),
            np.repeat("silver", c1_n),
            np.repeat("gold", c2_n),
        ]
    )
    data: dict[str, object] = {"spend": f1, "frequency": f2, "tier": tier}
    if high_cardinality:
        data["account_code"] = [f"acct_{i % 60}" for i in range(rows)]
    df = pd.DataFrame(data)
    df.loc[2, "spend"] = np.nan
    df.loc[4, "tier"] = None
    return df


def test_fixed_k_clustering_reproducibility_profiles_and_csv_export() -> None:
    """Fixed k=3 produces deterministic clusters, silhouette, SVD projection, and labeled CSV."""
    df = _segment_df(rows=90)
    snapshot = df.copy(deep=True)

    res_a = run_clustering(df, n_clusters=3, auto_k=False, random_seed=42)
    res_b = run_clustering(df, n_clusters=3, auto_k=False, random_seed=42)

    pd.testing.assert_frame_equal(df, snapshot)
    assert res_a == res_b
    assert res_a["n_clusters"] == 3
    assert res_a["auto_k_used"] is False
    assert res_a["k_scan"] == []
    assert res_a["row_count"] == 90
    assert res_a["sampled_for_scatter"] is False
    assert res_a["scatter_point_count"] == 90
    assert len(res_a["explained_variance_ratio"]) == 2
    assert res_a["silhouette_score"] is not None and res_a["silhouette_score"] > 0.4
    assert sum(c["count"] for c in res_a["clusters"]) == 90
    assert {c["label"] for c in res_a["clusters"]} == {"Cluster 1", "Cluster 2", "Cluster 3"}
    assert "spend" in res_a["clusters"][0]["numeric_means"]
    assert "tier" in res_a["clusters"][0]["categorical_modes"]

    csv_text = "".join(
        iter_clustered_csv_chunks(
            df,
            n_clusters=3,
            auto_k=False,
            random_seed=42,
            chunk_size=25,
        )
    )
    exported = pd.read_csv(io.StringIO(csv_text))
    assert len(exported) == 90
    assert {"cluster_id", "cluster_label"} <= set(exported.columns)
    counts_by_id = exported["cluster_id"].value_counts().to_dict()
    for cluster in res_a["clusters"]:
        assert counts_by_id[cluster["cluster_id"]] == cluster["count"]


def test_auto_k_scan_and_high_cardinality_sparse_inputs() -> None:
    """Auto-k scans bounded k=2..6 and handles high-cardinality sparse onehot features."""
    df = _segment_df(rows=180, high_cardinality=True)
    res = run_clustering(df, auto_k=True, random_seed=42)

    assert res["auto_k_used"] is True
    assert [item["k"] for item in res["k_scan"]] == [2, 3, 4, 5, 6]
    assert 2 <= res["n_clusters"] <= 6
    assert res["feature_count"] <= 35  # Cardinality-capped OneHotEncoder bounds width
    assert all(item["inertia"] >= 0.0 for item in res["k_scan"])


def test_clustering_scatter_cap_single_feature_and_validation_edges() -> None:
    """Caps scatter points at 600, supports 1-feature datasets, and rejects insufficient rows."""
    large_df = _segment_df(rows=900)
    capped = run_clustering(large_df, n_clusters=3, random_seed=42)
    assert capped["row_count"] == 900
    assert capped["sampled_for_scatter"] is True
    assert capped["scatter_point_count"] == 600
    assert len(capped["points"]) == 600
    assert {p["cluster_id"] for p in capped["points"]} == {0, 1, 2}

    # 1-feature dataset -> 2D projection pads second axis cleanly with 0.0
    one_col = pd.DataFrame({"val": [1.0, 1.5, 2.0, 10.0, 10.5, 11.0, 20.0, 20.5]})
    one_col_res = run_clustering(one_col, n_clusters=3, random_seed=42)
    assert one_col_res["feature_count"] == 1
    assert one_col_res["explained_variance_ratio"] == [1.0, 0.0]
    assert all(pt["y"] == 0.0 for pt in one_col_res["points"])

    # Too few rows (< 4) -> ClusteringValidationError
    tiny_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    with pytest.raises(ClusteringValidationError) as exc_small:
        run_clustering(tiny_df, n_clusters=2)
    assert exc_small.value.code == "INSUFFICIENT_ROWS"

    # n_clusters >= n_rows -> INVALID_CLUSTERS
    five_rows = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    with pytest.raises(ClusteringValidationError) as exc_k:
        run_clustering(five_rows, n_clusters=5)
    assert exc_k.value.code == "INVALID_CLUSTERS"

    # iqr_drop_train on passed PreprocessingConfig stays safe in unsupervised mode
    safe_prep = run_clustering(
        one_col,
        n_clusters=2,
        preprocessing_config=PreprocessingConfig(outlier_method="iqr_drop_train"),
    )
    assert safe_prep["n_clusters"] == 2
