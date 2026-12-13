"""API tests for on-demand dataset clustering and labeled CSV streaming."""

import io
from uuid import uuid4

import pandas as pd
from fastapi.testclient import TestClient

from services.api.app.config import Settings
from services.api.app.main import create_app
from services.api.tests.test_datasets_api import (
    InMemoryDatasetRepository,
    InMemoryDatasetStorage,
    InMemoryProjectRepository,
    StubTokenVerifier,
)
from services.api.tests.test_preprocessing_api import InMemoryPreprocessingConfigRepository


def _build_client() -> tuple[TestClient, dict[str, str], dict[str, str]]:
    app = create_app(
        Settings(
            _env_file=None,
            supabase_url="https://example.supabase.co",
            supabase_anon_key="anon",
        )
    )
    app.state.token_verifier = StubTokenVerifier()
    app.state.project_repository = InMemoryProjectRepository()
    app.state.dataset_repository = InMemoryDatasetRepository()
    app.state.dataset_storage = InMemoryDatasetStorage()
    app.state.preprocessing_config_repository = InMemoryPreprocessingConfigRepository()
    return (
        TestClient(app),
        {"Authorization": "Bearer token-user-a"},
        {"Authorization": "Bearer token-user-b"},
    )


def _upload_clustering_csv(client: TestClient, headers: dict[str, str]) -> str:
    proj = client.post("/api/v1/projects", headers=headers, json={"name": "Seg Proj"}).json()
    rows = ["spend,frequency,tier"]
    for i in range(24):
        if i < 8:
            rows.append(f"{10 + i},{1 + (i % 2)},bronze")
        elif i < 16:
            rows.append(f"{50 + i},{5 + (i % 2)},silver")
        else:
            rows.append(f"{120 + i},{12 + (i % 2)},gold")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    ds = client.post(
        f"/api/v1/projects/{proj['id']}/datasets",
        headers=headers,
        files={"file": ("segments.csv", csv_bytes, "text/csv")},
    ).json()
    return str(ds["id"])


def test_clustering_auth_isolation_validation_and_csv_export() -> None:
    """Verify 401/404/422 guards, fixed-k + auto-k JSON runs, and clustered CSV export."""
    client, headers_a, headers_b = _build_client()
    dataset_id = _upload_clustering_csv(client, headers_a)

    # 1. Unauthenticated -> 401
    assert client.post(f"/api/v1/datasets/{uuid4()}/clustering/run", json={}).status_code == 401
    assert (
        client.post(f"/api/v1/datasets/{uuid4()}/clustering/export-csv", json={}).status_code == 401
    )

    # 2. Cross-user isolation -> 404
    assert (
        client.post(
            f"/api/v1/datasets/{dataset_id}/clustering/run",
            headers=headers_b,
            json={"n_clusters": 3},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/datasets/{dataset_id}/clustering/export-csv",
            headers=headers_b,
            json={"n_clusters": 3},
        ).status_code
        == 404
    )

    # 3. Validation guards (invalid n_clusters, unknown selected_features) -> 422
    assert (
        client.post(
            f"/api/v1/datasets/{dataset_id}/clustering/run",
            headers=headers_a,
            json={"n_clusters": 1},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/v1/datasets/{dataset_id}/clustering/run",
            headers=headers_a,
            json={"n_clusters": 9},
        ).status_code
        == 422
    )
    bad_col = client.post(
        f"/api/v1/datasets/{dataset_id}/clustering/run",
        headers=headers_a,
        json={"n_clusters": 3, "selected_features": ["nonexistent_col"]},
    )
    assert bad_col.status_code == 422

    # 4. Fixed k=3 run
    run_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/clustering/run",
        headers=headers_a,
        json={"n_clusters": 3, "auto_k": False, "numeric_scaling": "standard", "random_seed": 42},
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["dataset_id"] == dataset_id
    assert body["n_clusters"] == 3
    assert body["auto_k_used"] is False
    assert body["row_count"] == 24
    assert sum(c["count"] for c in body["clusters"]) == 24
    assert len(body["points"]) == 24
    assert len(body["explained_variance_ratio"]) == 2
    assert body["silhouette_score"] is not None

    # 5. Auto-k scan
    auto_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/clustering/run",
        headers=headers_a,
        json={"auto_k": True, "numeric_scaling": "minmax", "random_seed": 42},
    )
    assert auto_resp.status_code == 200
    auto_body = auto_resp.json()
    assert auto_body["auto_k_used"] is True
    assert [item["k"] for item in auto_body["k_scan"]] == [2, 3, 4, 5, 6]

    # 6. Clustered CSV export
    csv_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/clustering/export-csv",
        headers=headers_a,
        json={"n_clusters": 3, "auto_k": False, "numeric_scaling": "standard", "random_seed": 42},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.headers["content-type"].startswith("text/csv")
    assert (
        csv_resp.headers["content-disposition"] == 'attachment; filename="segments_clustered.csv"'
    )
    exported_df = pd.read_csv(io.StringIO(csv_resp.text))
    assert len(exported_df) == 24
    assert list(exported_df.columns) == [
        "spend",
        "frequency",
        "tier",
        "cluster_id",
        "cluster_label",
    ]
    assert set(exported_df["cluster_label"].unique()) <= {"Cluster 1", "Cluster 2", "Cluster 3"}
