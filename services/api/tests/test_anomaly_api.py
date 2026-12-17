"""API tests for on-demand dataset anomaly detection and scored CSV streaming."""

import io
from uuid import uuid4

import numpy as np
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


def _upload_anomaly_csv(client: TestClient, headers: dict[str, str], *, rows: int = 30) -> str:
    proj = client.post("/api/v1/projects", headers=headers, json={"name": "Anomaly Proj"}).json()
    rng = np.random.default_rng(11)
    lines = ["spend,frequency,tier"]
    for i in range(rows):
        if i >= rows - 2:
            lines.append("495.0,62.0,enterprise")
        else:
            tier = ["bronze", "silver", "gold"][i % 3]
            lines.append(f"{50.0 + rng.normal(0, 2):.2f},{10.0 + rng.normal(0, 0.5):.2f},{tier}")
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    ds = client.post(
        f"/api/v1/projects/{proj['id']}/datasets",
        headers=headers,
        files={"file": ("transactions.csv", csv_bytes, "text/csv")},
    ).json()
    return str(ds["id"])


def test_anomaly_auth_isolation_validation_and_csv_export() -> None:
    """Verify 401/404/422 guards, auto + fixed contamination runs, and scored CSV export."""
    client, headers_a, headers_b = _build_client()
    dataset_id = _upload_anomaly_csv(client, headers_a, rows=30)

    # 1. Unauthenticated -> 401
    assert client.post(f"/api/v1/datasets/{uuid4()}/anomaly/run", json={}).status_code == 401
    assert client.post(f"/api/v1/datasets/{uuid4()}/anomaly/export-csv", json={}).status_code == 401

    # 2. Cross-user isolation -> 404
    assert (
        client.post(
            f"/api/v1/datasets/{dataset_id}/anomaly/run",
            headers=headers_b,
            json={"contamination": "auto"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/datasets/{dataset_id}/anomaly/export-csv",
            headers=headers_b,
            json={"contamination": "auto"},
        ).status_code
        == 404
    )

    # 3. Validation guards (invalid contamination values, unknown feature) -> 422
    for invalid_contamination in [0.0, 0.5, True, "invalid"]:
        assert (
            client.post(
                f"/api/v1/datasets/{dataset_id}/anomaly/run",
                headers=headers_a,
                json={"contamination": invalid_contamination},
            ).status_code
            == 422
        )

    bad_col = client.post(
        f"/api/v1/datasets/{dataset_id}/anomaly/run",
        headers=headers_a,
        json={"contamination": 0.1, "selected_features": ["nonexistent_col"]},
    )
    assert bad_col.status_code == 422

    # 4. Insufficient rows (<8) -> 422
    small_ds = _upload_anomaly_csv(client, headers_a, rows=6)
    assert (
        client.post(
            f"/api/v1/datasets/{small_ds}/anomaly/run",
            headers=headers_a,
            json={"contamination": "auto"},
        ).status_code
        == 422
    )

    # 5. Contamination='auto' run
    auto_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/anomaly/run",
        headers=headers_a,
        json={"contamination": "auto", "numeric_scaling": "robust", "random_seed": 42},
    )
    assert auto_resp.status_code == 200
    auto_body = auto_resp.json()
    assert auto_body["dataset_id"] == dataset_id
    assert auto_body["contamination"] == "auto"
    assert auto_body["row_count"] == 30
    assert auto_body["score_threshold"] == 0.0
    assert len(auto_body["explained_variance_ratio"]) == 2
    assert len(auto_body["points"]) == 30

    # 6. Fixed 0.10 contamination run + CSV streaming export
    fixed_payload = {
        "contamination": 0.1,
        "numeric_scaling": "robust",
        "random_seed": 42,
    }
    fixed_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/anomaly/run",
        headers=headers_a,
        json=fixed_payload,
    )
    assert fixed_resp.status_code == 200
    fixed_body = fixed_resp.json()
    assert fixed_body["contamination"] == 0.1
    assert fixed_body["anomaly_count"] == 3
    assert fixed_body["anomaly_rate_pct"] == 10.0
    assert len(fixed_body["top_anomalies"]) == 3
    assert {row["row_index"] for row in fixed_body["top_anomalies"]}.issuperset({28, 29})

    export_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/anomaly/export-csv",
        headers=headers_a,
        json=fixed_payload,
    )
    assert export_resp.status_code == 200
    assert "transactions_anomalies.csv" in export_resp.headers.get("content-disposition", "")
    exported = pd.read_csv(io.StringIO(export_resp.text))
    assert len(exported) == 30
    assert "is_anomaly" in exported.columns
    assert "anomaly_score" in exported.columns
    assert int(exported["is_anomaly"].sum()) == 3
