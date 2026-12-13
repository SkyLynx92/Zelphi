"""API tests for Milestone 2 dataset upload, validation, immutability, and access control."""

import json
import zipfile
from datetime import UTC, datetime
from io import BytesIO
from typing import Any
from uuid import UUID, uuid4

import httpx
import pandas as pd
from fastapi import HTTPException, status
from fastapi.testclient import TestClient

from services.api.app.auth import AuthenticatedUser
from services.api.app.config import Settings
from services.api.app.main import create_app
from services.api.app.repositories.datasets import SupabaseDatasetRepository
from services.api.app.schemas import (
    DatasetResponse,
    DatasetStatus,
    ProjectCreateRequest,
    ProjectResponse,
    ProjectUpdateRequest,
    SupportedFileType,
)
from services.api.app.storage import SupabaseDatasetObjectStorage

USER_A_ID = UUID("11111111-1111-1111-1111-111111111111")
USER_B_ID = UUID("22222222-2222-2222-2222-222222222222")


class StubTokenVerifier:
    """In-memory bearer token verifier for isolated dataset API tests."""

    def __init__(self) -> None:
        self._users: dict[str, AuthenticatedUser] = {
            "token-user-a": AuthenticatedUser(
                id=USER_A_ID,
                email="alice@example.com",
                display_name="Alice",
                access_token="token-user-a",
            ),
            "token-user-b": AuthenticatedUser(
                id=USER_B_ID,
                email="bob@example.com",
                display_name="Bob",
                access_token="token-user-b",
            ),
        }

    def verify_token(self, token: str) -> AuthenticatedUser:
        user = self._users.get(token)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return user


class InMemoryProjectRepository:
    """Owner-scoped in-memory project store."""

    def __init__(self) -> None:
        self._rows: dict[UUID, ProjectResponse] = {}

    def create(self, user: AuthenticatedUser, payload: ProjectCreateRequest) -> ProjectResponse:
        now = datetime.now(UTC)
        project = ProjectResponse(
            id=uuid4(),
            owner_id=user.id,
            name=payload.name,
            description=payload.description,
            created_at=now,
            updated_at=now,
            archived_at=None,
        )
        self._rows[project.id] = project
        return project

    def list_for_user(
        self,
        user: AuthenticatedUser,
        *,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ProjectResponse]:
        owned = [
            row
            for row in self._rows.values()
            if row.owner_id == user.id and (include_archived or row.archived_at is None)
        ]
        return owned[offset : offset + limit]

    def get_for_user(self, user: AuthenticatedUser, project_id: UUID) -> ProjectResponse | None:
        project = self._rows.get(project_id)
        if project is None or project.owner_id != user.id:
            return None
        return project

    def update_for_user(
        self,
        user: AuthenticatedUser,
        project_id: UUID,
        payload: ProjectUpdateRequest,
    ) -> ProjectResponse | None:
        return None

    def delete_for_user(self, user: AuthenticatedUser, project_id: UUID) -> bool:
        existing = self.get_for_user(user, project_id)
        if existing is None:
            return False
        del self._rows[project_id]
        return True


class InMemoryDatasetStorage:
    """Owner-folder-enforced in-memory object store enforcing immutability."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_bytes(
        self,
        user: AuthenticatedUser,
        storage_path: str,
        content: bytes,
        content_type: str,
    ) -> None:
        if not storage_path.startswith(f"{user.id}/"):
            raise HTTPException(status_code=403, detail="Forbidden storage path.")
        if storage_path in self.objects:
            raise HTTPException(status_code=409, detail="Immutable object already exists.")
        self.objects[storage_path] = content

    def download_bytes(self, user: AuthenticatedUser, storage_path: str) -> bytes:
        if not storage_path.startswith(f"{user.id}/"):
            raise HTTPException(status_code=403, detail="Forbidden storage path.")
        if storage_path not in self.objects:
            raise HTTPException(status_code=404, detail="Object not found.")
        return self.objects[storage_path]

    def delete_object(self, user: AuthenticatedUser, storage_path: str) -> None:
        if storage_path.startswith(f"{user.id}/"):
            self.objects.pop(storage_path, None)


class InMemoryDatasetRepository:
    """Owner-scoped in-memory dataset metadata store."""

    def __init__(self, *, fail_on_create: bool = False) -> None:
        self._rows: dict[UUID, DatasetResponse] = {}
        self.fail_on_create = fail_on_create

    def create(
        self,
        user: AuthenticatedUser,
        *,
        dataset_id: UUID,
        project_id: UUID,
        name: str,
        storage_path: str,
        file_type: SupportedFileType,
        file_size_bytes: int,
        row_count: int,
        column_count: int,
        schema_json: dict[str, Any],
        status_value: DatasetStatus = "ready",
    ) -> DatasetResponse:
        if self.fail_on_create:
            raise HTTPException(status_code=502, detail="Simulated DB write failure.")
        dataset = DatasetResponse.model_validate(
            {
                "id": dataset_id,
                "project_id": project_id,
                "owner_id": user.id,
                "name": name,
                "storage_path": storage_path,
                "file_type": file_type,
                "file_size_bytes": file_size_bytes,
                "row_count": row_count,
                "column_count": column_count,
                "schema_json": schema_json,
                "status": status_value,
                "created_at": datetime.now(UTC),
            }
        )
        self._rows[dataset.id] = dataset
        return dataset

    def list_for_user(
        self,
        user: AuthenticatedUser,
        *,
        project_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DatasetResponse]:
        items = [
            row
            for row in self._rows.values()
            if row.owner_id == user.id and (project_id is None or row.project_id == project_id)
        ]
        items.sort(key=lambda row: row.created_at, reverse=True)
        return items[offset : offset + limit]

    def get_for_user(self, user: AuthenticatedUser, dataset_id: UUID) -> DatasetResponse | None:
        row = self._rows.get(dataset_id)
        if row is None or row.owner_id != user.id:
            return None
        return row

    def update_schema_for_user(
        self,
        user: AuthenticatedUser,
        dataset_id: UUID,
        schema_json: dict[str, Any],
    ) -> DatasetResponse | None:
        existing = self.get_for_user(user, dataset_id)
        if existing is None:
            return None
        updated = DatasetResponse.model_validate(
            {
                **existing.model_dump(mode="python"),
                "schema_json": schema_json,
            }
        )
        self._rows[dataset_id] = updated
        return updated


def _make_client(
    *,
    max_upload_mb: int = 10,
    max_dataset_rows: int = 5_000,
    max_dataset_columns: int = 200,
    fail_on_create: bool = False,
) -> tuple[TestClient, InMemoryDatasetStorage]:
    settings = Settings(
        _env_file=None,
        app_env="test",
        max_upload_mb=max_upload_mb,
        max_dataset_rows=max_dataset_rows,
        max_dataset_columns=max_dataset_columns,
    )
    app = create_app(settings)
    storage = InMemoryDatasetStorage()
    app.state.token_verifier = StubTokenVerifier()
    app.state.project_repository = InMemoryProjectRepository()
    app.state.dataset_repository = InMemoryDatasetRepository(fail_on_create=fail_on_create)
    app.state.dataset_storage = storage
    return TestClient(app), storage


def _make_xlsx_bytes(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    return buf.getvalue()


def _make_csv_of_exact_size(target_bytes: int) -> bytes:
    header = b"id,payload\n"
    payload = "a" * 10_000
    parts = [header]
    total_len = len(header)
    row_idx = 0
    while True:
        row_bytes = f"{row_idx},{payload}\n".encode()
        if total_len + len(row_bytes) > target_bytes - 64:
            break
        parts.append(row_bytes)
        total_len += len(row_bytes)
        row_idx += 1

    remaining = target_bytes - total_len
    prefix = f"{row_idx},".encode()
    pad_len = remaining - len(prefix) - 1
    assert pad_len >= 1
    parts.append(prefix + (b"b" * pad_len) + b"\n")
    result = b"".join(parts)
    assert len(result) == target_bytes
    return result


def _make_xlsx_of_exact_size(target_bytes: int) -> bytes:
    base_bytes = _make_xlsx_bytes(pd.DataFrame({"id": [1, 2], "segment": ["A", "B"]}))

    def _build_with_pad(padding: bytes) -> bytes:
        out_buf = BytesIO()
        with (
            zipfile.ZipFile(BytesIO(base_bytes), "r") as src,
            zipfile.ZipFile(out_buf, "w") as dst,
        ):
            for info in src.infolist():
                dst.writestr(info, src.read(info.filename))
            dst.writestr("xl/media/pad.bin", padding, compress_type=zipfile.ZIP_STORED)
        return out_buf.getvalue()

    overhead = len(_build_with_pad(b""))
    pad_size = target_bytes - overhead
    assert pad_size >= 0
    result = _build_with_pad(b"0" * pad_size)
    assert len(result) == target_bytes
    return result


def test_csv_upload_preview_override_and_immutability() -> None:
    """User can upload CSV, preview rows with pagination, override schema, and preserve raw file."""
    client, storage = _make_client()
    headers = {"Authorization": "Bearer token-user-a"}
    project_id = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Retail Analytics"},
    ).json()["id"]

    raw_csv = (
        b"order_id,amount,region,active\n1,19.5,north,true\n2,25.0,south,false\n3,,east,true\n"
    )
    upload_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("orders.csv", raw_csv, "text/csv")},
    )
    assert upload_resp.status_code == 201
    dataset = upload_resp.json()
    dataset_id = dataset["id"]
    assert dataset["file_type"] == "csv"
    assert dataset["row_count"] == 3
    assert dataset["column_count"] == 4
    assert dataset["status"] == "ready"
    storage_path = dataset["storage_path"]
    assert storage.objects[storage_path] == raw_csv

    listed = client.get(f"/api/v1/projects/{project_id}/datasets", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["count"] == 1

    preview_page_1 = client.get(
        f"/api/v1/datasets/{dataset_id}/preview?limit=2&offset=0",
        headers=headers,
    )
    assert preview_page_1.status_code == 200
    assert len(preview_page_1.json()["rows"]) == 2
    assert preview_page_1.json()["rows"][0]["region"] == "north"

    preview_page_2 = client.get(
        f"/api/v1/datasets/{dataset_id}/preview?limit=2&offset=2",
        headers=headers,
    )
    assert preview_page_2.status_code == 200
    assert len(preview_page_2.json()["rows"]) == 1
    assert preview_page_2.json()["rows"][0]["amount"] is None

    override_resp = client.patch(
        f"/api/v1/datasets/{dataset_id}/schema",
        headers=headers,
        json={"overrides": {"order_id": "categorical"}},
    )
    assert override_resp.status_code == 200
    cols = {c["name"]: c for c in override_resp.json()["schema_json"]["columns"]}
    assert cols["order_id"]["inferred_type"] == "numeric"
    assert cols["order_id"]["override_type"] == "categorical"
    assert cols["order_id"]["effective_type"] == "categorical"

    # Original uploaded file bytes must remain unmodified after preview & schema override
    assert storage.objects[storage_path] == raw_csv


def test_xlsx_upload_and_preview() -> None:
    """Valid XLSX file uploads, infers schema, and previews rows cleanly."""
    client, _storage = _make_client()
    headers = {"Authorization": "Bearer token-user-a"}
    project_id = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Excel Project"},
    ).json()["id"]

    xlsx_bytes = _make_xlsx_bytes(pd.DataFrame({"score": [10, 20], "segment": ["A", "B"]}))
    upload_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={
            "file": (
                "metrics.xlsx",
                xlsx_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_resp.status_code == 201
    dataset_id = upload_resp.json()["id"]

    preview = client.get(f"/api/v1/datasets/{dataset_id}/preview", headers=headers)
    assert preview.status_code == 200
    assert preview.json()["rows"] == [
        {"score": 10, "segment": "A"},
        {"score": 20, "segment": "B"},
    ]


def test_upload_validation_rejects_empty_oversized_unsupported_and_malformed() -> None:
    """Invalid uploads fail cleanly with standard ErrorEnvelope and store nothing."""
    client, storage = _make_client(max_upload_mb=1)
    headers = {"Authorization": "Bearer token-user-a"}
    project_id = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Validation Suite"},
    ).json()["id"]

    empty_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_resp.status_code == 400

    unsupported_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("script.py", b"print('hi')", "text/plain")},
    )
    assert unsupported_resp.status_code == 415

    malformed_xlsx = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("corrupt.xlsx", b"not-zip-data", "application/octet-stream")},
    )
    assert malformed_xlsx.status_code == 422

    oversized_bytes = b"col\n" + (b"1\n" * 600_000)
    oversized_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("huge.csv", oversized_bytes, "text/csv")},
    )
    assert oversized_resp.status_code == 413
    assert "1 MB" in oversized_resp.json()["message"]
    assert len(storage.objects) == 0


def test_upload_enforces_default_10mb_boundary_for_csv_and_xlsx() -> None:
    """Default 10 MB limit allows <= 10 MB and rejects > 10 MB for both CSV and XLSX."""
    ten_mb = 10 * 1024 * 1024
    client, storage = _make_client()
    headers = {"Authorization": "Bearer token-user-a"}
    project_id = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "10MB Boundary Project"},
    ).json()["id"]

    # Below 10 MB CSV -> accepted
    below_csv = _make_csv_of_exact_size(ten_mb - 512)
    below_csv_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("below.csv", below_csv, "text/csv")},
    )
    assert below_csv_resp.status_code == 201
    assert below_csv_resp.json()["file_size_bytes"] == ten_mb - 512

    # Exactly 10 MB CSV -> accepted
    exact_csv = _make_csv_of_exact_size(ten_mb)
    exact_csv_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("exact.csv", exact_csv, "text/csv")},
    )
    assert exact_csv_resp.status_code == 201
    assert exact_csv_resp.json()["file_size_bytes"] == ten_mb

    # Below 10 MB XLSX -> accepted
    below_xlsx = _make_xlsx_of_exact_size(ten_mb - 512)
    below_xlsx_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={
            "file": (
                "below.xlsx",
                below_xlsx,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert below_xlsx_resp.status_code == 201
    assert below_xlsx_resp.json()["file_size_bytes"] == ten_mb - 512

    # Exactly 10 MB XLSX -> accepted
    exact_xlsx = _make_xlsx_of_exact_size(ten_mb)
    exact_xlsx_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={
            "file": (
                "exact.xlsx",
                exact_xlsx,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert exact_xlsx_resp.status_code == 201
    assert exact_xlsx_resp.json()["file_size_bytes"] == ten_mb

    stored_count_before_rejects = len(storage.objects)

    # Exceeding 10 MB CSV -> 413 rejected before storage write
    over_csv = _make_csv_of_exact_size(ten_mb + 1)
    over_csv_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("over.csv", over_csv, "text/csv")},
    )
    assert over_csv_resp.status_code == 413
    assert "10 MB" in over_csv_resp.json()["message"]

    # Exceeding 10 MB XLSX -> 413 rejected before storage write
    over_xlsx = _make_xlsx_of_exact_size(ten_mb + 1)
    over_xlsx_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={
            "file": (
                "over.xlsx",
                over_xlsx,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert over_xlsx_resp.status_code == 413
    assert "10 MB" in over_xlsx_resp.json()["message"]
    assert len(storage.objects) == stored_count_before_rejects


def test_upload_enforces_configurable_row_and_column_limits() -> None:
    """Backend rejects datasets exceeding configured row or column caps before storing."""
    client, storage = _make_client(max_dataset_rows=10, max_dataset_columns=4)
    headers = {"Authorization": "Bearer token-user-a"}
    project_id = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Dimension Limit Project"},
    ).json()["id"]

    too_many_rows_csv = ("a,b\n" + "".join(f"{i},{i * 2}\n" for i in range(11))).encode("utf-8")
    row_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("many_rows.csv", too_many_rows_csv, "text/csv")},
    )
    assert row_resp.status_code == 422
    assert "maximum limit of 10 rows" in row_resp.json()["message"]

    # Default client settings enforce unified 5,000-row upload cap
    default_client, _ = _make_client()
    default_proj = default_client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Default Row Cap Project"},
    ).json()["id"]
    over_5k_csv = b"a,b\n" + (b"1,2\n" * 5_001)
    default_row_resp = default_client.post(
        f"/api/v1/projects/{default_proj}/datasets",
        headers=headers,
        files={"file": ("over_5k.csv", over_5k_csv, "text/csv")},
    )
    assert default_row_resp.status_code == 422
    assert "5,000 rows" in default_row_resp.json()["message"]

    too_many_cols_csv = b"c1,c2,c3,c4,c5\n1,2,3,4,5\n6,7,8,9,10\n"
    col_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("wide.csv", too_many_cols_csv, "text/csv")},
    )
    assert col_resp.status_code == 422
    assert "10 rows x 4 columns" in col_resp.json()["message"]

    # Also verify XLSX dimension limits (e.g., > max_dataset_columns)
    wide_xlsx = _make_xlsx_bytes(pd.DataFrame({f"c{i}": [1, 2] for i in range(5)}))
    xlsx_resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={
            "file": (
                "wide.xlsx",
                wide_xlsx,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert xlsx_resp.status_code == 422
    assert "10 rows x 4 columns" in xlsx_resp.json()["message"]
    assert len(storage.objects) == 0


def test_upload_rolls_back_storage_if_metadata_insert_fails() -> None:
    """Uploaded object is cleaned up from storage when DB insert raises."""
    client, storage = _make_client(fail_on_create=True)
    headers = {"Authorization": "Bearer token-user-a"}
    project_id = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Rollback Test"},
    ).json()["id"]

    resp = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers,
        files={"file": ("valid.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert resp.status_code == 502
    assert storage.objects == {}


def test_dataset_access_control_and_unauthenticated_rejection() -> None:
    """Unauthenticated callers get 401 and User B cannot access or mutate User A's datasets."""
    client, _storage = _make_client()
    headers_a = {"Authorization": "Bearer token-user-a"}
    headers_b = {"Authorization": "Bearer token-user-b"}

    assert client.get("/api/v1/datasets").status_code == 401
    assert client.get(f"/api/v1/datasets/{uuid4()}").status_code == 401
    assert client.get(f"/api/v1/datasets/{uuid4()}/preview").status_code == 401
    assert (
        client.patch(
            f"/api/v1/datasets/{uuid4()}/schema",
            json={"overrides": {"a": "numeric"}},
        ).status_code
        == 401
    )

    project_id = client.post(
        "/api/v1/projects",
        headers=headers_a,
        json={"name": "Alice Private Project"},
    ).json()["id"]
    dataset_id = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        headers=headers_a,
        files={"file": ("private.csv", b"a,b\n1,x\n", "text/csv")},
    ).json()["id"]

    # User B cannot upload into User A's project or list User A's project datasets
    assert (
        client.post(
            f"/api/v1/projects/{project_id}/datasets",
            headers=headers_b,
            files={"file": ("intrude.csv", b"a\n1\n", "text/csv")},
        ).status_code
        == 404
    )
    assert (
        client.get(f"/api/v1/projects/{project_id}/datasets", headers=headers_b).status_code == 404
    )

    # User B cannot see, fetch, preview, or override User A's dataset
    assert client.get("/api/v1/datasets", headers=headers_b).json()["items"] == []
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=headers_b).status_code == 404
    assert (
        client.get(f"/api/v1/datasets/{dataset_id}/preview", headers=headers_b).status_code == 404
    )
    assert (
        client.patch(
            f"/api/v1/datasets/{dataset_id}/schema",
            headers=headers_b,
            json={"overrides": {"a": "text"}},
        ).status_code
        == 404
    )


def test_supabase_storage_and_dataset_repo_forward_user_jwt_only() -> None:
    """Storage and dataset adapters forward user JWT + anon key, never service-role key."""
    captured: list[httpx.Request] = []
    dataset_id = uuid4()
    project_id = uuid4()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path.startswith("/storage/v1/object/datasets/"):
            if request.method == "POST":
                assert request.headers["x-upsert"] == "false"
                return httpx.Response(200, json={"Key": "datasets/ok"})
            if request.method == "GET":
                return httpx.Response(200, content=b"a,b\n1,2\n")
        if request.url.path == "/rest/v1/datasets" and request.method == "POST":
            body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
            assert body["owner_id"] == str(USER_A_ID)
            return httpx.Response(
                201,
                json=[
                    {
                        **body,
                        "created_at": "2026-12-04T12:00:00Z",
                    }
                ],
            )
        return httpx.Response(404)

    settings = Settings(
        _env_file=None,
        app_env="test",
        supabase_url="https://example.supabase.co",
        supabase_anon_key="public-anon-key",
        supabase_service_role_key="top-secret-service-role-key",
        dataset_bucket="datasets",
    )
    user = AuthenticatedUser(id=USER_A_ID, email="alice@example.com", access_token="user-jwt")
    mock_client = httpx.Client(transport=httpx.MockTransport(handler))

    storage = SupabaseDatasetObjectStorage(settings=settings, client=mock_client)
    obj_path = f"{USER_A_ID}/{project_id}/{dataset_id}/original.csv"
    storage.upload_bytes(user, obj_path, b"a,b\n1,2\n", "text/csv")
    downloaded = storage.download_bytes(user, obj_path)
    assert downloaded == b"a,b\n1,2\n"

    repo = SupabaseDatasetRepository(settings=settings, client=mock_client)
    created = repo.create(
        user,
        dataset_id=dataset_id,
        project_id=project_id,
        name="sample.csv",
        storage_path=f"{USER_A_ID}/{project_id}/{dataset_id}/original.csv",
        file_type="csv",
        file_size_bytes=8,
        row_count=1,
        column_count=2,
        schema_json={"memory_estimate_bytes": 128, "columns": []},
    )
    assert created.id == dataset_id

    for req in captured:
        assert req.headers["apikey"] == "public-anon-key"
        assert req.headers["authorization"] == "Bearer user-jwt"
        assert "top-secret-service-role-key" not in str(req.headers)
