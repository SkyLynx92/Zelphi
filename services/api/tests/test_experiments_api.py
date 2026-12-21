"""API tests for Milestone 5 ML training, evaluation, comparison, and isolation."""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ml.training.config import TaskType, TrainingConfig
from services.api.app.auth import AuthenticatedUser
from services.api.app.config import Settings
from services.api.app.main import create_app
from services.api.app.schemas import ExperimentResponse, JobStatus
from services.api.tests.test_analysis_api import InMemoryAnalysisJobRepository
from services.api.tests.test_datasets_api import (
    InMemoryDatasetRepository,
    InMemoryDatasetStorage,
    InMemoryProjectRepository,
    StubTokenVerifier,
)
from services.api.tests.test_preprocessing_api import InMemoryPreprocessingConfigRepository
from services.worker.jobs import InlineJobRunner


class InMemoryExperimentRepository:
    """Owner-scoped in-memory experiment store mirroring PostgreSQL RLS."""

    def __init__(self) -> None:
        self._rows: dict[UUID, ExperimentResponse] = {}

    def create_experiment(
        self,
        user: AuthenticatedUser,
        *,
        experiment_id: UUID,
        project_id: UUID,
        dataset_id: UUID,
        preprocessing_config_id: UUID | None,
        job_id: UUID | None,
        name: str,
        config: TrainingConfig,
    ) -> ExperimentResponse:
        exp = ExperimentResponse(
            id=experiment_id,
            project_id=project_id,
            dataset_id=dataset_id,
            preprocessing_config_id=preprocessing_config_id,
            job_id=job_id,
            owner_id=user.id,
            name=name,
            task_type=config.task_type,
            target_column=config.target_column,
            status="queued",
            config_json=config,
            created_at=datetime.now(UTC),
        )
        self._rows[exp.id] = exp
        return exp

    def get_for_user(
        self, user: AuthenticatedUser, experiment_id: UUID
    ) -> ExperimentResponse | None:
        exp = self._rows.get(experiment_id)
        if exp is None or exp.owner_id != user.id:
            return None
        return exp

    def list_for_user(
        self,
        user: AuthenticatedUser,
        *,
        project_id: UUID | None = None,
        dataset_id: UUID | None = None,
        task_type: TaskType | None = None,
        status_filter: JobStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ExperimentResponse]:
        items = [e for e in self._rows.values() if e.owner_id == user.id]
        if project_id is not None:
            items = [e for e in items if e.project_id == project_id]
        if dataset_id is not None:
            items = [e for e in items if e.dataset_id == dataset_id]
        if task_type is not None:
            items = [e for e in items if e.task_type == task_type]
        if status_filter is not None:
            items = [e for e in items if e.status == status_filter]
        items.sort(key=lambda e: e.created_at, reverse=True)
        return items[offset : offset + limit]

    def list_for_dataset(
        self,
        user: AuthenticatedUser,
        dataset_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ExperimentResponse]:
        items = [
            e for e in self._rows.values() if e.owner_id == user.id and e.dataset_id == dataset_id
        ]
        items.sort(key=lambda e: e.created_at, reverse=True)
        return items[offset : offset + limit]

    def list_for_project(
        self,
        user: AuthenticatedUser,
        project_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ExperimentResponse]:
        items = [
            e for e in self._rows.values() if e.owner_id == user.id and e.project_id == project_id
        ]
        items.sort(key=lambda e: e.created_at, reverse=True)
        return items[offset : offset + limit]

    def update_experiment(
        self,
        user: AuthenticatedUser,
        experiment_id: UUID,
        *,
        status_value: JobStatus | None = None,
        metrics_json: dict[str, Any] | None = None,
        best_model_name: str | None = None,
        artifact_path: str | None = None,
        error_code: str | None = None,
        error_message_safe: str | None = None,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
    ) -> ExperimentResponse | None:
        existing = self.get_for_user(user, experiment_id)
        if existing is None:
            return None
        updates: dict[str, Any] = {}
        if status_value is not None:
            updates["status"] = status_value
        if metrics_json is not None:
            updates["metrics_json"] = metrics_json
        if best_model_name is not None:
            updates["best_model_name"] = best_model_name
        if artifact_path is not None:
            updates["artifact_path"] = artifact_path
        if error_code is not None:
            updates["error_code"] = error_code
        if error_message_safe is not None:
            updates["error_message_safe"] = error_message_safe
        if started_at is not None:
            updates["started_at"] = started_at
        if finished_at is not None:
            updates["finished_at"] = finished_at
        updated = existing.model_copy(update=updates)
        self._rows[experiment_id] = updated
        return updated

    def delete(self, user: AuthenticatedUser, experiment_id: UUID) -> bool:
        if self.get_for_user(user, experiment_id) is None:
            return False
        del self._rows[experiment_id]
        return True


def _build_client() -> tuple[TestClient, dict[str, str], dict[str, str], InMemoryDatasetStorage]:
    app = create_app(
        Settings(
            _env_file=None, supabase_url="https://example.supabase.co", supabase_anon_key="anon"
        )
    )
    dataset_storage = InMemoryDatasetStorage()
    artifact_storage = InMemoryDatasetStorage()
    app.state.token_verifier = StubTokenVerifier()
    app.state.project_repository = InMemoryProjectRepository()
    app.state.dataset_repository = InMemoryDatasetRepository()
    app.state.dataset_storage = dataset_storage
    app.state.artifact_storage = artifact_storage
    app.state.preprocessing_config_repository = InMemoryPreprocessingConfigRepository()
    app.state.analysis_job_repository = InMemoryAnalysisJobRepository()
    app.state.experiment_repository = InMemoryExperimentRepository()
    app.state.job_runner = InlineJobRunner()
    return (
        TestClient(app),
        {"Authorization": "Bearer token-user-a"},
        {"Authorization": "Bearer token-user-b"},
        artifact_storage,
    )


def _upload_training_csv(client: TestClient, headers: dict[str, str]) -> tuple[str, str]:
    proj = client.post("/api/v1/projects", headers=headers, json={"name": "ML Proj"}).json()
    rows = ["age,salary,city,score,churn"]
    for i in range(24):
        city = "NYC" if i % 2 == 0 else "LA"
        age = 22 + i
        salary = 40000 + i * 2500
        score = round(10.0 + i * 1.5, 2)
        churn = "yes" if i >= 12 else "no"
        rows.append(f"{age},{salary},{city},{score},{churn}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    ds = client.post(
        f"/api/v1/projects/{proj['id']}/datasets",
        headers=headers,
        files={"file": ("train.csv", csv_bytes, "text/csv")},
    ).json()
    return str(proj["id"]), str(ds["id"])


def test_target_inspect_training_comparison_and_artifact_isolation() -> None:
    """Verify classification & regression flows, comparison endpoint, and cross-user isolation."""
    client, headers_a, headers_b, artifact_storage = _build_client()
    project_id, dataset_id = _upload_training_csv(client, headers_a)

    # Target inspection
    insp = client.post(
        f"/api/v1/datasets/{dataset_id}/target-inspect",
        headers=headers_a,
        json={"target_column": "churn"},
    )
    assert insp.status_code == 200
    assert insp.json()["suggested_task"] == "classification"

    # Saved preprocessing config from Milestone 4
    prep = client.post(
        f"/api/v1/datasets/{dataset_id}/preprocessing",
        headers=headers_a,
        json={
            "name": "Clean Scale OneHot",
            "config": {"target_column": "churn", "numeric_scaling": "standard"},
            "is_default": True,
        },
    )
    assert prep.status_code == 201
    prep_id = prep.json()["id"]

    # Classification experiment 1 using saved preprocessing config
    exp1_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Cls Run 1",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
            "preprocessing_config_id": prep_id,
        },
    )
    assert exp1_resp.status_code == 202
    exp1_id = exp1_resp.json()["id"]

    exp1 = client.get(f"/api/v1/experiments/{exp1_id}", headers=headers_a).json()
    assert exp1["status"] == "succeeded"
    assert exp1["preprocessing_config_id"] == prep_id
    assert exp1["artifact_path"] in artifact_storage.objects

    # Classification experiment 2 with Random Forest
    exp2_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Cls Run 2",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["random_forest_classifier"],
        },
    )
    assert exp2_resp.status_code == 202
    exp2_id = exp2_resp.json()["id"]

    # Compare two classification runs
    cmp_resp = client.post(
        "/api/v1/experiments/compare",
        headers=headers_a,
        json={"experiment_ids": [exp1_id, exp2_id]},
    )
    assert cmp_resp.status_code == 200
    cmp_json = cmp_resp.json()
    assert cmp_json["primary_metric"] == "f1_weighted"
    assert len(cmp_json["items"]) == 2
    for entry in cmp_json["items"]:
        assert "config_summary" in entry
        assert "numeric_scaling" in entry["config_summary"]
        assert "categorical_encoding" in entry["config_summary"]
        assert entry["config_summary"]["model_name"] in {
            "logistic_regression",
            "random_forest_classifier",
        }

    fetched_exp2 = client.get(f"/api/v1/experiments/{exp2_id}", headers=headers_a).json()
    assert fetched_exp2["metrics_json"]["threshold_curve"] is not None
    assert isinstance(fetched_exp2["metrics_json"]["top_errors"], list)
    assert "age" in fetched_exp2["metrics_json"]["feature_bounds"]

    # Regression experiment + mixed comparison rejection
    reg_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Reg Score",
            "task_type": "regression",
            "target_column": "score",
            "models": ["ridge_regression"],
        },
    )
    assert reg_resp.status_code == 202
    reg_id = reg_resp.json()["id"]
    reg_fetched = client.get(f"/api/v1/experiments/{reg_id}", headers=headers_a).json()
    assert reg_fetched["status"] == "succeeded"
    assert reg_fetched["metrics_json"]["primary_metric"] == "rmse"

    mixed_cmp = client.post(
        "/api/v1/experiments/compare",
        headers=headers_a,
        json={"experiment_ids": [exp1_id, reg_id]},
    )
    assert mixed_cmp.status_code == 422

    # Project & dataset experiment history listing
    assert (
        client.get(f"/api/v1/datasets/{dataset_id}/experiments", headers=headers_a).json()["count"]
        == 3
    )
    assert (
        client.get(f"/api/v1/projects/{project_id}/experiments", headers=headers_a).json()["count"]
        == 3
    )

    # Cross-user isolation
    assert client.get(f"/api/v1/experiments/{exp1_id}", headers=headers_b).status_code == 404
    assert (
        client.get(f"/api/v1/datasets/{dataset_id}/experiments", headers=headers_b).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/experiments/compare",
            headers=headers_b,
            json={"experiment_ids": [exp1_id, exp2_id]},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/experiments/{exp1_id}", headers=headers_b).status_code == 404

    # Owner delete removes experiment and private artifact
    assert client.delete(f"/api/v1/experiments/{exp1_id}", headers=headers_a).status_code == 204
    assert client.get(f"/api/v1/experiments/{exp1_id}", headers=headers_a).status_code == 404
    assert exp1["artifact_path"] not in artifact_storage.objects


def test_training_failure_on_invalid_target_sets_safe_error() -> None:
    """Invalid task/target combination transitions experiment to failed with safe message."""
    client, headers_a, _, _ = _build_client()
    _, dataset_id = _upload_training_csv(client, headers_a)

    # Request regression on non-numeric string target 'churn'
    resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Bad Target",
            "task_type": "regression",
            "target_column": "churn",
            "models": ["ridge_regression"],
        },
    )
    assert resp.status_code == 202
    exp_id = resp.json()["id"]
    fetched = client.get(f"/api/v1/experiments/{exp_id}", headers=headers_a).json()
    assert fetched["status"] == "failed"
    assert fetched["error_code"] == "INVALID_TARGET"
    assert "non-numeric" in fetched["error_message_safe"].lower()


def test_list_experiments_across_projects_filters_pagination_and_isolation() -> None:
    """GET /api/v1/experiments returns owner-scoped experiments with filters and pagination."""
    client, headers_a, headers_b, _ = _build_client()

    # Unauthenticated request rejected
    assert client.get("/api/v1/experiments").status_code == 401

    proj_a1_id, ds_a1_id = _upload_training_csv(client, headers_a)
    proj_a2_id, ds_a2_id = _upload_training_csv(client, headers_a)
    _proj_b_id, ds_b_id = _upload_training_csv(client, headers_b)

    # Create experiments for User A across two projects (classification, regression, failed)
    exp_cls_resp = client.post(
        f"/api/v1/datasets/{ds_a1_id}/experiments",
        headers=headers_a,
        json={
            "name": "A1 Churn Classification",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
        },
    )
    assert exp_cls_resp.status_code == 202
    exp_cls_id = exp_cls_resp.json()["id"]

    exp_reg_resp = client.post(
        f"/api/v1/datasets/{ds_a2_id}/experiments",
        headers=headers_a,
        json={
            "name": "A2 Score Regression",
            "task_type": "regression",
            "target_column": "score",
            "models": ["ridge_regression"],
        },
    )
    assert exp_reg_resp.status_code == 202
    exp_reg_id = exp_reg_resp.json()["id"]

    exp_fail_resp = client.post(
        f"/api/v1/datasets/{ds_a2_id}/experiments",
        headers=headers_a,
        json={
            "name": "A2 Failed Run",
            "task_type": "regression",
            "target_column": "churn",
            "models": ["ridge_regression"],
        },
    )
    assert exp_fail_resp.status_code == 202
    exp_fail_id = exp_fail_resp.json()["id"]

    # Create experiment for User B to confirm strict owner isolation
    exp_b_resp = client.post(
        f"/api/v1/datasets/{ds_b_id}/experiments",
        headers=headers_b,
        json={
            "name": "B1 Private Run",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
        },
    )
    assert exp_b_resp.status_code == 202
    exp_b_id = exp_b_resp.json()["id"]

    # Cross-project listing for User A returns only A's 3 experiments (newest first)
    all_a = client.get("/api/v1/experiments", headers=headers_a)
    assert all_a.status_code == 200
    all_a_body = all_a.json()
    assert all_a_body["count"] == 3
    assert {item["id"] for item in all_a_body["items"]} == {exp_cls_id, exp_reg_id, exp_fail_id}
    assert exp_b_id not in {item["id"] for item in all_a_body["items"]}

    # User B only sees User B's experiment
    all_b = client.get("/api/v1/experiments", headers=headers_b)
    assert all_b.status_code == 200
    assert [item["id"] for item in all_b.json()["items"]] == [exp_b_id]

    # Filter by project_id
    by_proj = client.get(f"/api/v1/experiments?project_id={proj_a1_id}", headers=headers_a)
    assert by_proj.status_code == 200
    assert [item["id"] for item in by_proj.json()["items"]] == [exp_cls_id]

    # Filter by dataset_id + status
    by_ds_status = client.get(
        f"/api/v1/experiments?dataset_id={ds_a2_id}&status=failed",
        headers=headers_a,
    )
    assert by_ds_status.status_code == 200
    assert [item["id"] for item in by_ds_status.json()["items"]] == [exp_fail_id]

    # Filter by task_type + status
    by_task_status = client.get(
        "/api/v1/experiments?task_type=regression&status=succeeded",
        headers=headers_a,
    )
    assert by_task_status.status_code == 200
    assert [item["id"] for item in by_task_status.json()["items"]] == [exp_reg_id]

    # Pagination limit/offset across User A's 3 experiments
    page_1 = client.get("/api/v1/experiments?limit=2&offset=0", headers=headers_a)
    page_2 = client.get("/api/v1/experiments?limit=2&offset=2", headers=headers_a)
    assert page_1.status_code == 200 and page_2.status_code == 200
    ids_1 = [item["id"] for item in page_1.json()["items"]]
    ids_2 = [item["id"] for item in page_2.json()["items"]]
    assert len(ids_1) == 2
    assert len(ids_2) == 1
    assert set(ids_1 + ids_2) == {exp_cls_id, exp_reg_id, exp_fail_id}


def test_stale_running_and_queued_experiments_auto_recover_to_failed() -> None:
    """Experiments stuck in queued/running beyond timeout auto-transition to failed on read."""
    from typing import cast

    from services.api.app.experiment_lifecycle import parse_utc_timestamp

    # Verify Supabase ISO string parsing ('Z', '+00:00' with microseconds, naive)
    parsed_z = parse_utc_timestamp("2026-12-11T06:19:00Z")
    parsed_offset = parse_utc_timestamp("2026-12-11T06:19:00.123456+00:00")
    parsed_naive = parse_utc_timestamp(datetime(2026, 12, 11, 6, 19, 0))
    assert parsed_z is not None and parsed_z.tzinfo == UTC
    assert (
        parsed_offset is not None
        and parsed_offset.tzinfo == UTC
        and parsed_offset.microsecond == 123456
    )
    assert parsed_naive is not None and parsed_naive.tzinfo == UTC

    client, headers_a, _headers_b, _ = _build_client()
    proj_id, ds_id = _upload_training_csv(client, headers_a)
    app = cast(FastAPI, client.app)
    exp_repo: InMemoryExperimentRepository = app.state.experiment_repository

    user_a = AuthenticatedUser(
        id=UUID("11111111-1111-1111-1111-111111111111"),
        email="alice@example.com",
        display_name="Alice",
        access_token="token-user-a",
    )
    cfg = TrainingConfig(
        task_type="classification",
        target_column="churn",
        models=["logistic_regression"],
    )

    stale_time = datetime.now(UTC) - timedelta(minutes=50)
    fresh_time = datetime.now(UTC) - timedelta(minutes=2)

    # 1. Stale RUNNING experiment recovered via dataset-scoped list (Model Lab load path)
    ds_stale_running_id = uuid4()
    ds_stale_running = exp_repo.create_experiment(
        user_a,
        experiment_id=ds_stale_running_id,
        project_id=UUID(proj_id),
        dataset_id=UUID(ds_id),
        preprocessing_config_id=None,
        job_id=None,
        name="Dataset Stuck Running 50m",
        config=cfg,
    )
    stale_iso_z = ExperimentResponse.model_validate(
        {
            **ds_stale_running.model_dump(mode="json"),
            "status": "running",
            "created_at": stale_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "started_at": stale_time.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00"),
        }
    )
    exp_repo._rows[ds_stale_running_id] = stale_iso_z

    # 2. Stale QUEUED experiment recovered via dataset-scoped list
    stale_queued_id = uuid4()
    stale_queued = exp_repo.create_experiment(
        user_a,
        experiment_id=stale_queued_id,
        project_id=UUID(proj_id),
        dataset_id=UUID(ds_id),
        preprocessing_config_id=None,
        job_id=None,
        name="Stuck Queued Job",
        config=cfg,
    )
    exp_repo._rows[stale_queued_id] = stale_queued.model_copy(
        update={"status": "queued", "created_at": stale_time, "started_at": None}
    )

    # 3. Fresh RUNNING experiment (2m old) stays running
    fresh_running_id = uuid4()
    fresh_running = exp_repo.create_experiment(
        user_a,
        experiment_id=fresh_running_id,
        project_id=UUID(proj_id),
        dataset_id=UUID(ds_id),
        preprocessing_config_id=None,
        job_id=None,
        name="Active Fresh Job",
        config=cfg,
    )
    exp_repo._rows[fresh_running_id] = fresh_running.model_copy(
        update={"status": "running", "created_at": fresh_time, "started_at": fresh_time}
    )

    listed = client.get(f"/api/v1/datasets/{ds_id}/experiments", headers=headers_a)
    assert listed.status_code == 200
    by_id = {item["id"]: item for item in listed.json()["items"]}
    assert by_id[str(ds_stale_running_id)]["status"] == "failed"
    assert by_id[str(ds_stale_running_id)]["error_code"] == "WORKER_INTERRUPTED"
    assert (
        "interrupted or timed out" in by_id[str(ds_stale_running_id)]["error_message_safe"].lower()
    )
    assert by_id[str(stale_queued_id)]["status"] == "failed"
    assert by_id[str(stale_queued_id)]["error_code"] == "WORKER_INTERRUPTED"
    assert by_id[str(fresh_running_id)]["status"] == "running"

    # Confirm persisted in repository even on subsequent single fetch
    persisted = exp_repo.get_for_user(user_a, ds_stale_running_id)
    assert persisted is not None and persisted.status == "failed"

    # 4. Stale RUNNING experiment recovered on direct GET /api/v1/experiments/{id}
    direct_stale_id = uuid4()
    direct_stale = exp_repo.create_experiment(
        user_a,
        experiment_id=direct_stale_id,
        project_id=UUID(proj_id),
        dataset_id=UUID(ds_id),
        preprocessing_config_id=None,
        job_id=None,
        name="Direct Fetch Stuck Run",
        config=cfg,
    )
    exp_repo._rows[direct_stale_id] = direct_stale.model_copy(
        update={"status": "running", "created_at": stale_time, "started_at": stale_time}
    )
    fetched = client.get(f"/api/v1/experiments/{direct_stale_id}", headers=headers_a)
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "failed"
    assert fetched.json()["error_code"] == "WORKER_INTERRUPTED"

    # 5. Stale RUNNING experiment recovered on global GET /api/v1/experiments
    global_stale_id = uuid4()
    global_stale = exp_repo.create_experiment(
        user_a,
        experiment_id=global_stale_id,
        project_id=UUID(proj_id),
        dataset_id=UUID(ds_id),
        preprocessing_config_id=None,
        job_id=None,
        name="Global List Stuck Run",
        config=cfg,
    )
    exp_repo._rows[global_stale_id] = global_stale.model_copy(
        update={"status": "running", "created_at": stale_time, "started_at": stale_time}
    )
    global_listed = client.get("/api/v1/experiments", headers=headers_a)
    assert global_listed.status_code == 200
    global_by_id = {item["id"]: item for item in global_listed.json()["items"]}
    assert global_by_id[str(global_stale_id)]["status"] == "failed"
    assert global_by_id[str(global_stale_id)]["error_code"] == "WORKER_INTERRUPTED"


def test_create_experiment_kfold_cv_persisted_and_invalid_rejected() -> None:
    """Verify optional cv_folds=3 persists in config/metrics and invalid folds return 422."""
    client, headers_a, _, _ = _build_client()
    _, dataset_id = _upload_training_csv(client, headers_a)

    invalid_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Invalid CV",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
            "cv_folds": 4,
        },
    )
    assert invalid_resp.status_code == 422

    cv_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "CV Cls Run",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
            "cv_folds": 3,
        },
    )
    assert cv_resp.status_code == 202
    exp_id = cv_resp.json()["id"]
    assert cv_resp.json()["config_json"]["cv_folds"] == 3

    fetched = client.get(f"/api/v1/experiments/{exp_id}", headers=headers_a)
    assert fetched.status_code == 200
    body = fetched.json()
    assert body["status"] == "succeeded"
    assert body["config_json"]["cv_folds"] == 3
    assert body["metrics_json"]["cv_folds"] == 3
    assert body["metrics_json"]["cv_metric"] == "f1_weighted"
    for model_row in body["metrics_json"]["models"]:
        assert isinstance(model_row["cv_mean"], float)
        assert isinstance(model_row["cv_std"], float)


def test_chronological_forecast_inspect_train_and_compare() -> None:
    """Verify /target-inspect time_candidates, chronological training, and /experiments/compare."""
    client, headers_a, _, _ = _build_client()
    proj_resp = client.post("/api/v1/projects", headers=headers_a, json={"name": "Forecast Proj"})
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["id"]

    rows = ["order_date,promo,sales"]
    for i in range(40):
        day = (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=i)).strftime("%Y-%m-%d")
        rows.append(f"{day},{i % 2},{round(100.0 + i * 2.5 + (i % 3) * 1.5, 2)}")
    ts_csv = ("\n".join(rows) + "\n").encode("utf-8")

    ds_resp = client.post(
        f"/api/v1/projects/{proj_id}/datasets",
        headers=headers_a,
        files={"file": ("ts_sales.csv", ts_csv, "text/csv")},
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    inspect_resp = client.post(
        f"/api/v1/datasets/{ds_id}/target-inspect",
        headers=headers_a,
        json={"target_column": "sales"},
    )
    assert inspect_resp.status_code == 200
    inspect_body = inspect_resp.json()
    assert inspect_body["recommended_time_column"] == "order_date"
    assert len(inspect_body["time_candidates"]) == 1
    assert inspect_body["time_candidates"][0]["inferred_frequency"] == "daily"

    # Reject chronological mode on classification task_type cleanly
    bad_task = client.post(
        f"/api/v1/datasets/{ds_id}/experiments",
        headers=headers_a,
        json={
            "task_type": "classification",
            "target_column": "promo",
            "models": ["logistic_regression"],
            "split_strategy": "chronological",
            "time_column": "order_date",
        },
    )
    assert bad_task.status_code == 422

    ts_exp_resp = client.post(
        f"/api/v1/datasets/{ds_id}/experiments",
        headers=headers_a,
        json={
            "name": "Daily Sales Forecast",
            "task_type": "regression",
            "target_column": "sales",
            "models": ["dummy_regressor", "ridge_regression"],
            "split_strategy": "chronological",
            "time_column": "order_date",
            "forecast_horizon": 7,
            "enable_lag_features": True,
            "cv_folds": 3,
        },
    )
    assert ts_exp_resp.status_code == 202
    ts_exp_id = ts_exp_resp.json()["id"]

    # Second chronological run (horizon=14, lag disabled) for compare config_summary verification
    ts_exp_2_resp = client.post(
        f"/api/v1/datasets/{ds_id}/experiments",
        headers=headers_a,
        json={
            "name": "Calendar Only Forecast",
            "task_type": "regression",
            "target_column": "sales",
            "models": ["ridge_regression"],
            "split_strategy": "chronological",
            "time_column": "order_date",
            "forecast_horizon": 14,
            "enable_lag_features": False,
        },
    )
    assert ts_exp_2_resp.status_code == 202
    ts_exp_2_id = ts_exp_2_resp.json()["id"]

    fetched = client.get(f"/api/v1/experiments/{ts_exp_id}", headers=headers_a)
    assert fetched.status_code == 200
    body = fetched.json()
    assert body["status"] == "succeeded"
    assert body["config_json"]["split_strategy"] == "chronological"
    assert body["config_json"]["stratify"] is False
    forecast_meta = body["metrics_json"]["forecast"]
    assert forecast_meta["time_column"] == "order_date"
    assert forecast_meta["inferred_frequency"] == "daily"
    assert len(forecast_meta["future"]) == 7
    assert "next_step_defaults" in forecast_meta

    cmp_resp = client.post(
        "/api/v1/experiments/compare",
        headers=headers_a,
        json={"experiment_ids": [ts_exp_id, ts_exp_2_id]},
    )
    assert cmp_resp.status_code == 200
    cmp_items = {item["experiment_id"]: item for item in cmp_resp.json()["items"]}
    assert cmp_items[ts_exp_id]["config_summary"]["split_strategy"] == "chronological"
    assert cmp_items[ts_exp_id]["config_summary"]["time_column"] == "order_date"
    assert cmp_items[ts_exp_id]["config_summary"]["forecast_horizon"] == 7
    assert cmp_items[ts_exp_2_id]["config_summary"]["forecast_horizon"] == 14


def test_fairness_audit_auth_isolation_dropped_sensitive_col_and_scopes() -> None:
    """Verify fairness audit auth, owner isolation, dropped PII column slicing, and scopes."""
    client, headers_a, headers_b, _ = _build_client()
    proj_resp = client.post("/api/v1/projects", headers=headers_a, json={"name": "Fairness Proj"})
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["id"]

    # 60-row classification dataset with protected 'gender' attribute dropped from training
    rows = ["income,credit_score,gender,approved"]
    for i in range(60):
        gender = "female" if i % 2 == 0 else "male"
        income = 80000 + (i % 5) * 5000 if gender == "male" else 35000 + (i % 5) * 3000
        score = 720 if i % 3 != 0 else 580
        approved = 1 if (income > 55000 and score > 620) else 0
        rows.append(f"{income},{score},{gender},{approved}")
    ds_csv = ("\n".join(rows) + "\n").encode("utf-8")

    ds_resp = client.post(
        f"/api/v1/projects/{proj_id}/datasets",
        headers=headers_a,
        files={"file": ("fairness.csv", ds_csv, "text/csv")},
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    exp_resp = client.post(
        f"/api/v1/datasets/{ds_id}/experiments",
        headers=headers_a,
        json={
            "name": "Credit Approval Fair Audit",
            "task_type": "classification",
            "target_column": "approved",
            "models": ["dummy_classifier", "logistic_regression"],
            "test_size": 0.35,
            "random_seed": 42,
            "preprocessing": {
                "target_column": "approved",
                "pii_actions": {"gender": "drop"},
            },
        },
    )
    assert exp_resp.status_code == 202
    exp_id = exp_resp.json()["id"]

    # Unauthenticated -> 401
    unauth = client.post(
        f"/api/v1/experiments/{exp_id}/fairness-audit",
        json={"slice_column": "gender"},
    )
    assert unauth.status_code == 401

    # Owner isolation (User B) -> 404
    other_user = client.post(
        f"/api/v1/experiments/{exp_id}/fairness-audit",
        headers=headers_b,
        json={"slice_column": "gender"},
    )
    assert other_user.status_code == 404

    # Invalid slice_column == target_column -> 422
    same_target = client.post(
        f"/api/v1/experiments/{exp_id}/fairness-audit",
        headers=headers_a,
        json={"slice_column": "approved"},
    )
    assert same_target.status_code == 422

    # Valid dropped-attribute audit on reconstructed held-out split
    held_out_resp = client.post(
        f"/api/v1/experiments/{exp_id}/fairness-audit",
        headers=headers_a,
        json={"slice_column": "gender", "evaluation_scope": "auto"},
    )
    assert held_out_resp.status_code == 200
    body = held_out_resp.json()
    assert body["slice_column"] == "gender"
    assert body["evaluated_on"] == "held_out"
    assert body["evaluated_rows"] == 21
    assert {sg["group"] for sg in body["subgroups"]} == {"male", "female"}
    assert "disparate_impact_ratio" in body["summary"]
    assert body["summary"]["passes_four_fifths_rule"] in (True, False, None)

    # Full-dataset scope evaluation + numeric quantile binning
    full_resp = client.post(
        f"/api/v1/experiments/{exp_id}/fairness-audit",
        headers=headers_a,
        json={"slice_column": "income", "num_bins": 3, "evaluation_scope": "full_dataset"},
    )
    assert full_resp.status_code == 200
    full_body = full_resp.json()
    assert full_body["evaluated_on"] == "full_dataset"
    assert full_body["evaluated_rows"] == 60
    assert full_body["slice_kind"] == "numeric_binned"
    assert len(full_body["subgroups"]) == 3
