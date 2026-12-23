"""API tests for interactive inference schema extraction and single-row prediction."""

import io
from typing import cast
from uuid import UUID

import pandas as pd
from fastapi import FastAPI

from services.api.tests.test_experiments_api import _build_client, _upload_training_csv


def test_inference_schema_and_predict_classification_and_regression() -> None:
    """Verify inference schema, predictions, auth (401), isolation (404), and status guards."""
    client, headers_a, headers_b, _ = _build_client()
    _, dataset_id = _upload_training_csv(client, headers_a)

    # Train classification experiment
    cls_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Churn Classifier",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
        },
    )
    assert cls_resp.status_code == 202
    cls_id = cls_resp.json()["id"]

    # Train regression experiment
    reg_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Score Regressor",
            "task_type": "regression",
            "target_column": "score",
            "models": ["ridge_regression"],
        },
    )
    assert reg_resp.status_code == 202
    reg_id = reg_resp.json()["id"]

    # Train failed experiment to test non-succeeded guard
    fail_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Invalid Target Run",
            "task_type": "regression",
            "target_column": "churn",
            "models": ["ridge_regression"],
        },
    )
    assert fail_resp.status_code == 202
    fail_id = fail_resp.json()["id"]

    # Unauthenticated requests return 401
    assert client.get(f"/api/v1/experiments/{cls_id}/inference-schema").status_code == 401
    assert (
        client.post(f"/api/v1/experiments/{cls_id}/predict", json={"inputs": {}}).status_code == 401
    )

    # Cross-user isolation returns 404
    assert (
        client.get(f"/api/v1/experiments/{cls_id}/inference-schema", headers=headers_b).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/predict",
            headers=headers_b,
            json={"inputs": {}},
        ).status_code
        == 404
    )

    # Non-succeeded experiment returns 422
    assert (
        client.get(f"/api/v1/experiments/{fail_id}/inference-schema", headers=headers_a).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/v1/experiments/{fail_id}/predict",
            headers=headers_a,
            json={"inputs": {}},
        ).status_code
        == 422
    )

    # Classification inference schema
    schema_resp = client.get(f"/api/v1/experiments/{cls_id}/inference-schema", headers=headers_a)
    assert schema_resp.status_code == 200
    schema_body = schema_resp.json()
    assert schema_body["experiment_id"] == cls_id
    assert schema_body["task_type"] == "classification"
    assert schema_body["target_column"] == "churn"
    assert schema_body["classes"] == ["no", "yes"]
    assert schema_body["feature_importance_method"] == "coefficients"
    assert isinstance(schema_body["feature_importances"], list)
    assert len(schema_body["feature_importances"]) >= 1
    feature_map = {f["name"]: f for f in schema_body["features"]}
    assert set(feature_map) == {"age", "salary", "city", "score"}
    assert feature_map["city"]["kind"] == "categorical"
    assert set(feature_map["city"]["options"]) == {"LA", "NYC"}

    # Classification prediction
    pred_resp = client.post(
        f"/api/v1/experiments/{cls_id}/predict",
        headers=headers_a,
        json={"inputs": {"age": 44, "salary": 95000, "city": "NYC", "score": 42.0}},
    )
    assert pred_resp.status_code == 200
    pred_body = pred_resp.json()
    assert pred_body["predicted_value"] in {"yes", "no"}
    assert isinstance(pred_body["probabilities"], list)
    assert abs(sum(p["probability"] for p in pred_body["probabilities"]) - 1.0) < 1e-4
    assert isinstance(pred_body["contributions"], list)
    assert len(pred_body["contributions"]) >= 1
    assert {"feature", "value", "baseline_value", "impact", "direction"} <= set(
        pred_body["contributions"][0]
    )

    # Invalid numeric value returns 422
    bad_input_resp = client.post(
        f"/api/v1/experiments/{cls_id}/predict",
        headers=headers_a,
        json={"inputs": {"age": "abc", "salary": 50000}},
    )
    assert bad_input_resp.status_code == 422

    # Regression inference schema + prediction
    reg_schema = client.get(f"/api/v1/experiments/{reg_id}/inference-schema", headers=headers_a)
    assert reg_schema.status_code == 200
    assert reg_schema.json()["classes"] is None
    assert reg_schema.json()["feature_importance_method"] == "coefficients"
    assert len(reg_schema.json()["feature_importances"]) >= 1

    reg_pred = client.post(
        f"/api/v1/experiments/{reg_id}/predict",
        headers=headers_a,
        json={"inputs": {"age": 30, "salary": 60000, "city": "LA", "churn": "no"}},
    )
    assert reg_pred.status_code == 200
    reg_body = reg_pred.json()
    assert isinstance(reg_body["predicted_value"], (int, float))
    assert reg_body["probabilities"] is None
    assert isinstance(reg_body["contributions"], list)

    # SGDClassifier inference schema + calibrated probabilities + local drivers
    sgd_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "SGD Classifier",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["sgd_classifier"],
        },
    )
    assert sgd_resp.status_code == 202
    sgd_id = sgd_resp.json()["id"]

    sgd_schema = client.get(f"/api/v1/experiments/{sgd_id}/inference-schema", headers=headers_a)
    assert sgd_schema.status_code == 200
    assert sgd_schema.json()["feature_importance_method"] == "coefficients"
    assert len(sgd_schema.json()["feature_importances"]) >= 1

    sgd_pred = client.post(
        f"/api/v1/experiments/{sgd_id}/predict",
        headers=headers_a,
        json={"inputs": {"age": 48, "salary": 98000, "city": "NYC", "score": 45.0}},
    )
    assert sgd_pred.status_code == 200
    sgd_body = sgd_pred.json()
    assert isinstance(sgd_body["probabilities"], list)
    assert abs(sum(p["probability"] for p in sgd_body["probabilities"]) - 1.0) < 1e-4
    assert isinstance(sgd_body["contributions"], list)


def test_batch_csv_prediction_streaming_and_security() -> None:
    """Verify /predict-batch enforces auth, ownership, size/type limits, and streams CSV."""
    client, headers_a, headers_b, _ = _build_client()
    _, dataset_id = _upload_training_csv(client, headers_a)

    cls_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Batch Churn Classifier",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
        },
    )
    assert cls_resp.status_code == 202
    cls_id = cls_resp.json()["id"]

    reg_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Batch Score Regressor",
            "task_type": "regression",
            "target_column": "score",
            "models": ["ridge_regression"],
        },
    )
    assert reg_resp.status_code == 202
    reg_id = reg_resp.json()["id"]

    sample_csv = b"customer_id,age,salary,city,score\n1,42,88000,NYC,40\n2,29,51000,LA,22\n"

    # Unauthenticated -> 401
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/predict-batch",
            files={"file": ("batch.csv", sample_csv, "text/csv")},
        ).status_code
        == 401
    )

    # Cross-user -> 404
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/predict-batch",
            headers=headers_b,
            files={"file": ("batch.csv", sample_csv, "text/csv")},
        ).status_code
        == 404
    )

    # Non-CSV -> 415
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/predict-batch",
            headers=headers_a,
            files={"file": ("batch.txt", sample_csv, "text/plain")},
        ).status_code
        == 415
    )

    # Oversized (> 5 MB) -> 413
    oversized = b"age,salary\n" + (b"30,60000\n" * 600_000)
    assert len(oversized) > 5 * 1024 * 1024
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/predict-batch",
            headers=headers_a,
            files={"file": ("too_big.csv", oversized, "text/csv")},
        ).status_code
        == 413
    )

    # Missing all expected features -> 422
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/predict-batch",
            headers=headers_a,
            files={"file": ("bad_cols.csv", b"foo,bar\n1,2\n3,4\n", "text/csv")},
        ).status_code
        == 422
    )

    # Exceeding 5,000 rows (while remaining under 5 MB) -> 422
    too_many_rows = b"age,salary\n" + (b"30,60000\n" * 5_001)
    assert len(too_many_rows) < 5 * 1024 * 1024
    too_many_resp = client.post(
        f"/api/v1/experiments/{cls_id}/predict-batch",
        headers=headers_a,
        files={"file": ("too_many_rows.csv", too_many_rows, "text/csv")},
    )
    assert too_many_resp.status_code == 422
    assert "5,000" in too_many_resp.json()["message"]

    # Valid classification batch CSV
    cls_batch = client.post(
        f"/api/v1/experiments/{cls_id}/predict-batch",
        headers=headers_a,
        files={"file": ("batch.csv", sample_csv, "text/csv")},
    )
    assert cls_batch.status_code == 200
    assert cls_batch.headers["content-type"].startswith("text/csv")
    assert (
        cls_batch.headers["content-disposition"] == 'attachment; filename="churn_predictions.csv"'
    )
    cls_df = pd.read_csv(io.StringIO(cls_batch.text))
    assert list(cls_df.columns) == [
        "customer_id",
        "age",
        "salary",
        "city",
        "score",
        "predicted_churn",
        "prediction_confidence",
    ]
    assert len(cls_df) == 2

    # Valid regression batch CSV
    reg_csv = b"age,salary,city,churn\n30,60000,LA,no\n45,95000,NYC,yes\n"
    reg_batch = client.post(
        f"/api/v1/experiments/{reg_id}/predict-batch",
        headers=headers_a,
        files={"file": ("reg_batch.csv", reg_csv, "text/csv")},
    )
    assert reg_batch.status_code == 200
    assert (
        reg_batch.headers["content-disposition"] == 'attachment; filename="score_predictions.csv"'
    )
    reg_df = pd.read_csv(io.StringIO(reg_batch.text))
    assert list(reg_df.columns) == ["age", "salary", "city", "churn", "predicted_score"]
    assert len(reg_df) == 2


def test_batch_drift_endpoint_validation_isolation_and_missing_dataset() -> None:
    """Verify /drift computes drift, enforces auth/RLS, and handles missing baselines."""
    client, headers_a, headers_b, _ = _build_client()
    _, dataset_id = _upload_training_csv(client, headers_a)

    cls_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Drift Churn Classifier",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
        },
    )
    assert cls_resp.status_code == 202
    cls_id = cls_resp.json()["id"]

    reg_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Drift Score Regressor",
            "task_type": "regression",
            "target_column": "score",
            "models": ["ridge_regression"],
        },
    )
    assert reg_resp.status_code == 202
    reg_id = reg_resp.json()["id"]

    shifted_cls_csv = (
        "age,salary,city,score\n"
        + "\n".join(f"{75 + i},{180000 + i * 1000},Tokyo,{95 + i}" for i in range(12))
        + "\n"
    ).encode("utf-8")

    # 401 unauthenticated
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/drift",
            files={"file": ("batch.csv", shifted_cls_csv, "text/csv")},
        ).status_code
        == 401
    )

    # 404 cross-user isolation
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/drift",
            headers=headers_b,
            files={"file": ("batch.csv", shifted_cls_csv, "text/csv")},
        ).status_code
        == 404
    )

    # 415 non-CSV upload
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/drift",
            headers=headers_a,
            files={"file": ("batch.txt", shifted_cls_csv, "text/plain")},
        ).status_code
        == 415
    )

    # 422 missing all model features
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/drift",
            headers=headers_a,
            files={"file": ("bad.csv", b"foo,bar\n1,2\n", "text/csv")},
        ).status_code
        == 422
    )

    # 422 exceeding 5,000 rows
    too_many_rows = b"age,salary\n" + (b"30,60000\n" * 5_001)
    assert (
        client.post(
            f"/api/v1/experiments/{cls_id}/drift",
            headers=headers_a,
            files={"file": ("too_many.csv", too_many_rows, "text/csv")},
        ).status_code
        == 422
    )

    # Valid classification drift response
    cls_drift = client.post(
        f"/api/v1/experiments/{cls_id}/drift",
        headers=headers_a,
        files={"file": ("shifted.csv", shifted_cls_csv, "text/csv")},
    )
    assert cls_drift.status_code == 200
    cls_body = cls_drift.json()
    assert cls_body["experiment_id"] == cls_id
    assert cls_body["dataset_id"] == dataset_id
    assert cls_body["task_type"] == "classification"
    assert cls_body["target_column"] == "churn"
    assert cls_body["overall_status"] == "significant"
    assert cls_body["batch_row_count"] == 12
    assert cls_body["features_evaluated"] == 4
    assert cls_body["unseen_category_features_count"] == 1
    assert cls_body["prediction_drift"]["task_type"] == "classification"
    by_feature = {f["feature"]: f for f in cls_body["features"]}
    assert "Tokyo" in by_feature["city"]["unseen_values"]
    assert by_feature["age"]["psi"] is not None

    # Valid regression drift response
    reg_csv = (
        "age,salary,city,churn\n"
        + "\n".join(f"{30 + i},{60000 + i * 500},LA,no" for i in range(12))
        + "\n"
    ).encode("utf-8")
    reg_drift = client.post(
        f"/api/v1/experiments/{reg_id}/drift",
        headers=headers_a,
        files={"file": ("reg.csv", reg_csv, "text/csv")},
    )
    assert reg_drift.status_code == 200
    reg_body = reg_drift.json()
    assert reg_body["task_type"] == "regression"
    assert reg_body["prediction_drift"]["task_type"] == "regression"
    assert reg_body["prediction_drift"]["baseline_mean"] is not None
    assert reg_body["prediction_drift"]["batch_mean"] is not None

    # Missing/deleted source dataset returns clean 404 without breaking /predict-batch
    app = cast(FastAPI, client.app)
    app.state.dataset_repository._rows.pop(UUID(dataset_id))
    missing_base = client.post(
        f"/api/v1/experiments/{cls_id}/drift",
        headers=headers_a,
        files={"file": ("shifted.csv", shifted_cls_csv, "text/csv")},
    )
    assert missing_base.status_code == 404
    assert "no longer available" in missing_base.json()["message"].lower()

    still_ok_batch = client.post(
        f"/api/v1/experiments/{cls_id}/predict-batch",
        headers=headers_a,
        files={"file": ("shifted.csv", shifted_cls_csv, "text/csv")},
    )
    assert still_ok_batch.status_code == 200


def test_chronological_forecast_inference_batch_and_drift_compatibility() -> None:
    """Verify /inference-schema next_step_defaults, /predict, /predict-batch, and /drift."""
    from datetime import UTC, datetime, timedelta

    client, headers_a, _, _ = _build_client()
    proj_resp = client.post("/api/v1/projects", headers=headers_a, json={"name": "TS Infer Proj"})
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["id"]

    rows = ["order_date,sales"]
    for i in range(45):
        day = (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=i)).strftime("%Y-%m-%d")
        rows.append(f"{day},{round(50.0 + i * 2.0, 2)}")
    ts_csv = ("\n".join(rows) + "\n").encode("utf-8")

    ds_resp = client.post(
        f"/api/v1/projects/{proj_id}/datasets",
        headers=headers_a,
        files={"file": ("univariate_ts.csv", ts_csv, "text/csv")},
    )
    assert ds_resp.status_code == 201
    dataset_id = ds_resp.json()["id"]

    exp_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "Univariate Sales Forecast",
            "task_type": "regression",
            "target_column": "sales",
            "models": ["ridge_regression"],
            "split_strategy": "chronological",
            "time_column": "order_date",
            "forecast_horizon": 5,
            "enable_lag_features": True,
        },
    )
    assert exp_resp.status_code == 202
    exp_body = exp_resp.json()
    exp_id = exp_body["id"]

    fetched = client.get(f"/api/v1/experiments/{exp_id}", headers=headers_a)
    assert fetched.status_code == 200
    expected_next_lag1 = fetched.json()["metrics_json"]["forecast"]["next_step_defaults"][
        "ts_lag_1"
    ]

    schema_resp = client.get(f"/api/v1/experiments/{exp_id}/inference-schema", headers=headers_a)
    assert schema_resp.status_code == 200
    schema_feats = {item["name"]: item for item in schema_resp.json()["features"]}
    assert "ts_lag_1" in schema_feats
    assert schema_feats["ts_lag_1"]["default_value"] == expected_next_lag1

    single_inputs = {name: item["default_value"] for name, item in schema_feats.items()}
    pred_resp = client.post(
        f"/api/v1/experiments/{exp_id}/predict",
        headers=headers_a,
        json={"inputs": single_inputs},
    )
    assert pred_resp.status_code == 200
    assert isinstance(pred_resp.json()["predicted_value"], (int, float))

    # Upload raw CSV with ONLY order_date (zero synthesized ts_* columns): both /predict-batch and
    # /drift must augment calendar features seamlessly and return 200 OK.
    future_csv = b"order_date\n2026-02-15\n2026-02-16\n2026-02-17\n2026-02-18\n2026-02-19\n"
    batch_resp = client.post(
        f"/api/v1/experiments/{exp_id}/predict-batch",
        headers=headers_a,
        files={"file": ("future_dates.csv", future_csv, "text/csv")},
    )
    assert batch_resp.status_code == 200
    assert "predicted_sales" in batch_resp.text.splitlines()[0]
    assert len(batch_resp.text.strip().splitlines()) == 6

    drift_resp = client.post(
        f"/api/v1/experiments/{exp_id}/drift",
        headers=headers_a,
        files={"file": ("future_dates.csv", future_csv, "text/csv")},
    )
    assert drift_resp.status_code == 200
    drift_body = drift_resp.json()
    assert drift_body["batch_row_count"] == 5
    assert drift_body["features_evaluated"] >= 5


def test_pii_actions_replayed_cleanly_in_single_and_batch_inference() -> None:
    """Verify models with mask/hash pii_actions replay guardrails in single and batch inference."""
    client, headers_a, _, _ = _build_client()
    proj_resp = client.post("/api/v1/projects", headers=headers_a, json={"name": "PII Infer Proj"})
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["id"]

    rows = ["email,phone,age,churn"]
    for i in range(30):
        label = "yes" if i % 2 else "no"
        rows.append(f"user{i % 3}@corp.io,+1-555-200-{1000 + (i % 3):04d},{22 + i},{label}")
    raw_csv = ("\n".join(rows) + "\n").encode("utf-8")

    ds_resp = client.post(
        f"/api/v1/projects/{proj_id}/datasets",
        headers=headers_a,
        files={"file": ("pii_churn.csv", raw_csv, "text/csv")},
    )
    assert ds_resp.status_code == 201
    dataset_id = ds_resp.json()["id"]

    exp_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/experiments",
        headers=headers_a,
        json={
            "name": "PII Guarded Classifier",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
            "preprocessing": {
                "pii_actions": {"email": "mask", "phone": "hash"},
            },
        },
    )
    assert exp_resp.status_code == 202
    exp_id = exp_resp.json()["id"]

    schema_resp = client.get(f"/api/v1/experiments/{exp_id}/inference-schema", headers=headers_a)
    assert schema_resp.status_code == 200
    feats = {f["name"]: f for f in schema_resp.json()["features"]}
    assert str(feats["email"]["default_value"]).startswith("u***@")
    assert str(feats["phone"]["default_value"]).startswith("pii_hash_")

    # Single-row prediction with RAW PII inputs vs ALREADY-TRANSFORMED defaults match cleanly.
    raw_pred = client.post(
        f"/api/v1/experiments/{exp_id}/predict",
        headers=headers_a,
        json={"inputs": {"email": "user0@corp.io", "phone": "+1-555-200-1000", "age": 30}},
    )
    assert raw_pred.status_code == 200

    default_pred = client.post(
        f"/api/v1/experiments/{exp_id}/predict",
        headers=headers_a,
        json={
            "inputs": {
                "email": "u***@corp.io",
                "phone": feats["phone"]["default_value"],
                "age": 30,
            }
        },
    )
    assert default_pred.status_code == 200
    assert raw_pred.json()["probabilities"] == default_pred.json()["probabilities"]

    # Batch CSV with RAW PII rows replays mask/hash cleanly
    batch_csv = (
        b"email,phone,age\nuser0@corp.io,+1-555-200-1000,30\nuser1@corp.io,+1-555-200-1001,35\n"
    )
    batch_resp = client.post(
        f"/api/v1/experiments/{exp_id}/predict-batch",
        headers=headers_a,
        files={"file": ("raw_pii_batch.csv", batch_csv, "text/csv")},
    )
    assert batch_resp.status_code == 200
    assert len(batch_resp.text.strip().splitlines()) == 3


def test_split_conformal_schema_single_predict_and_opt_in_batch() -> None:
    """Verify conformal schema metadata, 80/90/95 single-row bounds, gating, and opt-in CSV."""
    client, headers_a, _, _ = _build_client()
    proj_resp = client.post("/api/v1/projects", headers=headers_a, json={"name": "Conformal P"})
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["id"]

    # 100 rows with test_size=0.2 gives n=20 held-out rows -> all 80/90/95 levels available
    lines = ["age,salary,score,churn"]
    for i in range(100):
        age = 20 + (i % 40)
        salary = 35000 + i * 750
        score = round(10.0 + age * 0.8 + (i % 5) * 1.5, 2)
        churn = "yes" if (age > 42 or score > 45.0) else "no"
        lines.append(f"{age},{salary},{score},{churn}")
    csv_100 = ("\n".join(lines) + "\n").encode("utf-8")

    ds_resp = client.post(
        f"/api/v1/projects/{proj_id}/datasets",
        headers=headers_a,
        files={"file": ("conformal_100.csv", csv_100, "text/csv")},
    )
    assert ds_resp.status_code == 201
    ds_100_id = ds_resp.json()["id"]

    cls_exp = client.post(
        f"/api/v1/datasets/{ds_100_id}/experiments",
        headers=headers_a,
        json={
            "name": "Conformal Cls",
            "task_type": "classification",
            "target_column": "churn",
            "models": ["logistic_regression"],
            "test_size": 0.2,
        },
    ).json()
    cls_id = cls_exp["id"]

    reg_exp = client.post(
        f"/api/v1/datasets/{ds_100_id}/experiments",
        headers=headers_a,
        json={
            "name": "Conformal Reg",
            "task_type": "regression",
            "target_column": "score",
            "models": ["ridge_regression"],
            "test_size": 0.2,
        },
    ).json()
    reg_id = reg_exp["id"]

    # Schema exposes calibration metadata cleanly
    cls_schema = client.get(f"/api/v1/experiments/{cls_id}/inference-schema", headers=headers_a)
    assert cls_schema.status_code == 200
    conf_meta = cls_schema.json()["conformal"]
    assert conf_meta["available"] is True
    assert conf_meta["calibration_n"] == 20
    assert conf_meta["levels"]["0.95"]["available"] is True

    # Single-row regression intervals widen monotonically from 0.8 -> 0.9 -> 0.95
    widths: list[float] = []
    for lvl in (0.8, 0.9, 0.95):
        resp = client.post(
            f"/api/v1/experiments/{reg_id}/predict",
            headers=headers_a,
            json={
                "inputs": {"age": 35, "salary": 75000, "churn": "no"},
                "confidence_level": lvl,
            },
        )
        assert resp.status_code == 200
        c_out = resp.json()["conformal"]
        assert c_out["available"] is True
        assert c_out["lower"] < resp.json()["predicted_value"] < c_out["upper"]
        widths.append(float(c_out["half_width"]))
    assert widths[0] <= widths[1] <= widths[2]

    # Single-row classification prediction set
    cls_pred = client.post(
        f"/api/v1/experiments/{cls_id}/predict",
        headers=headers_a,
        json={"inputs": {"age": 50, "salary": 90000, "score": 52.0}, "confidence_level": 0.9},
    )
    assert cls_pred.status_code == 200
    cls_conf = cls_pred.json()["conformal"]
    assert cls_conf["available"] is True
    assert isinstance(cls_conf["prediction_set"], list)
    assert cls_conf["set_size"] == len(cls_conf["prediction_set"])
    assert cls_conf["needs_review"] is (cls_conf["set_size"] != 1)

    # Batch CSV opt-in appends conformal columns without breaking default behavior
    batch_csv = b"age,salary,score\n50,90000,52.0\n24,45000,25.0\n"
    default_batch = client.post(
        f"/api/v1/experiments/{cls_id}/predict-batch",
        headers=headers_a,
        files={"file": ("b.csv", batch_csv, "text/csv")},
    )
    assert default_batch.status_code == 200
    default_df = pd.read_csv(io.StringIO(default_batch.text))
    assert "conformal_set" not in default_df.columns

    optin_cls_batch = client.post(
        f"/api/v1/experiments/{cls_id}/predict-batch?include_conformal=true&confidence_level=0.8",
        headers=headers_a,
        files={"file": ("b.csv", batch_csv, "text/csv")},
    )
    assert optin_cls_batch.status_code == 200
    optin_cls_df = pd.read_csv(io.StringIO(optin_cls_batch.text), keep_default_na=False)
    assert {"conformal_set", "conformal_set_size", "needs_review"} <= set(optin_cls_df.columns)

    reg_batch_csv = b"age,salary,churn\n35,75000,no\n48,92000,yes\n"
    optin_reg_batch = client.post(
        f"/api/v1/experiments/{reg_id}/predict-batch?include_conformal=true&confidence_level=0.95",
        headers=headers_a,
        files={"file": ("rb.csv", reg_batch_csv, "text/csv")},
    )
    assert optin_reg_batch.status_code == 200
    optin_reg_df = pd.read_csv(io.StringIO(optin_reg_batch.text))
    assert {"conformal_lower", "conformal_upper"} <= set(optin_reg_df.columns)

    # Small held-out split (40 rows, test_size=0.2 -> n=8): 0.80 available, 0.95 unavailable
    _, ds_small_id = _upload_training_csv(client, headers_a)
    small_reg = client.post(
        f"/api/v1/datasets/{ds_small_id}/experiments",
        headers=headers_a,
        json={
            "name": "Small Split Reg",
            "task_type": "regression",
            "target_column": "score",
            "models": ["ridge_regression"],
            "test_size": 0.2,
        },
    ).json()
    small_pred_95 = client.post(
        f"/api/v1/experiments/{small_reg['id']}/predict",
        headers=headers_a,
        json={"inputs": {"age": 30, "salary": 60000, "churn": "no"}, "confidence_level": 0.95},
    )
    assert small_pred_95.status_code == 200
    assert small_pred_95.json()["conformal"]["available"] is False
    assert "Requires at least 19" in small_pred_95.json()["conformal"]["warning"]

    small_batch_95 = client.post(
        f"/api/v1/experiments/{small_reg['id']}/predict-batch?include_conformal=true&confidence_level=0.95",
        headers=headers_a,
        files={"file": ("rb.csv", reg_batch_csv, "text/csv")},
    )
    assert small_batch_95.status_code == 422


def test_derived_features_replay_in_schema_single_batch_drift_and_fairness() -> None:
    """Verify derived_features replay cleanly across schema, single, batch, drift, and fairness."""
    client, headers_a, _, _ = _build_client()
    proj_resp = client.post("/api/v1/projects", headers=headers_a, json={"name": "Derived E2E"})
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["id"]

    rows = ["region,order_date,price,qty,bought"]
    for i in range(40):
        region = "north" if i % 2 == 0 else "south"
        month = (i % 12) + 1
        qty = (i % 4) + 1
        price = 20.0 + (i * 4.0)
        unit = price / qty
        bought = "yes" if (unit > 30.0 or month >= 7) else "no"
        rows.append(f"{region},2026-{month:02d}-15,{price:.1f},{qty},{bought}")
    raw_csv = ("\n".join(rows) + "\n").encode("utf-8")

    ds_resp = client.post(
        f"/api/v1/projects/{proj_id}/datasets",
        headers=headers_a,
        files={"file": ("derived_orders.csv", raw_csv, "text/csv")},
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    exp_resp = client.post(
        f"/api/v1/datasets/{ds_id}/experiments",
        headers=headers_a,
        json={
            "name": "Derived Classifier",
            "task_type": "classification",
            "target_column": "bought",
            "models": ["logistic_regression"],
            "preprocessing": {
                "derived_features": [
                    {
                        "name": "price_over_qty",
                        "op": "ratio",
                        "source_col": "price",
                        "secondary_col": "qty",
                    },
                    {
                        "name": "order_month",
                        "op": "date_month",
                        "source_col": "order_date",
                    },
                ]
            },
        },
    )
    assert exp_resp.status_code == 202
    exp_id = exp_resp.json()["id"]
    fetched_exp = client.get(f"/api/v1/experiments/{exp_id}", headers=headers_a)
    assert fetched_exp.status_code == 200
    assert fetched_exp.json()["metrics_json"]["permutation_importance"] is not None

    # /inference-schema hides derived cols from form inputs and exposes raw order_date + metadata
    schema_resp = client.get(f"/api/v1/experiments/{exp_id}/inference-schema", headers=headers_a)
    assert schema_resp.status_code == 200
    schema_body = schema_resp.json()
    field_names = [item["name"] for item in schema_body["features"]]
    assert "price_over_qty" not in field_names
    assert "order_month" not in field_names
    assert {"region", "price", "qty", "order_date"} <= set(field_names)
    assert [d["name"] for d in schema_body["derived_features"]] == [
        "price_over_qty",
        "order_month",
    ]

    # /predict computes derived cols from raw inputs without unknown-field warnings
    pred_resp = client.post(
        f"/api/v1/experiments/{exp_id}/predict",
        headers=headers_a,
        json={
            "inputs": {
                "region": "north",
                "order_date": "2026-10-12",
                "price": 140.0,
                "qty": 2.0,
            }
        },
    )
    assert pred_resp.status_code == 200
    pred_body = pred_resp.json()
    assert pred_body["warnings"] == []
    contrib_feats = {c["feature"] for c in pred_body["contributions"]}
    assert "price_over_qty" not in contrib_feats
    assert "order_month" not in contrib_feats

    # /predict-batch accepts raw CSV and streams original columns + predictions only
    batch_csv = b"region,order_date,price,qty\nnorth,2026-10-12,140.0,2\nsouth,2026-02-05,24.0,3\n"
    batch_resp = client.post(
        f"/api/v1/experiments/{exp_id}/predict-batch",
        headers=headers_a,
        files={"file": ("raw_orders.csv", batch_csv, "text/csv")},
    )
    assert batch_resp.status_code == 200
    batch_df = pd.read_csv(io.StringIO(batch_resp.text))
    assert list(batch_df.columns) == [
        "region",
        "order_date",
        "price",
        "qty",
        "predicted_bought",
        "prediction_confidence",
    ]

    # /drift projects raw source columns from baseline dataset and evaluates derived features
    drift_resp = client.post(
        f"/api/v1/experiments/{exp_id}/drift",
        headers=headers_a,
        files={"file": ("raw_orders.csv", batch_csv, "text/csv")},
    )
    assert drift_resp.status_code == 200
    drift_features = {f["feature"] for f in drift_resp.json()["features"]}
    assert {"price_over_qty", "order_month"} <= drift_features

    # /fairness-audit projects raw source columns cleanly
    fair_resp = client.post(
        f"/api/v1/experiments/{exp_id}/fairness-audit",
        headers=headers_a,
        json={"slice_column": "region", "evaluation_scope": "auto"},
    )
    assert fair_resp.status_code == 200
    assert len(fair_resp.json()["subgroups"]) == 2
