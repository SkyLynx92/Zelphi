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
