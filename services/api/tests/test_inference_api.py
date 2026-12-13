"""API tests for interactive inference schema extraction and single-row prediction."""

import io

import pandas as pd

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

    # Exceeding 10,000 rows (while remaining under 5 MB) -> 422
    too_many_rows = b"age,salary\n" + (b"30,60000\n" * 10_001)
    assert len(too_many_rows) < 5 * 1024 * 1024
    too_many_resp = client.post(
        f"/api/v1/experiments/{cls_id}/predict-batch",
        headers=headers_a,
        files={"file": ("too_many_rows.csv", too_many_rows, "text/csv")},
    )
    assert too_many_resp.status_code == 422
    assert "10,000" in too_many_resp.json()["message"]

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
