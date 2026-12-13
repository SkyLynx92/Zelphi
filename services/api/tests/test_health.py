"""Tests for health probes, request-ID middleware, error envelopes, and settings."""

from datetime import datetime
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from services.api.app.config import Settings
from services.api.app.main import create_app


def _make_client() -> TestClient:
    settings = Settings(_env_file=None, app_env="test")
    return TestClient(create_app(settings))


def test_root_health_returns_ok() -> None:
    """GET /health returns a valid HealthResponse and X-Request-ID header."""
    client = _make_client()
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "Zelphi API"
    assert payload["version"] == "1.1.0"
    assert payload["environment"] == "test"
    datetime.fromisoformat(payload["timestamp"])
    assert response.headers.get("X-Request-ID")


def test_v1_health_returns_ok() -> None:
    """GET /api/v1/health matches GET /health payload contract."""
    client = _make_client()
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "Zelphi API"
    assert payload["version"] == "1.1.0"
    assert payload["environment"] == "test"


def test_request_id_propagation_and_sanitization() -> None:
    """Valid X-Request-ID headers are echoed; unsafe values are replaced with a UUID."""
    client = _make_client()

    valid_response = client.get("/health", headers={"X-Request-ID": "trace-123_abc.1"})
    assert valid_response.headers["X-Request-ID"] == "trace-123_abc.1"

    unsafe_response = client.get("/health", headers={"X-Request-ID": "bad header value!@#"})
    generated_id = unsafe_response.headers["X-Request-ID"]
    assert generated_id != "bad header value!@#"
    UUID(generated_id)


def test_not_found_uses_error_envelope() -> None:
    """Unknown routes return the standardized ErrorEnvelope JSON response."""
    client = _make_client()
    response = client.get("/api/v1/does-not-exist", headers={"X-Request-ID": "req-404"})

    assert response.status_code == 404
    payload = response.json()
    assert payload["code"] == "HTTP_404"
    assert payload["message"]
    assert payload["request_id"] == "req-404"
    assert response.headers["X-Request-ID"] == "req-404"


def test_settings_validation_rejects_invalid_limits() -> None:
    """Settings exposes Free-tier defaults and validates numeric bounds."""
    defaults = Settings(_env_file=None)
    assert defaults.max_upload_mb == 10
    assert defaults.max_dataset_rows == 5_000
    assert defaults.max_dataset_columns == 200
    assert defaults.max_rows_for_interactive_eda == 50_000
    assert defaults.max_training_rows == 50_000

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_upload_mb=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_dataset_columns=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_training_rows=5)


def test_secret_fields_redacted() -> None:
    """Secret credentials must not appear in Settings string representations."""
    settings = Settings(
        supabase_service_role_key="super-secret-service-key",
        groq_api_key="super-secret-groq-key",
    )
    rendered = repr(settings)
    assert "super-secret-service-key" not in rendered
    assert "super-secret-groq-key" not in rendered
