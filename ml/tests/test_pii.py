"""Unit tests for pure-Python PII scanning, deterministic masking/hashing, and summary redaction."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd

from ml.preprocessing.config import PreprocessingConfig
from ml.preprocessing.pipeline import (
    build_cleaned_dataframe,
    preview_preprocessing_pipeline,
    resolve_feature_groups,
)
from ml.privacy import (
    PII_HASH_PREFIX,
    REDACTED_PII_TOKEN,
    apply_pii_actions,
    apply_pii_actions_to_mapping,
    hash_pii_value,
    mask_pii_value,
    redact_pii_from_grounded_summary,
    scan_dataframe_pii,
)
from ml.profiling.profiler import compute_dataset_profile
from ml.reporting.builder import (
    build_deterministic_report_payload,
    build_grounded_summary,
    export_analysis_to_csv,
)
from ml.training import TrainingConfig, train_and_evaluate
from services.api.app.ai_explanations import _sanitize_grounded_summary_for_llm


def _valid_luhn_digits(prefix: str) -> str:
    """Append valid Luhn check digit to a 15-digit card prefix."""
    total = 0
    for idx, ch in enumerate(reversed(prefix + "0")):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    check = (10 - (total % 10)) % 10
    return f"{prefix}{check}"


def test_pii_scanner_detection_accuracy_and_false_positive_suppression() -> None:
    c1 = _valid_luhn_digits("411111111111111")
    c2 = _valid_luhn_digits("550000000000004")
    rows = []
    for idx in range(15):
        card = c1 if idx % 2 == 0 else c2
        rows.append(
            {
                "order_id": 1000000000000 + idx,  # 13-digit numeric ID (not Luhn-valid + *_id hint)
                "product_name": f"Widget-{idx}",  # non-person name allowlisted
                "amount": 1234567890.5 + idx,  # float with decimals -> not phone/card
                "app_version": f"1.2.3.{400 + idx}",  # octet > 255 -> not IPv4
                "email": f"user{idx}@example.com",
                "phone": f"+1 (415) 555-{1000 + idx:04d}",
                "client_ip": f"192.168.1.{10 + idx}" if idx % 2 == 0 else "2001:db8::1",
                "payment_card": f"{card[:4]}-{card[4:8]}-{card[8:12]}-{card[12:]}",
                "ssn": f"{123 + idx:03d}-45-{6789 + idx:04d}" if idx < 12 else "000-12-3456",
                "customer_name": f"Alice Example {idx}",
            }
        )
    df = pd.DataFrame(rows)
    findings = scan_dataframe_pii(df)
    by_col = {f["column"]: f for f in findings}

    assert "order_id" not in by_col
    assert "product_name" not in by_col
    assert "amount" not in by_col
    assert "app_version" not in by_col

    assert by_col["email"]["pii_type"] == "email"
    assert by_col["email"]["confidence"] == "high"
    assert by_col["email"]["recommended_action"] == "mask"

    assert by_col["phone"]["pii_type"] == "phone"
    assert by_col["phone"]["confidence"] == "high"

    assert by_col["client_ip"]["pii_type"] == "ip_address"
    assert by_col["client_ip"]["confidence"] == "high"

    assert by_col["payment_card"]["pii_type"] == "credit_card_like"
    assert by_col["payment_card"]["recommended_action"] == "drop"

    assert by_col["ssn"]["pii_type"] == "ssn_or_gov_id_like"
    assert by_col["ssn"]["recommended_action"] == "drop"

    assert by_col["customer_name"]["pii_type"] == "name_hint"
    assert by_col["customer_name"]["confidence"] == "low"
    assert by_col["customer_name"]["match_ratio"] == 0.0
    assert by_col["customer_name"]["recommended_action"] == "drop"

    # Invalid SSN area codes alone must not trigger SSN detection.
    invalid_ssn_df = pd.DataFrame(
        {"notes": ["000-12-3456", "666-12-3456", "910-12-3456", "123-00-4567"] * 4}
    )
    assert scan_dataframe_pii(invalid_ssn_df) == []


def test_pii_scanner_redos_safety_on_long_adversarial_strings() -> None:
    adversarial = [
        ("a" * 19_990) + "!" + ("1234567890" * 2),
        ("1.2.3." * 3_000) + "@@@@",
        "+1 (" + ("9" * 15_000) + "x",
    ] * 70
    df = pd.DataFrame({"free_text": adversarial})
    started = time.perf_counter()
    findings = scan_dataframe_pii(df)
    elapsed = time.perf_counter() - started
    assert findings == []
    assert elapsed < 0.25


def test_pii_mask_hash_idempotency_and_numeric_to_categorical_override() -> None:
    assert mask_pii_value("alice@example.com", "email") == "a***@example.com"
    assert mask_pii_value("a***@example.com", "email") == "a***@example.com"
    assert mask_pii_value("10.0.0.42", "ip_address") == "***.***.***.***"
    assert mask_pii_value("+1-555-234-5678", "phone") == "***-***-5678"
    assert pd.isna(mask_pii_value(None, "email"))

    h1 = hash_pii_value("phone", "555-123-4567")
    assert isinstance(h1, str) and h1.startswith(PII_HASH_PREFIX)
    assert len(h1) == len(PII_HASH_PREFIX) + 12
    assert hash_pii_value("phone", h1) == h1  # idempotent on hashed token

    mapped = apply_pii_actions_to_mapping(
        {"email": "alice@example.com", "phone": h1},
        {"email": "mask", "phone": "hash"},
    )
    assert mapped["email"] == "a***@example.com"
    assert mapped["phone"] == h1

    # Numeric-inferred PII column overridden to categorical after mask/hash without NaN coercion.
    rows = [
        {
            "phone_digits": 4155550100 + (i % 4),
            "email": f"u{i % 3}@example.com",
            "ssn": f"123-45-{6780 + (i % 5):04d}",
            "age": 20 + i,
            "target": i % 2,
        }
        for i in range(24)
    ]
    df = pd.DataFrame(rows)
    schema_cols = [
        {"name": "phone_digits", "effective_type": "numeric"},
        {"name": "email", "effective_type": "categorical"},
        {"name": "ssn", "effective_type": "categorical"},
        {"name": "age", "effective_type": "numeric"},
        {"name": "target", "effective_type": "numeric"},
    ]
    cfg = PreprocessingConfig(
        target_column="target",
        selected_features=["phone_digits", "email", "ssn", "age"],
        pii_actions={"phone_digits": "mask", "email": "hash", "ssn": "drop"},
    )

    num_feats, cat_feats, _ = resolve_feature_groups(df, cfg, schema_columns=schema_cols)
    assert "phone_digits" in cat_feats and "phone_digits" not in num_feats
    assert "email" in cat_feats
    assert "ssn" not in num_feats and "ssn" not in cat_feats

    cleaned_df = build_cleaned_dataframe(df, cfg, schema_columns=schema_cols)
    assert "ssn" not in cleaned_df.columns
    assert cleaned_df["phone_digits"].notna().all()
    assert str(cleaned_df["phone_digits"].iloc[0]).startswith("***-***-")
    assert str(cleaned_df["email"].iloc[0]).startswith(PII_HASH_PREFIX)

    preview = preview_preprocessing_pipeline(df, cfg, schema_columns=schema_cols)
    assert "phone_digits" in preview["summary"]["categorical_features"]
    assert any("PII guardrails" in step for step in preview["pipeline_steps"])

    train_cfg = TrainingConfig(
        task_type="classification",
        target_column="target",
        models=["logistic_regression"],
        preprocessing=cfg,
    )
    metrics_payload, _ = train_and_evaluate(df, train_cfg, schema_columns=schema_cols)
    assert metrics_payload["best_model_name"] in ("dummy_classifier", "logistic_regression")

    # Apply idempotency on already transformed DataFrame
    reapplied = apply_pii_actions(cleaned_df, {"phone_digits": "mask", "email": "hash"})
    assert reapplied["phone_digits"].tolist() == cleaned_df["phone_digits"].tolist()
    assert reapplied["email"].tolist() == cleaned_df["email"].tolist()


def test_profiler_and_summary_redaction_leak_zero_raw_pii() -> None:
    secret_email = "secret.person@privatecorp.com"
    secret_ssn = "123-45-6789"
    df = pd.DataFrame(
        {
            "email": [secret_email, "other.user@privatecorp.com"] * 10,
            "ssn": [secret_ssn, "234-56-7890"] * 10,
            "city": ["Austin", "Boston"] * 10,
            "amount": list(range(20)),
        }
    )

    profile = compute_dataset_profile(df)
    serialized_profile = str(profile)
    assert secret_email not in serialized_profile
    assert secret_ssn not in serialized_profile
    assert len(profile["summary"]["pii_findings"]) == 2
    email_col = next(c for c in profile["columns"] if c["name"] == "email")
    assert email_col["pii_finding"]["pii_type"] == "email"
    assert email_col["categorical_stats"]["top_values"][0]["value"].startswith(("s***@", "o***@"))

    eda_payload: dict[str, Any] = {
        "total_row_count": 20,
        "analyzed_row_count": 20,
        "sampled": False,
        "categorical_bars": [
            {
                "column": "email",
                "unique_count": 2,
                "bars": [{"category": secret_email, "count": 10, "pct": 50.0}],
            }
        ],
    }

    grounded = build_grounded_summary(
        dataset={"id": "ds-1", "name": "customers.csv", "file_type": "csv", "row_count": 20},
        scope="dataset_overview",
        profile=profile,
        eda=eda_payload,
    )
    assert secret_email not in str(grounded)
    assert secret_ssn not in str(grounded)
    assert REDACTED_PII_TOKEN in str(grounded)

    report_payload = build_deterministic_report_payload(
        report_id="rep-1",
        title="PII Audit Report",
        report_type="profile_eda",
        project={"id": "proj-1", "name": "Demo"},
        dataset={"id": "ds-1", "name": "customers.csv", "file_type": "csv", "row_count": 20},
        profile=profile,
        eda=eda_payload,
    )
    assert secret_email not in str(report_payload)
    assert secret_ssn not in str(report_payload)

    csv_text = export_analysis_to_csv(
        dataset_name="customers.csv",
        profile=profile,
        eda=eda_payload,
    )
    assert secret_email not in csv_text
    assert secret_ssn not in csv_text
    assert REDACTED_PII_TOKEN in csv_text

    # Direct LLM sanitizer catches raw summary dicts too while preserving IDs and timestamps.
    unredacted = {
        "dataset": {"id": "11111111-1111-1111-1111-111111111111", "name": "demo.csv"},
        "generated_at": "2026-12-21T08:00:00+00:00",
        "profile": {
            "pii_findings": [{"column": "email", "pii_type": "email"}],
            "columns": [
                {"name": "email", "top_values": [{"value": secret_email, "count": 5, "pct": 50.0}]}
            ],
        },
        "note": f"Contact {secret_email} or IP 10.20.30.40, ver 1.2.0",
    }
    sanitized = _sanitize_grounded_summary_for_llm(unredacted)
    sanitized_str = str(sanitized)
    assert secret_email not in sanitized_str
    assert "10.20.30.40" not in sanitized_str
    assert "11111111-1111-1111-1111-111111111111" in sanitized_str
    assert "1.2.0" in sanitized_str
    _ = redact_pii_from_grounded_summary(unredacted)
