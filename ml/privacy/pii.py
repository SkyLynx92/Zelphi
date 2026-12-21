"""Pure-Python, ReDoS-safe PII detection, deterministic masking/hashing, and summary redaction."""

from __future__ import annotations

import copy
import hashlib
import ipaddress
import re
from collections.abc import Iterable
from typing import Any, Literal

import pandas as pd

PiiType = Literal[
    "email",
    "phone",
    "ip_address",
    "credit_card_like",
    "ssn_or_gov_id_like",
    "name_hint",
]
PiiConfidence = Literal["high", "medium", "low"]
PiiAction = Literal["drop", "mask", "hash"]

MAX_PII_SAMPLE_VALUES = 200
MAX_CELL_SCAN_CHARS = 128
PII_HASH_PREFIX = "pii_hash_"
REDACTED_PII_TOKEN = "[REDACTED_PII]"

_EMAIL_EXACT_RE = re.compile(r"^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,24}$")
_EMAIL_INLINE_RE = re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,24}\b")
_SSN_DASHED_EXACT_RE = re.compile(r"^\d{3}-\d{2}-\d{4}$")
_SSN_INLINE_RE = re.compile(r"(?<![A-Za-z0-9-])\d{3}-\d{2}-\d{4}(?![A-Za-z0-9-])")
_SSN_9_EXACT_RE = re.compile(r"^\d{9}$")
_GOV_ALNUM_EXACT_RE = re.compile(r"^[A-Za-z0-9\-]{6,18}$")
_CC_CANDIDATE_EXACT_RE = re.compile(r"^[0-9][0-9 \-]{11,22}[0-9]$")
_CC_INLINE_RE = re.compile(
    r"(?<![A-Za-z0-9.])\d{4}[ \-]\d{4}[ \-]\d{4}[ \-]\d{2,7}(?![A-Za-z0-9.])"
)
_PHONE_EXACT_RE = re.compile(r"^\+?[0-9][0-9().\-\s]{7,22}[0-9]$")
_ISO_DATE_PREFIX_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}")
_IPV4_INLINE_RE = re.compile(r"(?<![A-Za-z0-9.])(\d{1,3}(?:\.\d{1,3}){3})(?![A-Za-z0-9.])")
_HEX_12_RE = re.compile(r"^[0-9a-f]{12}$")

_NAME_ALLOWLIST: frozenset[str] = frozenset(
    {
        "product_name",
        "company_name",
        "org_name",
        "organization_name",
        "file_name",
        "filename",
        "dataset_name",
        "model_name",
        "project_name",
        "store_name",
        "city_name",
        "country_name",
        "state_name",
        "category_name",
        "brand_name",
        "plan_name",
        "item_name",
    }
)
_PERSON_NAME_EXACT: frozenset[str] = frozenset(
    {
        "full_name",
        "first_name",
        "last_name",
        "fname",
        "lname",
        "customer_name",
        "patient_name",
        "employee_name",
        "person_name",
        "client_name",
        "contact_name",
        "applicant_name",
    }
)
_PERSON_NAME_SUFFIXES: tuple[str, ...] = (
    "_first_name",
    "_last_name",
    "_full_name",
    "_person_name",
)

_SAFE_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "project_id",
        "dataset_id",
        "experiment_id",
        "report_id",
        "job_id",
        "owner_id",
        "created_at",
        "updated_at",
        "started_at",
        "finished_at",
        "generated_at",
        "storage_path",
        "artifact_path",
        "python",
        "zelphi",
        "pandas",
        "numpy",
        "scikit-learn",
        "fastapi",
        "version",
        "prompt_version",
        "min_timestamp",
        "max_timestamp",
        "split_timestamp",
        "forecast_start_timestamp",
        "timestamp",
        "min_date",
        "max_date",
        "column",
        "name",
        "target_column",
        "time_column",
    }
)


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _col_tokens(name: str) -> set[str]:
    norm = _norm_col(name)
    return {tok for tok in norm.split("_") if tok}


def _passes_luhn(digits: str) -> bool:
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _is_valid_us_ssn_digits(digits: str) -> bool:
    if len(digits) != 9 or not digits.isdigit():
        return False
    area = int(digits[:3])
    group = int(digits[3:5])
    serial = int(digits[5:9])
    if area in (0, 666) or area >= 900:
        return False
    return group != 0 and serial != 0


def _is_email(text: str) -> bool:
    s = text.strip()[:MAX_CELL_SCAN_CHARS]
    return bool(s and _EMAIL_EXACT_RE.fullmatch(s))


def _is_ip_address(text: str) -> bool:
    s = text.strip()[:MAX_CELL_SCAN_CHARS]
    if not s or len(s) > 45 or ("." not in s and ":" not in s):
        return False
    try:
        ipaddress.ip_address(s)
        return True
    except ValueError:
        return False


def _is_credit_card_like(
    text: str,
    *,
    is_float_col: bool,
    has_card_hint: bool,
    is_id_like_col: bool,
) -> bool:
    s = text.strip()[:MAX_CELL_SCAN_CHARS]
    if not s or is_float_col or "." in s or "e" in s.lower():
        return False
    if not _CC_CANDIDATE_EXACT_RE.fullmatch(s):
        return False
    if "--" in s or "  " in s:
        return False
    has_sep = ("-" in s) or (" " in s)
    if is_id_like_col and not has_sep and not has_card_hint:
        return False
    digits = "".join(ch for ch in s if ch.isdigit())
    if not (13 <= len(digits) <= 19) or len(set(digits)) <= 1:
        return False
    return _passes_luhn(digits)


def _is_ssn_or_gov_id_like(text: str, *, is_float_col: bool, has_gov_hint: bool) -> bool:
    s = text.strip()[:MAX_CELL_SCAN_CHARS]
    if not s or is_float_col or "." in s:
        return False
    if _SSN_DASHED_EXACT_RE.fullmatch(s):
        return _is_valid_us_ssn_digits(s.replace("-", ""))
    if has_gov_hint:
        if _SSN_9_EXACT_RE.fullmatch(s) and _is_valid_us_ssn_digits(s):
            return True
        if _GOV_ALNUM_EXACT_RE.fullmatch(s):
            digit_cnt = sum(1 for ch in s if ch.isdigit())
            return digit_cnt >= 4
    return False


def _is_phone(text: str, *, is_float_col: bool, has_phone_hint: bool) -> bool:
    s = text.strip()[:MAX_CELL_SCAN_CHARS]
    if not s or is_float_col or "." in s or _ISO_DATE_PREFIX_RE.match(s):
        return False
    if not _PHONE_EXACT_RE.fullmatch(s):
        return False
    digits = "".join(ch for ch in s if ch.isdigit())
    if not (10 <= len(digits) <= 15) or len(set(digits)) <= 1:
        return False
    has_punct = any(ch in "+-() " for ch in s)
    return has_punct or has_phone_hint


def _is_name_hint_column(
    col_name: str,
    *,
    effective_type: str | None,
    is_numeric_or_bool: bool,
) -> bool:
    if is_numeric_or_bool or effective_type in ("numeric", "boolean", "datetime"):
        return False
    norm = _norm_col(col_name)
    if not norm or norm in _NAME_ALLOWLIST:
        return False
    if norm in _PERSON_NAME_EXACT:
        return True
    return norm.endswith(_PERSON_NAME_SUFFIXES)


def _column_hints(col_name: str) -> dict[str, bool]:
    norm = _norm_col(col_name)
    tokens = _col_tokens(col_name)
    is_id_like = (
        norm == "id"
        or norm.endswith("_id")
        or bool(tokens & {"id", "uuid", "guid", "sku", "zip", "zipcode", "timestamp", "code"})
    )
    return {
        "email": bool(tokens & {"email", "mail"}),
        "phone": bool(
            tokens & {"phone", "mobile", "tel", "telephone", "cell", "contact", "whatsapp", "fax"}
        ),
        "ip_address": norm in {"ip", "ip_address", "ip_addr", "client_ip", "remote_ip"}
        or "ip_address" in norm,
        "credit_card_like": bool(tokens & {"card", "cc", "pan", "visa", "mastercard", "amex"})
        or "credit_card" in norm
        or "payment_card" in norm,
        "ssn_or_gov_id_like": bool(tokens & {"ssn", "tin", "passport", "ssn_last4"})
        or "social_security" in norm
        or "tax_id" in norm
        or "national_id" in norm
        or "gov_id" in norm,
        "id_like": is_id_like,
    }


def _schema_type_map(
    schema_info: list[dict[str, Any]] | dict[str, Any] | None,
) -> dict[str, str]:
    type_map: dict[str, str] = {}
    items: list[Any] = []
    if isinstance(schema_info, dict) and isinstance(schema_info.get("columns"), list):
        items = schema_info["columns"]
    elif isinstance(schema_info, list):
        items = schema_info
    for item in items:
        if isinstance(item, dict) and "name" in item and "effective_type" in item:
            type_map[str(item["name"])] = str(item["effective_type"])
    return type_map


def scan_dataframe_pii(
    df: pd.DataFrame,
    schema_info: list[dict[str, Any]] | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Scan bounded column samples and metadata hints for PII without returning raw values."""
    if df.empty and df.shape[1] == 0:
        return []

    type_map = _schema_type_map(schema_info)
    findings: list[dict[str, Any]] = []
    priority_order: tuple[PiiType, ...] = (
        "email",
        "ssn_or_gov_id_like",
        "credit_card_like",
        "ip_address",
        "phone",
    )

    for idx in range(df.shape[1]):
        col_name = str(df.columns[idx])
        series = df.iloc[:, idx]
        eff_type = type_map.get(col_name)
        if (
            pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_datetime64_any_dtype(series)
            or eff_type in ("boolean", "datetime")
        ):
            continue

        is_float_col = bool(pd.api.types.is_float_dtype(series))
        is_num_col = bool(pd.api.types.is_numeric_dtype(series))
        hints = _column_hints(col_name)

        non_null = series.dropna().iloc[:MAX_PII_SAMPLE_VALUES]
        samples = [
            str(val).strip()[:MAX_CELL_SCAN_CHARS] for val in non_null.tolist() if str(val).strip()
        ]
        sample_count = len(samples)

        matched_type: PiiType | None = None
        matched_ratio = 0.0
        matched_confidence: PiiConfidence = "medium"

        if sample_count > 0:
            counts: dict[PiiType, int] = {
                "email": 0,
                "ssn_or_gov_id_like": 0,
                "credit_card_like": 0,
                "ip_address": 0,
                "phone": 0,
            }
            for cell in samples:
                if _is_email(cell):
                    counts["email"] += 1
                elif _is_ssn_or_gov_id_like(
                    cell, is_float_col=is_float_col, has_gov_hint=hints["ssn_or_gov_id_like"]
                ):
                    counts["ssn_or_gov_id_like"] += 1
                elif _is_credit_card_like(
                    cell,
                    is_float_col=is_float_col,
                    has_card_hint=hints["credit_card_like"],
                    is_id_like_col=hints["id_like"] and is_num_col,
                ):
                    counts["credit_card_like"] += 1
                elif _is_ip_address(cell):
                    counts["ip_address"] += 1
                elif _is_phone(cell, is_float_col=is_float_col, has_phone_hint=hints["phone"]):
                    counts["phone"] += 1

            for candidate_type in priority_order:
                ratio = float(counts[candidate_type]) / float(sample_count)
                has_hint = hints.get(candidate_type, False)
                if ratio >= 0.50 or (ratio >= 0.25 and has_hint):
                    matched_type = candidate_type
                    matched_ratio = round(ratio, 4)
                    matched_confidence = "high"
                    break
                if ratio >= 0.15:
                    matched_type = candidate_type
                    matched_ratio = round(ratio, 4)
                    matched_confidence = "medium"
                    break

        if matched_type is not None:
            recommended: PiiAction = (
                "drop" if matched_type in ("ssn_or_gov_id_like", "credit_card_like") else "mask"
            )
            findings.append(
                {
                    "column": col_name,
                    "pii_type": matched_type,
                    "confidence": matched_confidence,
                    "match_ratio": matched_ratio,
                    "sample_count": sample_count,
                    "recommended_action": recommended,
                }
            )
        elif _is_name_hint_column(
            col_name,
            effective_type=eff_type,
            is_numeric_or_bool=is_num_col,
        ):
            findings.append(
                {
                    "column": col_name,
                    "pii_type": "name_hint",
                    "confidence": "low",
                    "match_ratio": 0.0,
                    "sample_count": sample_count,
                    "recommended_action": "drop",
                }
            )

    return findings


def _is_already_hashed(text: str) -> bool:
    if not text.startswith(PII_HASH_PREFIX):
        return False
    suffix = text.removeprefix(PII_HASH_PREFIX)
    return bool(_HEX_12_RE.fullmatch(suffix))


def _is_already_masked(text: str) -> bool:
    return "***" in text or text == REDACTED_PII_TOKEN


def mask_pii_value(value: Any, pii_type: str | None = None) -> Any:
    """Deterministically and idempotently mask a scalar PII value while preserving nulls."""
    if value is None or pd.isna(value):
        return value
    text = str(value).strip()
    if not text:
        return value
    if _is_already_hashed(text) or _is_already_masked(text):
        return text

    if (pii_type == "email" or _is_email(text)) and "@" in text:
        local, domain = text.split("@", 1)
        prefix = local[0] if local else ""
        return f"{prefix}***@{domain}"
    if pii_type == "ip_address" or _is_ip_address(text):
        return "***.***.***.***"
    digits = "".join(ch for ch in text if ch.isdigit())
    if pii_type in ("phone", "credit_card_like", "ssn_or_gov_id_like") or len(digits) >= 7:
        last4 = digits[-4:] if len(digits) >= 4 else "****"
        return f"***-***-{last4}"
    return f"{text[0]}***"


def hash_pii_value(column: str, value: Any) -> Any:
    """Deterministically hash a scalar value with salted SHA-256 (12 hex chars), idempotently."""
    if value is None or pd.isna(value):
        return value
    text = str(value).strip()
    if not text:
        return value
    if _is_already_hashed(text):
        return text
    digest = hashlib.sha256(f"zelphi-pii-v1:{column}:{text}".encode()).hexdigest()[:12]
    return f"{PII_HASH_PREFIX}{digest}"


def apply_pii_actions(
    df: pd.DataFrame,
    pii_actions: dict[str, PiiAction],
    pii_types: dict[str, str] | None = None,
    *,
    include_drop: bool = True,
) -> pd.DataFrame:
    """Apply configured PII drop/mask/hash guardrails to a DataFrame without mutating input."""
    if not pii_actions:
        return df.copy(deep=True)

    out = df.copy(deep=True)
    for col, action in pii_actions.items():
        if col not in out.columns:
            continue
        if action == "drop":
            if include_drop:
                out = out.drop(columns=[col])
            continue
        if action == "mask":
            col_type = (pii_types or {}).get(col)
            series = out[col]
            out[col] = series.where(
                series.notna(),
                other=pd.NA,
            ).map(lambda val, ct=col_type: val if pd.isna(val) else mask_pii_value(val, ct))
        elif action == "hash":
            series = out[col]
            out[col] = series.where(
                series.notna(),
                other=pd.NA,
            ).map(lambda val, c=col: val if pd.isna(val) else hash_pii_value(c, val))
    return out


def apply_pii_actions_to_mapping(
    inputs: dict[str, Any],
    pii_actions: dict[str, PiiAction],
    pii_types: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Replay mask/hash PII guardrails idempotently on a single-row mapping."""
    if not pii_actions:
        return dict(inputs)
    out = dict(inputs)
    for col, action in pii_actions.items():
        if col not in out:
            continue
        if action == "mask":
            out[col] = mask_pii_value(out[col], (pii_types or {}).get(col))
        elif action == "hash":
            out[col] = hash_pii_value(col, out[col])
    return out


def _is_pii_column_by_name(col_name: str) -> bool:
    hints = _column_hints(col_name)
    if (
        hints["email"]
        or hints["phone"]
        or hints["ip_address"]
        or hints["credit_card_like"]
        or hints["ssn_or_gov_id_like"]
    ):
        return True
    return _is_name_hint_column(col_name, effective_type="categorical", is_numeric_or_bool=False)


def _replace_inline_ipv4(match: re.Match[str]) -> str:
    candidate = match.group(1)
    try:
        ipaddress.IPv4Address(candidate)
        return REDACTED_PII_TOKEN
    except ValueError:
        return candidate


def _replace_inline_card(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = "".join(ch for ch in raw if ch.isdigit())
    if 13 <= len(digits) <= 19 and len(set(digits)) > 1 and _passes_luhn(digits):
        return REDACTED_PII_TOKEN
    return raw


def _replace_inline_ssn(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = raw.replace("-", "")
    return REDACTED_PII_TOKEN if _is_valid_us_ssn_digits(digits) else raw


def redact_pii_text(text: str) -> str:
    """Scrub inline email, dashed SSN, Luhn card, and IPv4 tokens from summary strings."""
    if not text:
        return text
    cleaned = _EMAIL_INLINE_RE.sub(REDACTED_PII_TOKEN, text)
    cleaned = _SSN_INLINE_RE.sub(_replace_inline_ssn, cleaned)
    cleaned = _CC_INLINE_RE.sub(_replace_inline_card, cleaned)
    cleaned = _IPV4_INLINE_RE.sub(_replace_inline_ipv4, cleaned)
    return cleaned


def collect_pii_columns_from_summary(
    summary: dict[str, Any],
    extra_columns: Iterable[str] | None = None,
) -> set[str]:
    """Gather all PII-flagged column names from explicit list, profile findings, and names."""
    flagged: set[str] = {str(c).strip() for c in (extra_columns or []) if str(c).strip()}
    profile = summary.get("profile")
    if isinstance(profile, dict):
        top_findings = profile.get("pii_findings")
        if isinstance(top_findings, list):
            for f in top_findings:
                if isinstance(f, dict) and f.get("column"):
                    flagged.add(str(f["column"]))
        nested_summary = profile.get("summary")
        if isinstance(nested_summary, dict) and isinstance(
            nested_summary.get("pii_findings"), list
        ):
            for f in nested_summary["pii_findings"]:
                if isinstance(f, dict) and f.get("column"):
                    flagged.add(str(f["column"]))
        cols = profile.get("columns")
        if isinstance(cols, list):
            for col in cols:
                if not isinstance(col, dict):
                    continue
                col_name = str(col.get("name", ""))
                if isinstance(col.get("pii_finding"), dict) or (
                    col_name and _is_pii_column_by_name(col_name)
                ):
                    flagged.add(col_name)

    eda = summary.get("eda")
    if isinstance(eda, dict):
        for list_key in ("categorical_summaries", "categorical_bars"):
            items = eda.get(list_key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        col_name = str(item.get("column", ""))
                        if col_name and _is_pii_column_by_name(col_name):
                            flagged.add(col_name)

    return flagged


def _redact_recursive_strings(node: Any, *, key_hint: str = "") -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            out[k] = _redact_recursive_strings(v, key_hint=str(k))
        return out
    if isinstance(node, list):
        return [_redact_recursive_strings(item, key_hint=key_hint) for item in node]
    if isinstance(node, str):
        if key_hint in _SAFE_METADATA_KEYS or node.startswith(PII_HASH_PREFIX) or "***" in node:
            return node
        return redact_pii_text(node)
    return node


def _redact_category_list(entries: list[Any], label_key: str) -> None:
    for entry in entries:
        if isinstance(entry, dict) and label_key in entry and entry[label_key] is not None:
            entry[label_key] = REDACTED_PII_TOKEN


def redact_pii_from_grounded_summary(
    summary: dict[str, Any],
    pii_columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Return a deep copy of a summary with PII categories and inline tokens safely redacted."""
    redacted = copy.deepcopy(summary)
    flagged_cols = collect_pii_columns_from_summary(redacted, extra_columns=pii_columns)

    profile = redacted.get("profile")
    if isinstance(profile, dict):
        cols = profile.get("columns")
        if isinstance(cols, list):
            for col in cols:
                if not isinstance(col, dict):
                    continue
                col_name = str(col.get("name", ""))
                if col_name in flagged_cols:
                    if isinstance(col.get("top_values"), list):
                        _redact_category_list(col["top_values"], "value")
                    cat_stats = col.get("categorical_stats")
                    if isinstance(cat_stats, dict) and isinstance(
                        cat_stats.get("top_values"), list
                    ):
                        _redact_category_list(cat_stats["top_values"], "value")

    eda = redacted.get("eda")
    if isinstance(eda, dict):
        for list_key, nested_key, label_key in (
            ("categorical_summaries", "top_categories", "category"),
            ("categorical_bars", "bars", "category"),
        ):
            items = eda.get(list_key)
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    col_name = str(item.get("column", ""))
                    if col_name in flagged_cols and isinstance(item.get(nested_key), list):
                        _redact_category_list(item[nested_key], label_key)

    cleaned = _redact_recursive_strings(redacted)
    if isinstance(cleaned, dict) and isinstance(cleaned.get("profile"), dict):
        detected_count = max(
            int(cleaned["profile"].get("pii_columns_detected") or 0),
            len(flagged_cols),
        )
        cleaned["profile"]["pii_columns_detected"] = detected_count
    return cleaned if isinstance(cleaned, dict) else {}
