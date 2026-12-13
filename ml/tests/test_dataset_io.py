"""Unit tests for deterministic CSV/XLSX validation, schema inference, and preview."""

import json
import zipfile
from io import BytesIO

import pandas as pd
import pytest

from ml.datasets.io import (
    DatasetValidationError,
    apply_schema_overrides,
    parse_and_validate_dataset,
    read_preview_slice,
    sanitize_dataset_name,
)


def _make_xlsx_bytes(df: pd.DataFrame, *, include_macro: bool = False) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    if not include_macro:
        return buf.getvalue()

    macro_buf = BytesIO()
    with (
        zipfile.ZipFile(BytesIO(buf.getvalue()), "r") as src,
        zipfile.ZipFile(macro_buf, "w") as dst,
    ):
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        dst.writestr("xl/vbaProject.bin", b"FAKE_VBA_MACRO")
    return macro_buf.getvalue()


def test_sanitize_dataset_name_strips_paths_and_validates_extension() -> None:
    """Path traversal is stripped and unsupported extensions raise 415."""
    clean_name, file_type = sanitize_dataset_name(r"C:\fakepath\..\..\sales_2026.CSV")
    assert clean_name == "sales_2026.CSV"
    assert file_type == "csv"

    with pytest.raises(DatasetValidationError) as exc_info:
        sanitize_dataset_name("notes.txt")
    assert exc_info.value.status_code == 415
    assert exc_info.value.code == "UNSUPPORTED_FILE_TYPE"


def test_parse_valid_csv_encodings_and_xlsx() -> None:
    """Valid UTF-8 BOM, Latin-1 CSV, and XLSX files parse with accurate counts."""
    utf8_bom = "\ufeffid,amount,category\n1,12.5,alpha\n2,18.0,beta\n".encode()
    parsed_csv = parse_and_validate_dataset(
        filename="sales.csv",
        raw_bytes=utf8_bom,
        max_bytes=1024 * 1024,
    )
    assert parsed_csv.file_type == "csv"
    assert parsed_csv.row_count == 2
    assert parsed_csv.column_count == 3

    latin1_bytes = "city,note\nSão Paulo,café\n".encode("latin-1")
    parsed_latin = parse_and_validate_dataset(
        filename="cities.csv",
        raw_bytes=latin1_bytes,
        max_bytes=1024 * 1024,
    )
    assert parsed_latin.row_count == 1
    assert parsed_latin.column_count == 2

    xlsx_bytes = _make_xlsx_bytes(pd.DataFrame({"score": [0.9, 0.8], "label": ["yes", "no"]}))
    parsed_xlsx = parse_and_validate_dataset(
        filename="scores.xlsx",
        raw_bytes=xlsx_bytes,
        max_bytes=1024 * 1024,
    )
    assert parsed_xlsx.file_type == "xlsx"
    assert parsed_xlsx.row_count == 2
    assert parsed_xlsx.column_count == 2


def test_rejects_empty_oversized_binary_malformed_macro_and_excess_dimensions() -> None:
    """All invalid file conditions fail with explicit status codes."""
    with pytest.raises(DatasetValidationError) as empty_exc:
        parse_and_validate_dataset(filename="empty.csv", raw_bytes=b"", max_bytes=1024)
    assert empty_exc.value.code == "EMPTY_FILE"

    with pytest.raises(DatasetValidationError) as header_only_exc:
        parse_and_validate_dataset(filename="headers.csv", raw_bytes=b"a,b\n", max_bytes=1024)
    assert header_only_exc.value.code == "EMPTY_DATASET"

    with pytest.raises(DatasetValidationError) as size_exc:
        parse_and_validate_dataset(
            filename="big.csv",
            raw_bytes=b"a\n1\n" * 500,
            max_bytes=100,
        )
    assert size_exc.value.status_code == 413

    with pytest.raises(DatasetValidationError) as binary_csv_exc:
        parse_and_validate_dataset(
            filename="fake.csv",
            raw_bytes=b"PK\x03\x04not-a-csv",
            max_bytes=1024 * 1024,
        )
    assert binary_csv_exc.value.code == "BINARY_FILE_REJECTED"

    with pytest.raises(DatasetValidationError) as bad_xlsx_exc:
        parse_and_validate_dataset(
            filename="broken.xlsx",
            raw_bytes=b"not-a-zip-file",
            max_bytes=1024 * 1024,
        )
    assert bad_xlsx_exc.value.code == "MALFORMED_XLSX"

    macro_xlsx = _make_xlsx_bytes(pd.DataFrame({"a": [1, 2]}), include_macro=True)
    with pytest.raises(DatasetValidationError) as macro_exc:
        parse_and_validate_dataset(
            filename="macro.xlsx",
            raw_bytes=macro_xlsx,
            max_bytes=1024 * 1024,
        )
    assert macro_exc.value.code == "MACROS_NOT_ALLOWED"

    with pytest.raises(DatasetValidationError) as dim_exc:
        parse_and_validate_dataset(
            filename="too_many_rows.csv",
            raw_bytes=b"x\n1\n2\n3\n4\n5\n",
            max_bytes=1024 * 1024,
            max_rows=3,
        )
    assert dim_exc.value.code == "DATASET_DIMENSIONS_EXCEEDED"
    assert "3 rows" in dim_exc.value.message

    # Default 5,000-row cap rejects 5,001 rows cleanly
    over_5k_csv = b"x\n" + (b"1\n" * 5_001)
    with pytest.raises(DatasetValidationError) as default_row_exc:
        parse_and_validate_dataset(
            filename="over_5k.csv",
            raw_bytes=over_5k_csv,
            max_bytes=10 * 1024 * 1024,
        )
    assert default_row_exc.value.status_code == 422
    assert "5,000 rows" in default_row_exc.value.message


def test_schema_inference_safe_names_overrides_and_json_preview() -> None:
    """Infers all 5 semantic types, deduplicates safe names, overrides types, and sanitizes NaNs."""
    long_note = "A detailed customer support summary spanning more than sixty characters easily."
    csv_text = (
        "Amount,amount!,Flag,Signup Date,Notes\n"
        f"10.5,,yes,2026-01-15,{long_note}\n"
        f",4,no,2026-02-20,{long_note}\n"
    )
    raw = csv_text.encode("utf-8")
    parsed = parse_and_validate_dataset(filename="mixed.csv", raw_bytes=raw, max_bytes=1024 * 1024)

    cols = {col["name"]: col for col in parsed.schema_json["columns"]}
    assert cols["Amount"]["safe_name"] == "amount"
    assert cols["amount!"]["safe_name"] == "amount_2"
    assert cols["Amount"]["inferred_type"] == "numeric"
    assert cols["Amount"]["null_count"] == 1
    assert cols["Flag"]["inferred_type"] == "boolean"
    assert cols["Signup Date"]["inferred_type"] == "datetime"
    assert cols["Notes"]["inferred_type"] == "text"

    overridden = apply_schema_overrides(parsed.schema_json, {"Flag": "categorical"})
    ov_cols = {col["name"]: col for col in overridden["columns"]}
    assert ov_cols["Flag"]["inferred_type"] == "boolean"
    assert ov_cols["Flag"]["override_type"] == "categorical"
    assert ov_cols["Flag"]["effective_type"] == "categorical"

    cleared = apply_schema_overrides(overridden, {"Flag": None})
    cl_cols = {col["name"]: col for col in cleared["columns"]}
    assert cl_cols["Flag"]["override_type"] is None
    assert cl_cols["Flag"]["effective_type"] == "boolean"

    with pytest.raises(DatasetValidationError) as unknown_col:
        apply_schema_overrides(parsed.schema_json, {"NonExistent": "numeric"})
    assert unknown_col.value.code == "UNKNOWN_COLUMN"

    rows = read_preview_slice(raw, "csv", offset=0, limit=1)
    assert len(rows) == 1
    assert rows[0]["Amount"] == 10.5
    assert rows[0]["amount!"] is None
    json.dumps(rows, allow_nan=False)


def test_parse_and_validate_dataset_10mb_boundaries_csv_and_xlsx() -> None:
    """10 MB boundary allows <= 10 MB and raises 413 FILE_TOO_LARGE above 10 MB for CSV & XLSX."""
    ten_mb = 10 * 1024 * 1024

    def _csv_exact(size: int) -> bytes:
        header = b"id,text\n"
        parts = [header]
        total = len(header)
        row_bytes = f"1,{'x' * 10_000}\n".encode()
        while total + len(row_bytes) <= size - 32:
            parts.append(row_bytes)
            total += len(row_bytes)
        rem = size - total
        parts.append(b"2," + (b"y" * (rem - 3)) + b"\n")
        data = b"".join(parts)
        assert len(data) == size
        return data

    def _xlsx_exact(size: int) -> bytes:
        base = _make_xlsx_bytes(pd.DataFrame({"id": [1], "val": ["ok"]}))

        def _build(pad: bytes) -> bytes:
            out = BytesIO()
            with (
                zipfile.ZipFile(BytesIO(base), "r") as src,
                zipfile.ZipFile(out, "w") as dst,
            ):
                for info in src.infolist():
                    dst.writestr(info, src.read(info.filename))
                dst.writestr("xl/media/pad.bin", pad, compress_type=zipfile.ZIP_STORED)
            return out.getvalue()

        overhead = len(_build(b""))
        data = _build(b"0" * (size - overhead))
        assert len(data) == size
        return data

    for label, builder, ext in [
        ("below.csv", _csv_exact(ten_mb - 256), "csv"),
        ("exact.csv", _csv_exact(ten_mb), "csv"),
        ("below.xlsx", _xlsx_exact(ten_mb - 256), "xlsx"),
        ("exact.xlsx", _xlsx_exact(ten_mb), "xlsx"),
    ]:
        parsed = parse_and_validate_dataset(filename=label, raw_bytes=builder, max_bytes=ten_mb)
        assert parsed.file_type == ext

    for bad_name, oversized in [
        ("over.csv", _csv_exact(ten_mb + 1)),
        ("over.xlsx", _xlsx_exact(ten_mb + 1)),
    ]:
        with pytest.raises(DatasetValidationError) as exc_info:
            parse_and_validate_dataset(filename=bad_name, raw_bytes=oversized, max_bytes=ten_mb)
        assert exc_info.value.code == "FILE_TOO_LARGE"
        assert exc_info.value.status_code == 413
        assert "10 MB" in exc_info.value.message
