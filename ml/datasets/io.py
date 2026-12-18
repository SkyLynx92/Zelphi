"""Deterministic CSV/XLSX validation, schema inference, and safe preview slicing."""

import math
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from io import BytesIO, StringIO
from pathlib import PurePosixPath
from typing import Any, Literal

import pandas as pd

SemanticDataType = Literal["numeric", "categorical", "boolean", "datetime", "text"]
SupportedFileType = Literal["csv", "xlsx"]

_ALLOWED_EXTENSIONS: dict[str, SupportedFileType] = {
    ".csv": "csv",
    ".xlsx": "xlsx",
}

_BINARY_SIGNATURES: tuple[bytes, ...] = (
    b"PK\x03\x04",
    b"%PDF-",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"MZ",
    b"\x7fELF",
)

_BOOLEAN_TOKENS = frozenset({"true", "false", "yes", "no"})
_NUMERIC_LIKE_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_IDENT_RE = re.compile(r"[^a-z0-9_]+")


class DatasetValidationError(Exception):
    """Raised when an uploaded file or schema update fails deterministic validation."""

    def __init__(
        self,
        message: str,
        code: str = "INVALID_DATASET",
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ParsedDataset:
    """Validated dataset dimensions and inferred schema metadata."""

    name: str
    file_type: SupportedFileType
    file_size_bytes: int
    row_count: int
    column_count: int
    schema_json: dict[str, Any]


def sanitize_dataset_name(filename: str) -> tuple[str, SupportedFileType]:
    """Strip directory traversal, validate extension, and return clean name + file type."""
    normalized = filename.replace("\\", "/").strip()
    leaf = PurePosixPath(normalized).name
    cleaned = _CONTROL_CHARS_RE.sub("", leaf).strip()
    if not cleaned:
        raise DatasetValidationError(
            "Filename is required.",
            code="INVALID_FILENAME",
            status_code=400,
        )

    suffix = PurePosixPath(cleaned).suffix.lower()
    file_type = _ALLOWED_EXTENSIONS.get(suffix)
    if file_type is None:
        raise DatasetValidationError(
            "Unsupported file format. Only .csv and .xlsx files are allowed.",
            code="UNSUPPORTED_FILE_TYPE",
            status_code=415,
        )

    if len(cleaned) > 200:
        stem = PurePosixPath(cleaned).stem[: 200 - len(suffix)]
        cleaned = f"{stem}{suffix}"

    return cleaned, file_type


def _validate_xlsx_container(raw_bytes: bytes, max_bytes: int) -> None:
    if not raw_bytes.startswith(b"PK\x03\x04"):
        raise DatasetValidationError(
            "File does not have a valid XLSX archive signature.",
            code="MALFORMED_XLSX",
            status_code=422,
        )

    max_uncompressed = max(max_bytes * 25, 250 * 1024 * 1024)
    try:
        with zipfile.ZipFile(BytesIO(raw_bytes)) as archive:
            infos = archive.infolist()
            names = [info.filename.lower() for info in infos]
            if "xl/workbook.xml" not in names:
                raise DatasetValidationError(
                    "Uploaded archive is not a valid XLSX workbook.",
                    code="MALFORMED_XLSX",
                    status_code=422,
                )
            if any(name.endswith("vbaproject.bin") for name in names):
                raise DatasetValidationError(
                    "Macro-enabled Excel workbooks are not permitted.",
                    code="MACROS_NOT_ALLOWED",
                    status_code=400,
                )
            total_uncompressed = sum(info.file_size for info in infos)
            if total_uncompressed > max_uncompressed:
                raise DatasetValidationError(
                    "XLSX archive exceeds safe uncompressed size limits.",
                    code="ARCHIVE_TOO_LARGE",
                    status_code=413,
                )
    except zipfile.BadZipFile as exc:
        raise DatasetValidationError(
            "Malformed XLSX file.",
            code="MALFORMED_XLSX",
            status_code=422,
        ) from exc


def _decode_csv_text(raw_bytes: bytes) -> str:
    if b"\x00" in raw_bytes or any(raw_bytes.startswith(sig) for sig in _BINARY_SIGNATURES):
        raise DatasetValidationError(
            "Uploaded .csv file appears to contain binary content rather than CSV text.",
            code="BINARY_FILE_REJECTED",
            status_code=400,
        )

    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise DatasetValidationError(
        "Unable to decode CSV file using supported encodings (UTF-8, CP1252, Latin-1).",
        code="INVALID_CSV_ENCODING",
        status_code=422,
    )


def load_dataset_dataframe(
    raw_bytes: bytes,
    file_type: SupportedFileType,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    usecols: list[str] | Callable[[Any], bool] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load an immutable CSV or XLSX payload into a DataFrame safely."""
    return _load_dataframe(
        raw_bytes,
        file_type,
        max_bytes=max_bytes,
        usecols=usecols,
        nrows=nrows,
    )


def _load_dataframe(
    raw_bytes: bytes,
    file_type: SupportedFileType,
    *,
    max_bytes: int,
    usecols: list[str] | Callable[[Any], bool] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    if file_type == "csv":
        text = _decode_csv_text(raw_bytes)
        try:
            return pd.read_csv(
                StringIO(text),
                low_memory=False,
                usecols=usecols,
                nrows=nrows,
            )
        except Exception as exc:
            raise DatasetValidationError(
                "Malformed CSV file could not be parsed.",
                code="MALFORMED_CSV",
                status_code=422,
            ) from exc

    _validate_xlsx_container(raw_bytes, max_bytes=max_bytes)
    try:
        return pd.read_excel(
            BytesIO(raw_bytes),
            engine="openpyxl",
            usecols=usecols,
            nrows=nrows,
        )
    except DatasetValidationError:
        raise
    except Exception as exc:
        raise DatasetValidationError(
            "Malformed XLSX file could not be parsed.",
            code="MALFORMED_XLSX",
            status_code=422,
        ) from exc


def _make_safe_column_name(raw_name: str, used: set[str], index: int) -> str:
    collapsed = _SAFE_IDENT_RE.sub("_", raw_name.strip().lower()).strip("_")
    if not collapsed:
        collapsed = f"col_{index}"
    elif not collapsed[0].isalpha():
        collapsed = f"col_{collapsed}"

    candidate = collapsed
    suffix = 2
    while candidate in used:
        candidate = f"{collapsed}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _infer_series_type(series: pd.Series, row_count: int) -> SemanticDataType:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    non_null = series.dropna()
    if non_null.empty:
        return "categorical"

    str_values = non_null.astype(str).str.strip()
    non_empty = str_values[str_values != ""]
    if non_empty.empty:
        return "categorical"

    lowered = non_empty.str.lower()
    if set(lowered.unique()).issubset(_BOOLEAN_TOKENS):
        return "boolean"

    sample = non_empty.iloc[:500]
    non_numeric_mask = ~sample.str.match(_NUMERIC_LIKE_RE)
    if int(non_numeric_mask.sum()) == len(sample):
        parsed_dates = pd.to_datetime(sample, errors="coerce", format="mixed")
        if float(parsed_dates.notna().mean()) >= 0.9:
            return "datetime"

    mean_len = float(non_empty.str.len().mean())
    unique_ratio = float(non_empty.nunique(dropna=True)) / float(max(row_count, 1))
    if mean_len > 60.0 or (row_count >= 50 and unique_ratio > 0.8 and mean_len > 25.0):
        return "text"

    return "categorical"


def infer_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Infer deterministic column metadata and memory usage from a DataFrame."""
    used_safe_names: set[str] = set()
    columns: list[dict[str, Any]] = []
    row_count = int(len(df))

    for idx, col in enumerate(df.columns):
        original_name = str(col)
        safe_name = _make_safe_column_name(original_name, used_safe_names, idx)
        series = df.iloc[:, idx]
        inferred_type = _infer_series_type(series, row_count)
        null_count = int(series.isna().sum())
        columns.append(
            {
                "name": original_name,
                "safe_name": safe_name,
                "index": idx,
                "inferred_type": inferred_type,
                "override_type": None,
                "effective_type": inferred_type,
                "null_count": null_count,
            }
        )

    memory_estimate_bytes = int(df.memory_usage(deep=True).sum())
    return {
        "memory_estimate_bytes": memory_estimate_bytes,
        "columns": columns,
    }


def parse_and_validate_dataset(
    *,
    filename: str,
    raw_bytes: bytes,
    max_bytes: int,
    max_rows: int = 5_000,
    max_columns: int = 200,
) -> ParsedDataset:
    """Validate file type, size, signature, and dimensions, then infer schema."""
    clean_name, file_type = sanitize_dataset_name(filename)
    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise DatasetValidationError(
            "Uploaded file is empty.",
            code="EMPTY_FILE",
            status_code=400,
        )
    if size_bytes > max_bytes:
        raise DatasetValidationError(
            f"Uploaded file exceeds the maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            code="FILE_TOO_LARGE",
            status_code=413,
        )

    df = _load_dataframe(raw_bytes, file_type, max_bytes=max_bytes)
    row_count = int(df.shape[0])
    column_count = int(df.shape[1])

    if column_count == 0 or row_count == 0:
        raise DatasetValidationError(
            "Dataset must contain at least one column and one data row.",
            code="EMPTY_DATASET",
            status_code=400,
        )
    if row_count > max_rows:
        raise DatasetValidationError(
            f"Dataset exceeds the maximum limit of {max_rows:,} rows.",
            code="DATASET_DIMENSIONS_EXCEEDED",
            status_code=422,
        )
    if column_count > max_columns:
        raise DatasetValidationError(
            f"Dataset dimensions ({row_count} rows x {column_count} columns) exceed safe limits "
            f"({max_rows:,} rows x {max_columns} columns).",
            code="DATASET_DIMENSIONS_EXCEEDED",
            status_code=422,
        )

    schema_json = infer_schema(df)
    return ParsedDataset(
        name=clean_name,
        file_type=file_type,
        file_size_bytes=size_bytes,
        row_count=row_count,
        column_count=column_count,
        schema_json=schema_json,
    )


def apply_schema_overrides(
    schema_json: dict[str, Any],
    overrides: dict[str, SemanticDataType | None],
) -> dict[str, Any]:
    """Return an updated copy of `schema_json` with validated type overrides applied."""
    raw_columns = schema_json.get("columns", [])
    if not isinstance(raw_columns, list):
        raise DatasetValidationError(
            "Stored schema metadata is invalid.",
            code="INVALID_SCHEMA",
            status_code=500,
        )

    known_names = {str(col["name"]) for col in raw_columns if isinstance(col, dict)}
    unknown = [name for name in overrides if name not in known_names]
    if unknown:
        raise DatasetValidationError(
            f"Unknown column(s) in schema override: {', '.join(unknown)}.",
            code="UNKNOWN_COLUMN",
            status_code=422,
        )

    updated_columns: list[dict[str, Any]] = []
    for col in raw_columns:
        col_copy = dict(col)
        col_name = str(col_copy["name"])
        if col_name in overrides:
            override_val = overrides[col_name]
            col_copy["override_type"] = override_val
            col_copy["effective_type"] = override_val or col_copy["inferred_type"]
        updated_columns.append(col_copy)

    return {
        **schema_json,
        "columns": updated_columns,
    }


def _to_json_scalar(value: Any) -> Any:
    if value is None:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def read_preview_slice(
    raw_bytes: bytes,
    file_type: SupportedFileType,
    *,
    offset: int = 0,
    limit: int = 100,
    max_bytes: int = 10 * 1024 * 1024,
) -> list[dict[str, Any]]:
    """Read a JSON-safe paginated slice of rows from an immutable dataset file."""
    nrows = offset + limit if file_type == "csv" else None
    df = _load_dataframe(raw_bytes, file_type, max_bytes=max_bytes, nrows=nrows)
    sliced = df.iloc[offset : offset + limit]
    column_names = [str(col) for col in sliced.columns]

    records: list[dict[str, Any]] = []
    for row_tuple in sliced.itertuples(index=False, name=None):
        records.append(
            {
                col_name: _to_json_scalar(cell_value)
                for col_name, cell_value in zip(column_names, row_tuple, strict=True)
            }
        )
    return records
