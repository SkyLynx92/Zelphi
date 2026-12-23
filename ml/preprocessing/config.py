"""Declarative, reproducible configuration schema for data cleaning & preprocessing."""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MissingRowPolicy = Literal["keep", "drop_any", "drop_target_only"]
NumericImputationStrategy = Literal["median", "mean", "constant", "none"]
CategoricalImputationStrategy = Literal["most_frequent", "constant", "none"]
NumericScalingStrategy = Literal["standard", "minmax", "robust", "none"]
CategoricalEncodingStrategy = Literal["onehot", "ordinal", "none"]
OutlierMethod = Literal["none", "iqr_clip", "iqr_drop_train"]
PiiAction = Literal["drop", "mask", "hash"]
DerivedFeatureOp = Literal[
    "ratio",
    "difference",
    "sum",
    "product",
    "log1p",
    "square",
    "abs",
    "date_year",
    "date_month",
    "date_dayofweek",
    "date_is_weekend",
]

BINARY_DERIVED_OPS: frozenset[str] = frozenset({"ratio", "difference", "sum", "product"})
UNARY_NUMERIC_DERIVED_OPS: frozenset[str] = frozenset({"log1p", "square", "abs"})
DATETIME_DERIVED_OPS: frozenset[str] = frozenset(
    {"date_year", "date_month", "date_dayofweek", "date_is_weekend"}
)
MAX_DERIVED_FEATURES = 15
_DERIVED_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")
_RESERVED_DERIVED_PREFIXES = ("ts_", "predicted_", "conformal_")


class PreprocessingValidationError(Exception):
    """Domain validation error surfaced with safe code/message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class DerivedFeatureSpec(BaseModel):
    """Safe, allowlisted specification for a vectorized derived feature column."""

    name: str = Field(..., min_length=1, max_length=64)
    op: DerivedFeatureOp
    source_col: str = Field(..., min_length=1, max_length=255)
    secondary_col: str | None = Field(default=None, max_length=255)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Validate identifier format and forbid reserved internal prefixes."""
        trimmed = value.strip()
        if not trimmed or not _DERIVED_NAME_RE.match(trimmed):
            raise ValueError(
                "Derived feature name must start with a letter or underscore and contain "
                "only letters, digits, or underscores (max 64 characters)."
            )
        if trimmed.lower().startswith(_RESERVED_DERIVED_PREFIXES):
            raise ValueError(
                "Derived feature name cannot start with reserved prefix "
                "'ts_', 'predicted_', or 'conformal_'."
            )
        return trimmed

    @field_validator("source_col")
    @classmethod
    def normalize_source_col(cls, value: str) -> str:
        """Trim source column name and reject blank strings."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("source_col must not be blank.")
        return trimmed

    @field_validator("secondary_col")
    @classmethod
    def normalize_secondary_col(cls, value: str | None) -> str | None:
        """Trim secondary column name and collapse empty strings to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @model_validator(mode="after")
    def validate_op_columns(self) -> "DerivedFeatureSpec":
        """Enforce binary vs. unary/datetime arity constraints."""
        if self.op in BINARY_DERIVED_OPS:
            if not self.secondary_col:
                raise ValueError(f"Operation '{self.op}' requires secondary_col.")
        elif self.secondary_col is not None:
            raise ValueError(f"Operation '{self.op}' does not accept secondary_col.")
        return self


def _dedupe_columns(values: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in values:
        name = raw.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        cleaned.append(name)
    return cleaned


class PreprocessingConfig(BaseModel):
    """Serializable preprocessing specification driving scikit-learn pipelines."""

    target_column: str | None = Field(default=None, max_length=255)
    drop_columns: list[str] = Field(default_factory=list)
    selected_features: list[str] | None = Field(default=None)
    drop_duplicates: bool = False
    missing_row_policy: MissingRowPolicy = "keep"
    numeric_imputation: NumericImputationStrategy = "median"
    numeric_fill_value: float = 0.0
    categorical_imputation: CategoricalImputationStrategy = "most_frequent"
    categorical_fill_value: str = Field(default="missing", max_length=120)
    numeric_scaling: NumericScalingStrategy = "standard"
    categorical_encoding: CategoricalEncodingStrategy = "onehot"
    outlier_method: OutlierMethod = "none"
    outlier_iqr_multiplier: float = Field(default=1.5, ge=0.5, le=10.0)
    variance_threshold: float | None = Field(default=None, ge=0.0)
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    pii_actions: dict[str, PiiAction] = Field(default_factory=dict)
    derived_features: list[DerivedFeatureSpec] = Field(
        default_factory=list,
        max_length=MAX_DERIVED_FEATURES,
    )

    @field_validator("pii_actions")
    @classmethod
    def normalize_pii_actions(cls, value: dict[str, PiiAction]) -> dict[str, PiiAction]:
        """Trim column keys in pii_actions and omit blank entries."""
        cleaned: dict[str, PiiAction] = {}
        for raw_key, action in value.items():
            key = raw_key.strip()
            if key:
                cleaned[key] = action
        return cleaned

    @field_validator("target_column")
    @classmethod
    def normalize_target(cls, value: str | None) -> str | None:
        """Trim target column name and convert empty values to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @field_validator("drop_columns")
    @classmethod
    def normalize_drop_columns(cls, value: list[str]) -> list[str]:
        """Trim and deduplicate dropped column names."""
        return _dedupe_columns(value)

    @field_validator("selected_features")
    @classmethod
    def normalize_selected_features(cls, value: list[str] | None) -> list[str] | None:
        """Trim and deduplicate selected feature names."""
        if value is None:
            return None
        return _dedupe_columns(value)

    @field_validator("categorical_fill_value")
    @classmethod
    def normalize_cat_fill(cls, value: str) -> str:
        """Normalize categorical fill value so constant imputation stays non-empty."""
        trimmed = value.strip()
        return trimmed or "missing"

    @model_validator(mode="after")
    def validate_consistency(self) -> "PreprocessingConfig":
        """Enforce non-conflicting target, drop, and selected feature rules."""
        if self.target_column is not None:
            if self.target_column in self.drop_columns:
                raise ValueError("Target column cannot also be included in drop_columns.")
            if self.selected_features is not None and self.target_column in self.selected_features:
                raise ValueError("Target column should not be included in selected_features.")
            if self.target_column in self.pii_actions:
                raise ValueError("Target column cannot have a PII action configured.")
        elif self.missing_row_policy == "drop_target_only":
            raise ValueError(
                "missing_row_policy='drop_target_only' requires a target_column to be set."
            )

        if self.selected_features is not None:
            overlap = set(self.selected_features).intersection(self.drop_columns)
            if overlap:
                joined = ", ".join(sorted(overlap))
                raise ValueError(f"Columns cannot be both selected and dropped: {joined}")

        if len(self.derived_features) > MAX_DERIVED_FEATURES:
            raise ValueError(
                f"At most {MAX_DERIVED_FEATURES} derived features may be configured per pipeline."
            )

        drop_set = set(self.drop_columns)
        seen_derived: set[str] = set()
        for spec in self.derived_features:
            if spec.name in seen_derived:
                raise ValueError(f"Duplicate derived feature name: '{spec.name}'.")
            seen_derived.add(spec.name)

            if self.target_column is not None and self.target_column in (
                spec.name,
                spec.source_col,
                spec.secondary_col,
            ):
                raise ValueError(
                    "Target column cannot be used as the name or source of a derived feature."
                )

            if spec.name in drop_set:
                raise ValueError(f"Derived feature '{spec.name}' cannot also be in drop_columns.")
            for ref_col in (spec.source_col, spec.secondary_col):
                if ref_col is None:
                    continue
                if ref_col in drop_set:
                    raise ValueError(
                        f"Derived feature '{spec.name}' cannot reference "
                        f"dropped column '{ref_col}'."
                    )
                if ref_col in self.pii_actions:
                    action = self.pii_actions[ref_col]
                    raise ValueError(
                        f"Derived feature '{spec.name}' cannot reference PII column "
                        f"'{ref_col}' with action '{action}'."
                    )
            if spec.name in self.pii_actions:
                raise ValueError(f"Derived feature '{spec.name}' cannot have a PII action.")
        return self
