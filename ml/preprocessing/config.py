"""Declarative, reproducible configuration schema for data cleaning & preprocessing."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MissingRowPolicy = Literal["keep", "drop_any", "drop_target_only"]
NumericImputationStrategy = Literal["median", "mean", "constant", "none"]
CategoricalImputationStrategy = Literal["most_frequent", "constant", "none"]
NumericScalingStrategy = Literal["standard", "minmax", "robust", "none"]
CategoricalEncodingStrategy = Literal["onehot", "ordinal", "none"]
OutlierMethod = Literal["none", "iqr_clip", "iqr_drop_train"]
PiiAction = Literal["drop", "mask", "hash"]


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
        return self
