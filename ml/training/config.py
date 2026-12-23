"""Declarative configuration schema for Milestone 5 ML training & evaluation."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from ml.preprocessing.config import PreprocessingConfig

TaskType = Literal["classification", "regression"]
SplitStrategy = Literal["random", "chronological"]

CLASSIFICATION_MODELS: tuple[str, ...] = (
    "dummy_classifier",
    "logistic_regression",
    "random_forest_classifier",
    "hist_gradient_boosting_classifier",
    "extra_trees_classifier",
    "sgd_classifier",
)
REGRESSION_MODELS: tuple[str, ...] = (
    "dummy_regressor",
    "ridge_regression",
    "random_forest_regressor",
    "hist_gradient_boosting_regressor",
    "extra_trees_regressor",
    "elastic_net",
)


class TrainingConfig(BaseModel):
    """Serializable ML experiment configuration binding task, models, seed, and preprocessing."""

    task_type: TaskType
    target_column: str = Field(min_length=1, max_length=255)
    models: list[str] = Field(min_length=1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    stratify: bool = True
    cv_folds: Literal[3, 5] | None = None
    split_strategy: SplitStrategy = "random"
    time_column: str | None = Field(default=None, max_length=255)
    forecast_horizon: int = Field(default=14, ge=1, le=60)
    enable_lag_features: bool = True
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)

    @field_validator("target_column")
    @classmethod
    def normalize_target(cls, value: str) -> str:
        """Trim target column name and reject blank values."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Target column must not be blank.")
        return trimmed

    @field_validator("time_column")
    @classmethod
    def normalize_time_column(cls, value: str | None) -> str | None:
        """Trim time column name and convert blank strings to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @model_validator(mode="after")
    def validate_models_and_sync_preprocessing(self) -> "TrainingConfig":
        """Validate task-appropriate models, inject baseline if omitted, and sync split/target."""
        if self.split_strategy == "chronological":
            if self.task_type != "regression":
                raise ValueError("Chronological forecasting requires task_type='regression'.")
            if self.time_column is None:
                raise ValueError("time_column is required when split_strategy='chronological'.")
            if self.time_column == self.target_column:
                raise ValueError("time_column cannot be the same as target_column.")
            if self.time_column in self.preprocessing.drop_columns:
                raise ValueError("time_column cannot be listed in preprocessing.drop_columns.")
            if self.preprocessing.pii_actions.get(self.time_column) == "drop":
                raise ValueError("time_column cannot have pii_actions='drop'.")
            self.stratify = False

        allowed = (
            set(CLASSIFICATION_MODELS)
            if self.task_type == "classification"
            else set(REGRESSION_MODELS)
        )
        baseline = "dummy_classifier" if self.task_type == "classification" else "dummy_regressor"

        cleaned_models: list[str] = []
        seen: set[str] = set()
        for raw in self.models:
            name = raw.strip()
            if not name:
                continue
            if name not in allowed:
                raise ValueError(
                    f"Model '{name}' is not supported for task_type='{self.task_type}'."
                )
            if name not in seen:
                seen.add(name)
                cleaned_models.append(name)

        if not cleaned_models:
            raise ValueError("Select at least one model to train.")

        if baseline not in seen:
            cleaned_models.insert(0, baseline)

        self.models = cleaned_models
        self.preprocessing = self.preprocessing.model_copy(
            update={
                "target_column": self.target_column,
                "test_size": self.test_size,
                "random_seed": self.random_seed,
            }
        )
        if self.target_column in self.preprocessing.drop_columns:
            raise ValueError("Target column cannot be listed in preprocessing.drop_columns.")
        if self.target_column in self.preprocessing.pii_actions:
            raise ValueError("Target column cannot have a PII action configured.")
        if (
            self.preprocessing.selected_features is not None
            and self.target_column in self.preprocessing.selected_features
        ):
            raise ValueError("Target column cannot be listed in preprocessing.selected_features.")
        for spec in self.preprocessing.derived_features:
            if self.target_column in (spec.name, spec.source_col, spec.secondary_col):
                raise ValueError(
                    "Target column cannot be used as the name or source of a derived feature."
                )
        return self
