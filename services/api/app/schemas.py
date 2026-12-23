"""Shared Pydantic request, response, and error schemas for the API."""

import math
import re
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ml.preprocessing.config import PreprocessingConfig
from ml.training.config import TaskType, TrainingConfig


class HealthResponse(BaseModel):
    """Health-check payload returned by system probe endpoints."""

    status: Literal["ok"]
    service: str
    version: str
    environment: str
    timestamp: datetime


class ErrorEnvelope(BaseModel):
    """Standard error payload returned for HTTP, validation, and server errors."""

    code: str
    message: str
    details: dict[str, Any] | list[dict[str, Any]] | None = None
    request_id: str


class UserProfileResponse(BaseModel):
    """Authenticated user profile metadata."""

    id: UUID
    email: str | None = None
    display_name: str | None = None


class ProjectCreateRequest(BaseModel):
    """Payload to create a new user-owned project."""

    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Trim project name and reject whitespace-only values."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Project name must not be blank.")
        return trimmed

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        """Trim description and convert blank strings to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None


class ProjectUpdateRequest(BaseModel):
    """Payload to rename, update description, or archive/restore a project."""

    name: str | None = Field(default=None, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    archived: bool | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        """Trim updated name and reject whitespace-only values."""
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Project name must not be blank.")
        return trimmed

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        """Trim updated description and convert blank strings to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> "ProjectUpdateRequest":
        """Ensure at least one updatable field was explicitly provided."""
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to update.")
        if "name" in self.model_fields_set and self.name is None:
            raise ValueError("Project name cannot be null.")
        if "archived" in self.model_fields_set and self.archived is None:
            raise ValueError("Archived flag cannot be null.")
        return self


class ProjectResponse(BaseModel):
    """Persisted project representation."""

    id: UUID
    owner_id: UUID
    name: str
    description: str | None = None
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None = None


class ProjectListResponse(BaseModel):
    """Paginated list of projects belonging to the authenticated user."""

    items: list[ProjectResponse]
    limit: int
    offset: int
    count: int


SemanticDataType = Literal["numeric", "categorical", "boolean", "datetime", "text"]
SupportedFileType = Literal["csv", "xlsx"]
DatasetStatus = Literal["uploading", "ready", "failed"]


class ColumnSchemaItem(BaseModel):
    """Inferred and user-overridden metadata for a single dataset column."""

    name: str
    safe_name: str
    index: int
    inferred_type: SemanticDataType
    override_type: SemanticDataType | None = None
    effective_type: SemanticDataType
    null_count: int = Field(ge=0)


class DatasetSchemaPayload(BaseModel):
    """Structured schema payload stored in `datasets.schema_json`."""

    memory_estimate_bytes: int = Field(ge=0)
    columns: list[ColumnSchemaItem]


class DatasetResponse(BaseModel):
    """Persisted dataset metadata record."""

    model_config = ConfigDict(populate_by_name=True)

    id: UUID
    project_id: UUID
    owner_id: UUID
    name: str
    storage_path: str
    file_type: SupportedFileType
    file_size_bytes: int
    row_count: int | None = None
    column_count: int | None = None
    schema_info: DatasetSchemaPayload | None = Field(default=None, alias="schema_json")
    status: DatasetStatus
    created_at: datetime


class DatasetListResponse(BaseModel):
    """Paginated list of datasets belonging to the authenticated user."""

    items: list[DatasetResponse]
    limit: int
    offset: int
    count: int


class DatasetPreviewResponse(BaseModel):
    """Paginated preview rows along with column metadata."""

    dataset_id: UUID
    name: str
    file_type: SupportedFileType
    row_count: int | None = None
    column_count: int | None = None
    offset: int
    limit: int
    columns: list[ColumnSchemaItem]
    rows: list[dict[str, Any]]


class DatasetSchemaUpdateRequest(BaseModel):
    """User type overrides keyed by original column name."""

    overrides: dict[str, SemanticDataType | None]

    @model_validator(mode="after")
    def require_non_empty_overrides(self) -> "DatasetSchemaUpdateRequest":
        """Ensure at least one column override is specified."""
        if not self.overrides:
            raise ValueError("Provide at least one column override.")
        return self


JobType = Literal["profile", "eda", "train", "report"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class ProfileJobRequest(BaseModel):
    """Optional parameters when starting a dataset profiling job."""

    iqr_multiplier: float = Field(default=1.5, gt=0.0, le=10.0)


class EdaJobRequest(BaseModel):
    """Optional parameters when generating EDA charts and summaries."""

    selected_x: str | None = Field(default=None, max_length=200)
    selected_y: str | None = Field(default=None, max_length=200)


class AnalysisJobResponse(BaseModel):
    """Status, progress, and safe error metadata for a background analysis job."""

    id: UUID
    dataset_id: UUID
    owner_id: UUID
    job_type: JobType
    status: JobStatus
    progress: int = Field(ge=0, le=100)
    error_code: str | None = None
    error_message_safe: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class AnalysisJobListResponse(BaseModel):
    """Paginated list of analysis jobs for a dataset."""

    items: list[AnalysisJobResponse]
    limit: int
    offset: int
    count: int


class DatasetProfileResultResponse(BaseModel):
    """Latest completed profiling output for a dataset."""

    dataset_id: UUID
    job_id: UUID
    computed_at: datetime
    profile: dict[str, Any]


class DatasetEdaResultResponse(BaseModel):
    """Latest completed EDA output for a dataset."""

    dataset_id: UUID
    job_id: UUID
    computed_at: datetime
    eda: dict[str, Any]


class PreprocessingConfigCreateRequest(BaseModel):
    """Payload to validate and persist a reproducible preprocessing configuration."""

    name: str = Field(min_length=1, max_length=120)
    config: PreprocessingConfig
    is_default: bool = False

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Trim configuration name and reject whitespace-only values."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Configuration name must not be blank.")
        return trimmed


class PreprocessingConfigUpdateRequest(BaseModel):
    """Payload to update a saved preprocessing configuration."""

    name: str | None = Field(default=None, max_length=120)
    config: PreprocessingConfig | None = None
    is_default: bool | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        """Trim updated name and reject whitespace-only values."""
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Configuration name must not be blank.")
        return trimmed

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> "PreprocessingConfigUpdateRequest":
        """Ensure at least one updatable field was explicitly provided."""
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to update.")
        if "name" in self.model_fields_set and self.name is None:
            raise ValueError("Configuration name cannot be null.")
        if "config" in self.model_fields_set and self.config is None:
            raise ValueError("Preprocessing config cannot be null.")
        if "is_default" in self.model_fields_set and self.is_default is None:
            raise ValueError("is_default cannot be null.")
        return self


class PreprocessingConfigResponse(BaseModel):
    """Persisted dataset-scoped preprocessing configuration record."""

    id: UUID
    dataset_id: UUID
    owner_id: UUID
    name: str
    version: int = Field(ge=1)
    config_json: PreprocessingConfig
    summary_json: dict[str, Any] | None = None
    is_default: bool = False
    created_at: datetime
    updated_at: datetime


class PreprocessingConfigListResponse(BaseModel):
    """Paginated list of preprocessing configurations for an owned dataset."""

    items: list[PreprocessingConfigResponse]
    limit: int
    offset: int
    count: int


class PreprocessingPreviewRequest(BaseModel):
    """Payload to preview a leak-free preprocessing pipeline without mutating data."""

    config: PreprocessingConfig
    preview_limit: int = Field(default=25, ge=5, le=100)


class PreprocessingPreviewResponse(BaseModel):
    """Transformed train/test preview rows, outlier stats, and pipeline steps."""

    dataset_id: UUID
    summary: dict[str, Any]
    outlier_summary: list[dict[str, Any]]
    output_columns: list[str]
    train_preview_rows: list[dict[str, Any]]
    test_preview_rows: list[dict[str, Any]]
    warnings: list[str]
    pipeline_steps: list[str]


class TargetInspectRequest(BaseModel):
    """Request payload to inspect a candidate target column before training."""

    target_column: str = Field(min_length=1, max_length=255)

    @field_validator("target_column")
    @classmethod
    def validate_target_column(cls, value: str) -> str:
        """Trim target column name and reject blank values."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Target column must not be blank.")
        return trimmed


class TargetInspectResponse(BaseModel):
    """Target suitability, suggested task type, distribution, and leakage warnings."""

    dataset_id: UUID
    target_column: str
    inferred_target_type: SemanticDataType
    suggested_task: TaskType
    rationale: str
    row_count: int = Field(ge=0)
    non_null_count: int = Field(ge=0)
    null_count: int = Field(ge=0)
    unique_count: int = Field(ge=0)
    class_distribution: list[dict[str, Any]]
    numeric_summary: dict[str, float | None] | None = None
    imbalance_warning: str | None = None
    leakage_warnings: list[str]
    time_candidates: list[dict[str, Any]] = Field(default_factory=list)
    recommended_time_column: str | None = None


class ExperimentCreateRequest(BaseModel):
    """Payload to enqueue an asynchronous ML training & evaluation experiment."""

    name: str | None = Field(default=None, max_length=120)
    task_type: TaskType
    target_column: str = Field(min_length=1, max_length=255)
    models: list[str] = Field(min_length=1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    stratify: bool = True
    cv_folds: Literal[3, 5] | None = None
    split_strategy: Literal["random", "chronological"] = "random"
    time_column: str | None = Field(default=None, max_length=255)
    forecast_horizon: int = Field(default=14, ge=1, le=60)
    enable_lag_features: bool = True
    preprocessing_config_id: UUID | None = None
    preprocessing: PreprocessingConfig | None = None

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str | None) -> str | None:
        """Trim experiment name and convert blank strings to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @field_validator("time_column")
    @classmethod
    def normalize_time_column(cls, value: str | None) -> str | None:
        """Trim time column name and convert blank strings to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @field_validator("target_column")
    @classmethod
    def validate_target_column(cls, value: str) -> str:
        """Trim target column name and reject blank values."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Target column must not be blank.")
        return trimmed


class ExperimentResponse(BaseModel):
    """Persisted ML experiment record with configuration, status, metrics, and artifact path."""

    id: UUID
    project_id: UUID
    dataset_id: UUID
    preprocessing_config_id: UUID | None = None
    job_id: UUID | None = None
    owner_id: UUID
    name: str
    task_type: TaskType
    target_column: str
    status: JobStatus
    config_json: TrainingConfig
    metrics_json: dict[str, Any] | None = None
    best_model_name: str | None = None
    artifact_path: str | None = None
    error_code: str | None = None
    error_message_safe: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class ExperimentListResponse(BaseModel):
    """Paginated list of user-owned ML experiments."""

    items: list[ExperimentResponse]
    limit: int
    offset: int
    count: int


class ExperimentCompareRequest(BaseModel):
    """Payload selecting two or more experiments of the same task type to compare."""

    experiment_ids: list[UUID] = Field(min_length=2, max_length=10)


class ExperimentComparisonEntry(BaseModel):
    """Normalized comparison row for one completed or tracked experiment."""

    experiment_id: UUID
    name: str
    dataset_id: UUID
    target_column: str
    task_type: TaskType
    status: JobStatus
    best_model_name: str | None = None
    best_metrics: dict[str, Any] = Field(default_factory=dict)
    baseline_model_name: str | None = None
    baseline_metrics: dict[str, Any] = Field(default_factory=dict)
    config_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ExperimentCompareResponse(BaseModel):
    """Side-by-side experiment comparison summary."""

    task_type: TaskType
    primary_metric: str
    items: list[ExperimentComparisonEntry]


class InferenceFeatureSchema(BaseModel):
    """Single input feature specification extracted from a fitted model pipeline."""

    name: str
    kind: Literal["numeric", "categorical"]
    default_value: float | str | None = None
    options: list[str] | None = None


class FeatureImportanceItem(BaseModel):
    """Normalized global feature importance entry mapped to an original column."""

    feature: str
    importance: float
    normalized_importance: float


class PredictionContributionItem(BaseModel):
    """Signed local feature contribution relative to training imputer baseline."""

    feature: str
    value: float | str | None = None
    baseline_value: float | str | None = None
    impact: float
    direction: Literal["positive", "negative", "neutral"]


_VALID_CONFORMAL_LEVELS: tuple[float, ...] = (0.8, 0.9, 0.95)


class DerivedFeatureSchemaItem(BaseModel):
    """Read-only metadata describing an auto-computed derived feature."""

    name: str
    op: str
    source_col: str
    secondary_col: str | None = None


class InferenceSchemaResponse(BaseModel):
    """Input form metadata for interactive single-row inference."""

    experiment_id: UUID
    experiment_name: str
    task_type: TaskType
    target_column: str
    best_model_name: str | None = None
    features: list[InferenceFeatureSchema]
    classes: list[str] | None = None
    feature_importances: list[FeatureImportanceItem] = Field(default_factory=list)
    feature_importance_method: str | None = None
    conformal: dict[str, Any] | None = None
    derived_features: list[DerivedFeatureSchemaItem] = Field(default_factory=list)


class PredictRequest(BaseModel):
    """Payload containing raw feature values keyed by column name."""

    inputs: dict[str, Any] = Field(default_factory=dict)
    confidence_level: float = 0.9

    @field_validator("confidence_level")
    @classmethod
    def validate_confidence_level(cls, value: float) -> float:
        """Restrict conformal confidence level to supported 0.80, 0.90, and 0.95 values."""
        rounded = round(float(value), 2)
        if rounded not in _VALID_CONFORMAL_LEVELS:
            raise ValueError("confidence_level must be one of 0.8, 0.9, or 0.95.")
        return rounded


class PredictionProbability(BaseModel):
    """Class probability entry for classification predictions."""

    label: str
    probability: float


class ConformalPredictionOutput(BaseModel):
    """Finite-sample split-conformal prediction interval or set output."""

    confidence_level: float
    available: bool
    calibration_n: int = 0
    non_exchangeable_warning: bool = False
    warning: str | None = None
    lower: float | None = None
    upper: float | None = None
    half_width: float | None = None
    prediction_set: list[str] | None = None
    set_size: int | None = None
    is_singleton: bool | None = None
    needs_review: bool | None = None
    prob_threshold: float | None = None


class PredictResponse(BaseModel):
    """Single-row prediction output returned by the Interactive Inference Playground."""

    experiment_id: UUID
    task_type: TaskType
    target_column: str
    best_model_name: str | None = None
    predicted_value: str | float
    probabilities: list[PredictionProbability] | None = None
    contributions: list[PredictionContributionItem] = Field(default_factory=list)
    conformal: ConformalPredictionOutput | None = None
    warnings: list[str] = Field(default_factory=list)


ExplanationScope = Literal["profile", "eda", "experiment", "dataset_overview"]
ReportType = Literal["full", "profile_eda", "experiment"]
ReportStyle = Literal["executive", "technical", "concise", "stakeholder"]


class ExplanationRequest(BaseModel):
    """Request payload for a grounded explanation over computed summaries."""

    scope: ExplanationScope = "dataset_overview"
    experiment_id: UUID | None = None
    focus_columns: list[str] = Field(default_factory=list, max_length=15)
    question: str | None = Field(default=None, max_length=500)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str | None) -> str | None:
        """Trim user question and collapse blank strings to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @field_validator("focus_columns")
    @classmethod
    def normalize_focus_columns(cls, values: list[str]) -> list[str]:
        """Trim non-empty column names while preserving order."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for val in values:
            item = val.strip()
            if item and item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned


class ExplanationResponse(BaseModel):
    """Grounded explanation response (AI-assisted or deterministic fallback)."""

    dataset_id: UUID
    scope: ExplanationScope
    experiment_id: UUID | None = None
    is_ai_assisted: bool
    label: str
    model_name: str | None = None
    prompt_version: str
    narrative: str
    key_points: list[str]
    caveats: list[str]
    fallback_used: bool = False
    fallback_reason: str | None = None
    grounded_summary: dict[str, Any]
    generated_at: datetime


class ReportCreateRequest(BaseModel):
    """Payload to generate and persist a deterministic PDF analysis/experiment report."""

    dataset_id: UUID
    experiment_id: UUID | None = None
    title: str | None = Field(default=None, max_length=160)
    report_type: ReportType = "full"
    include_profile: bool = True
    include_eda: bool = True
    include_experiment: bool = True
    include_ai_summary: bool = True
    report_style: ReportStyle = "executive"
    custom_prompt: str | None = Field(default=None, max_length=500)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        """Trim title and collapse blank strings to None."""
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @field_validator("custom_prompt", mode="before")
    @classmethod
    def normalize_custom_prompt(cls, value: Any) -> Any:
        """Strip ASCII control chars, normalize whitespace, collapse blank strings to None."""
        if value is None:
            return None
        if not isinstance(value, str):
            return value
        normalized = re.sub(r"[\r\n\t]+", " ", value)
        normalized = re.sub(r"[\x00-\x1f\x7f]", "", normalized)
        normalized = normalized.strip()
        if not normalized:
            return None
        if len(normalized) > 500:
            raise ValueError("custom_prompt must be at most 500 characters.")
        return normalized


class ReportResponse(BaseModel):
    """Persisted report metadata record referencing the private PDF artifact."""

    id: UUID
    project_id: UUID
    dataset_id: UUID
    experiment_id: UUID | None = None
    owner_id: UUID
    title: str
    report_type: ReportType
    sections_json: dict[str, Any] = Field(default_factory=dict)
    storage_path: str
    content_type: str = "application/pdf"
    file_size_bytes: int = Field(ge=1)
    include_ai_summary: bool = False
    ai_model: str | None = None
    prompt_version: str | None = None
    created_at: datetime


class ReportListResponse(BaseModel):
    """Paginated list of user-owned generated reports."""

    items: list[ReportResponse]
    limit: int
    offset: int
    count: int


class ClusteringRunRequest(BaseModel):
    """Configuration payload to run on-demand MiniBatchKMeans + 2D SVD clustering."""

    preprocessing_config_id: UUID | None = None
    selected_features: list[str] | None = None
    n_clusters: int = Field(default=3, ge=2, le=8)
    auto_k: bool = False
    numeric_scaling: Literal["standard", "minmax", "robust"] = "standard"
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @field_validator("selected_features")
    @classmethod
    def normalize_selected_features(cls, value: list[str] | None) -> list[str] | None:
        """Trim and deduplicate selected feature column names while preserving order."""
        if value is None:
            return None
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            item = raw.strip()
            if item and item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned or None


class ClusterKScanItem(BaseModel):
    """Inertia and sampled silhouette metric recorded for one k during auto-k scan."""

    k: int
    inertia: float
    silhouette: float | None = None


class ClusterProfileItem(BaseModel):
    """Compact human-readable profile summary for a discovered cluster."""

    cluster_id: int
    label: str
    count: int
    percentage: float
    numeric_means: dict[str, float | None]
    categorical_modes: dict[str, str | None]


class ClusterPointItem(BaseModel):
    """Capped 2D TruncatedSVD scatter point labeled by assigned cluster."""

    x: float
    y: float
    cluster_id: int
    row_index: int


class ClusteringRunResponse(BaseModel):
    """Structured result for on-demand dataset clustering and 2D projection."""

    dataset_id: UUID
    n_clusters: int
    auto_k_used: bool
    k_scan: list[ClusterKScanItem]
    row_count: int
    sampled_for_scatter: bool
    scatter_point_count: int
    feature_count: int
    numeric_features: list[str]
    categorical_features: list[str]
    silhouette_score: float | None = None
    inertia: float
    explained_variance_ratio: list[float]
    clusters: list[ClusterProfileItem]
    points: list[ClusterPointItem]
    warnings: list[str]
    random_seed: int


class AnomalyRunRequest(BaseModel):
    """Configuration payload to run on-demand IsolationForest + 2D SVD anomaly detection."""

    preprocessing_config_id: UUID | None = None
    selected_features: list[str] | None = None
    contamination: Literal["auto"] | float = "auto"
    numeric_scaling: Literal["standard", "minmax", "robust"] = "robust"
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @field_validator("selected_features")
    @classmethod
    def normalize_selected_features(cls, value: list[str] | None) -> list[str] | None:
        """Trim and deduplicate selected feature column names while preserving order."""
        if value is None:
            return None
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            item = raw.strip()
            if item and item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned or None

    @field_validator("contamination", mode="before")
    @classmethod
    def validate_contamination(cls, value: Any) -> Literal["auto"] | float:
        """Accept 'auto' or finite float contamination strictly within [0.01, 0.25]."""
        if isinstance(value, bool):
            raise ValueError("contamination must be 'auto' or a float between 0.01 and 0.25.")
        if isinstance(value, str):
            trimmed = value.strip().lower()
            if trimmed == "auto":
                return "auto"
            raise ValueError("contamination string value must be 'auto'.")
        try:
            rate = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "contamination must be 'auto' or a float between 0.01 and 0.25."
            ) from exc
        if math.isnan(rate) or math.isinf(rate) or rate < 0.01 or rate > 0.25:
            raise ValueError("contamination must be between 0.01 and 0.25.")
        return rate


class AnomalyPointItem(BaseModel):
    """Capped 2D TruncatedSVD scatter point labeled by anomaly flag and score."""

    x: float
    y: float
    is_anomaly: bool
    anomaly_score: float
    row_index: int


class AnomalyFeatureDeviationItem(BaseModel):
    """Standardized anomaly-vs-inlier shift summary for a numeric feature."""

    feature: str
    anomaly_mean: float
    inlier_mean: float
    z_shift: float
    direction: Literal["higher", "lower"]


class AnomalyTopRowItem(BaseModel):
    """Flagged anomalous row ranked by score with compact cleaned feature values."""

    rank: int
    row_index: int
    anomaly_score: float
    values: dict[str, str | float | int | bool | None]


class AnomalyRunResponse(BaseModel):
    """Structured result for on-demand dataset anomaly detection and 2D projection."""

    dataset_id: UUID
    contamination: Literal["auto"] | float
    row_count: int
    anomaly_count: int
    anomaly_rate_pct: float
    score_threshold: float
    max_anomaly_score: float
    min_anomaly_score: float
    sampled_for_scatter: bool
    scatter_point_count: int
    feature_count: int
    numeric_features: list[str]
    categorical_features: list[str]
    display_columns: list[str]
    explained_variance_ratio: list[float]
    feature_deviations: list[AnomalyFeatureDeviationItem]
    top_anomalies: list[AnomalyTopRowItem]
    points: list[AnomalyPointItem]
    warnings: list[str]
    random_seed: int


DriftStatus = Literal["stable", "moderate", "significant"]


class DriftBinItem(BaseModel):
    """Aligned baseline vs. batch percentage bin for numeric or categorical comparisons."""

    label: str
    baseline_pct: float
    batch_pct: float


class FeatureDriftItem(BaseModel):
    """Per-feature drift metrics and chart distribution comparing batch vs. baseline."""

    feature: str
    kind: Literal["numeric", "categorical"]
    psi: float | None = None
    status: DriftStatus
    ks_stat: float | None = None
    ks_pvalue: float | None = None
    missing_rate_baseline: float
    missing_rate_batch: float
    missing_rate_delta: float
    baseline_mean: float | None = None
    batch_mean: float | None = None
    baseline_std: float | None = None
    batch_std: float | None = None
    unseen_count: int = 0
    unseen_row_pct: float = 0.0
    unseen_values: list[str] = Field(default_factory=list)
    bins: list[DriftBinItem] = Field(default_factory=list)


class PredictionDriftSummary(BaseModel):
    """Target baseline vs. batch prediction distribution shift summary."""

    task_type: TaskType
    target_column: str
    psi: float | None = None
    status: DriftStatus
    ks_stat: float | None = None
    ks_pvalue: float | None = None
    baseline_mean: float | None = None
    batch_mean: float | None = None
    baseline_std: float | None = None
    batch_std: float | None = None
    unseen_count: int = 0
    unseen_values: list[str] = Field(default_factory=list)
    bins: list[DriftBinItem] = Field(default_factory=list)


class DriftReportResponse(BaseModel):
    """Structured Data Drift & Batch Observability report for a scored CSV batch."""

    experiment_id: UUID
    dataset_id: UUID
    task_type: TaskType
    target_column: str
    overall_status: DriftStatus
    baseline_row_count: int
    batch_row_count: int
    baseline_sampled: bool
    features_evaluated: int
    drifted_features_count: int
    moderate_features_count: int
    unseen_category_features_count: int
    missing_spike_features_count: int
    prediction_drift: PredictionDriftSummary | None = None
    features: list[FeatureDriftItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


FairnessEvaluationScope = Literal["auto", "held_out", "full_dataset"]
FairnessEvaluatedOn = Literal["held_out", "full_dataset"]


class FairnessAuditRequest(BaseModel):
    """Configuration payload to run subgroup slicing & fairness audit on an experiment."""

    slice_column: str = Field(min_length=1, max_length=255)
    positive_label: str | None = None
    reference_group: str | None = None
    num_bins: int = Field(default=4, ge=2, le=6)
    evaluation_scope: FairnessEvaluationScope = "auto"

    @field_validator("slice_column")
    @classmethod
    def normalize_slice_column(cls, value: str) -> str:
        """Trim slice column name and reject blank strings."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("slice_column cannot be empty.")
        return trimmed

    @field_validator("positive_label", "reference_group", mode="before")
    @classmethod
    def normalize_optional_labels(cls, value: Any) -> str | None:
        """Trim optional labels and collapse blank strings to None."""
        if value is None:
            return None
        trimmed = str(value).strip()
        return trimmed or None


class FairnessSubgroupMetric(BaseModel):
    """Per-subgroup performance and disparity metrics for classification or regression."""

    group: str
    count: int
    low_sample: bool
    positive_rate: float | None = None
    actual_positive_rate: float | None = None
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    fpr: float | None = None
    f1: float | None = None
    mean_actual: float | None = None
    mean_predicted: float | None = None
    rmse: float | None = None
    mae: float | None = None
    mean_residual: float | None = None


class FairnessSummary(BaseModel):
    """Headline subgroup fairness disparities across primary (n >= 10) subgroups."""

    headline_group_count: int
    low_sample_excluded_count: int = 0
    demographic_parity_diff: float | None = None
    disparate_impact_ratio: float | None = None
    passes_four_fifths_rule: bool | None = None
    equal_opportunity_gap: float | None = None
    equalized_odds_gap: float | None = None
    worst_group_rmse: float | None = None
    best_group_rmse: float | None = None
    worst_group_rmse_ratio: float | None = None
    max_abs_mean_residual: float | None = None


class FairnessAuditResponse(BaseModel):
    """Structured subgroup slicing, fairness, and bias audit result."""

    experiment_id: UUID
    dataset_id: UUID
    task_type: TaskType
    target_column: str
    slice_column: str
    slice_kind: Literal["numeric_binned", "categorical"]
    evaluated_on: FairnessEvaluatedOn
    evaluated_rows: int
    reference_group: str
    positive_label: str | None = None
    available_classes: list[str] = Field(default_factory=list)
    scope_disclosure: str
    summary: FairnessSummary
    subgroups: list[FairnessSubgroupMetric]
    warnings: list[str] = Field(default_factory=list)
