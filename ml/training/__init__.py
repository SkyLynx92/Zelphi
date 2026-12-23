"""Zelphi Milestone 5 supervised ML training & target inspection engine."""

from ml.training.config import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
    SplitStrategy,
    TaskType,
    TrainingConfig,
)
from ml.training.diagnostics import (
    build_binary_calibration,
    build_binary_threshold_curve,
    build_feature_bounds,
    build_top_errors,
)
from ml.training.explainability import (
    compute_held_out_permutation_importance,
    derive_positive_importances_from_permutation,
    extract_feature_importances,
)
from ml.training.inference import (
    MAX_BATCH_PREDICTION_ROWS,
    MAX_MODEL_ARTIFACT_BYTES,
    InferenceValidationError,
    build_raw_inference_schema_features,
    extract_feature_groups,
    extract_inference_schema,
    iter_batch_prediction_csv_chunks,
    load_pipeline_from_bytes,
    predict_batch_values,
    prepare_raw_inference_frame,
    run_single_prediction,
    validate_batch_dataframe,
)
from ml.training.trainer import (
    TrainingValidationError,
    inspect_target_column,
    train_and_evaluate,
)

__all__ = [
    "CLASSIFICATION_MODELS",
    "InferenceValidationError",
    "MAX_BATCH_PREDICTION_ROWS",
    "MAX_MODEL_ARTIFACT_BYTES",
    "REGRESSION_MODELS",
    "SplitStrategy",
    "TaskType",
    "TrainingConfig",
    "TrainingValidationError",
    "build_binary_calibration",
    "build_binary_threshold_curve",
    "build_feature_bounds",
    "build_raw_inference_schema_features",
    "build_top_errors",
    "compute_held_out_permutation_importance",
    "derive_positive_importances_from_permutation",
    "extract_feature_groups",
    "extract_feature_importances",
    "extract_inference_schema",
    "inspect_target_column",
    "iter_batch_prediction_csv_chunks",
    "load_pipeline_from_bytes",
    "predict_batch_values",
    "prepare_raw_inference_frame",
    "run_single_prediction",
    "train_and_evaluate",
    "validate_batch_dataframe",
]
