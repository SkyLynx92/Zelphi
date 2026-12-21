"""Safe model-artifact loading, schema extraction, and single-row / batch inference."""

import io
import math
from collections.abc import Iterator
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from ml.conformal import build_batch_conformal_columns
from ml.preprocessing.pipeline import _prepare_feature_frame
from ml.training.explainability import extract_feature_importances

MAX_MODEL_ARTIFACT_BYTES = 50 * 1024 * 1024
MAX_BATCH_PREDICTION_ROWS = 5_000
DEFAULT_BATCH_CHUNK_SIZE = 1_000
_MAX_LOCAL_CONTRIBUTION_FEATURES = 40
_TOP_LOCAL_CONTRIBUTIONS = 8


class InferenceValidationError(Exception):
    """Domain validation error raised during artifact loading or inference."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def load_pipeline_from_bytes(
    artifact_bytes: bytes,
    max_bytes: int = MAX_MODEL_ARTIFACT_BYTES,
) -> Pipeline:
    """Validate artifact bounds, deserialize via joblib, and verify Pipeline structure."""
    if not artifact_bytes:
        raise InferenceValidationError("INVALID_ARTIFACT", "Model artifact is empty.")
    if len(artifact_bytes) > max_bytes:
        raise InferenceValidationError(
            "ARTIFACT_TOO_LARGE",
            f"Model artifact exceeds the {max_bytes // (1024 * 1024)} MB safety limit.",
        )

    try:
        loaded: Any = joblib.load(io.BytesIO(artifact_bytes))
    except Exception as exc:
        raise InferenceValidationError(
            "INVALID_ARTIFACT",
            "Model artifact could not be loaded as a valid scikit-learn pipeline.",
        ) from exc

    if not isinstance(loaded, Pipeline):
        raise InferenceValidationError(
            "INVALID_ARTIFACT",
            "Model artifact must be a fitted scikit-learn Pipeline.",
        )
    if "preprocessing" not in loaded.named_steps or "model" not in loaded.named_steps:
        raise InferenceValidationError(
            "INVALID_ARTIFACT",
            "Model pipeline is missing required preprocessing or estimator steps.",
        )
    return loaded


def _extract_feature_groups(
    pipeline: Pipeline,
) -> tuple[list[str], list[str], Any, Any]:
    prep_pipe = pipeline.named_steps.get("preprocessing")
    if not isinstance(prep_pipe, Pipeline) or "preprocessor" not in prep_pipe.named_steps:
        raise InferenceValidationError(
            "INVALID_ARTIFACT",
            "Model pipeline preprocessing step is missing its ColumnTransformer.",
        )

    col_transformer = prep_pipe.named_steps["preprocessor"]
    if not isinstance(col_transformer, ColumnTransformer) or not hasattr(
        col_transformer, "transformers_"
    ):
        raise InferenceValidationError(
            "INVALID_ARTIFACT",
            "Model ColumnTransformer is not fitted.",
        )

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    numeric_transformer: Any = None
    categorical_transformer: Any = None

    for name, transformer, cols in col_transformer.transformers_:
        if cols == "drop" or transformer == "drop":
            continue
        col_list = [str(c) for c in cols] if isinstance(cols, (list, tuple)) else []
        if name == "numeric":
            numeric_features = col_list
            numeric_transformer = transformer
        elif name == "categorical":
            categorical_features = col_list
            categorical_transformer = transformer

    if not numeric_features and not categorical_features:
        raise InferenceValidationError(
            "INVALID_ARTIFACT",
            "No input features were found inside the trained pipeline.",
        )

    return numeric_features, categorical_features, numeric_transformer, categorical_transformer


def extract_feature_groups(pipeline: Pipeline) -> tuple[list[str], list[str]]:
    """Extract ordered numeric and categorical feature names from a fitted Pipeline."""
    numeric_features, categorical_features, _, _ = _extract_feature_groups(pipeline)
    return numeric_features, categorical_features


def _to_native_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, 6)


def _to_native_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def extract_inference_schema(pipeline: Pipeline) -> dict[str, Any]:
    """Extract ordered feature schemas, defaults, categorical options, and target classes."""
    numeric_features, categorical_features, num_trans, cat_trans = _extract_feature_groups(pipeline)
    features: list[dict[str, Any]] = []

    num_stats: Any = None
    if isinstance(num_trans, Pipeline) and "imputer" in num_trans.named_steps:
        num_stats = getattr(num_trans.named_steps["imputer"], "statistics_", None)

    for idx, col_name in enumerate(numeric_features):
        default_val: float | None = None
        if num_stats is not None and idx < len(num_stats):
            default_val = _to_native_float(num_stats[idx])
        features.append(
            {
                "name": col_name,
                "kind": "numeric",
                "default_value": default_val,
                "options": None,
            }
        )

    cat_stats: Any = None
    cat_categories: Any = None
    cat_infrequent: Any = None
    if isinstance(cat_trans, Pipeline):
        if "imputer" in cat_trans.named_steps:
            cat_stats = getattr(cat_trans.named_steps["imputer"], "statistics_", None)
        if "encoder" in cat_trans.named_steps:
            encoder = cat_trans.named_steps["encoder"]
            cat_categories = getattr(encoder, "categories_", None)
            cat_infrequent = getattr(encoder, "infrequent_categories_", None)

    for idx, col_name in enumerate(categorical_features):
        default_str: str | None = None
        if cat_stats is not None and idx < len(cat_stats):
            default_str = _to_native_str(cat_stats[idx])

        options: list[str] | None = None
        if cat_categories is not None and idx < len(cat_categories):
            raw_opts = [
                str(c)
                for c in cat_categories[idx]
                if c is not None and not pd.isna(c) and str(c) != "infrequent_sklearn"
            ]
            infreq_set: set[str] = set()
            if (
                cat_infrequent is not None
                and idx < len(cat_infrequent)
                and cat_infrequent[idx] is not None
            ):
                infreq_set = {
                    str(c) for c in cat_infrequent[idx] if c is not None and not pd.isna(c)
                }

            if infreq_set:
                frequent_opts = [opt for opt in raw_opts if opt not in infreq_set]
                options = frequent_opts if frequent_opts else raw_opts[:25]
            else:
                options = raw_opts[:25] if len(raw_opts) > 25 else raw_opts

            if options and (default_str is None or default_str not in options):
                default_str = options[0]

        features.append(
            {
                "name": col_name,
                "kind": "categorical",
                "default_value": default_str,
                "options": options,
            }
        )

    raw_classes = getattr(pipeline, "classes_", None)
    classes = [str(c) for c in raw_classes] if raw_classes is not None else None
    feature_importances, feature_importance_method = extract_feature_importances(pipeline)
    return {
        "features": features,
        "classes": classes,
        "feature_importances": feature_importances,
        "feature_importance_method": feature_importance_method,
    }


def _normalize_single_input_value(col_name: str, raw_value: Any, *, is_numeric: bool) -> Any:
    if raw_value is None:
        return np.nan
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return np.nan
        if is_numeric:
            try:
                num = float(stripped)
            except ValueError as exc:
                raise InferenceValidationError(
                    "INVALID_INPUT",
                    f"Feature '{col_name}' expects a numeric value.",
                ) from exc
            if not math.isfinite(num):
                raise InferenceValidationError(
                    "INVALID_INPUT",
                    f"Feature '{col_name}' must be a finite number.",
                )
            return num
        return stripped
    if is_numeric:
        if isinstance(raw_value, bool):
            raise InferenceValidationError(
                "INVALID_INPUT",
                f"Feature '{col_name}' expects a numeric value.",
            )
        try:
            num = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise InferenceValidationError(
                "INVALID_INPUT",
                f"Feature '{col_name}' expects a numeric value.",
            ) from exc
        if not math.isfinite(num):
            raise InferenceValidationError(
                "INVALID_INPUT",
                f"Feature '{col_name}' must be a finite number.",
            )
        return num
    return str(raw_value)


def _extract_defaults_map(pipeline: Pipeline) -> dict[str, float | str | None]:
    numeric_features, categorical_features, num_trans, cat_trans = _extract_feature_groups(pipeline)
    defaults: dict[str, float | str | None] = {}

    num_stats: Any = None
    if isinstance(num_trans, Pipeline) and "imputer" in num_trans.named_steps:
        num_stats = getattr(num_trans.named_steps["imputer"], "statistics_", None)
    for idx, col_name in enumerate(numeric_features):
        defaults[col_name] = (
            _to_native_float(num_stats[idx])
            if num_stats is not None and idx < len(num_stats)
            else None
        )

    cat_stats: Any = None
    if isinstance(cat_trans, Pipeline) and "imputer" in cat_trans.named_steps:
        cat_stats = getattr(cat_trans.named_steps["imputer"], "statistics_", None)
    for idx, col_name in enumerate(categorical_features):
        defaults[col_name] = (
            _to_native_str(cat_stats[idx])
            if cat_stats is not None and idx < len(cat_stats)
            else None
        )

    return defaults


def _format_display_value(raw_value: Any, *, is_numeric: bool) -> float | str | None:
    if raw_value is None or pd.isna(raw_value):
        return None
    if is_numeric:
        return _to_native_float(raw_value)
    return str(raw_value)


def _compute_contributions_from_scores(
    scores: np.ndarray[Any, Any],
    target_features: list[str],
    row_values: dict[str, Any],
    defaults_by_feature: dict[str, float | str | None],
    numeric_set: set[str],
) -> list[dict[str, Any]]:
    if scores.size < 1 + len(target_features):
        return []
    actual_score = float(scores[0])
    if not math.isfinite(actual_score):
        return []

    contributions: list[dict[str, Any]] = []
    for idx, feat in enumerate(target_features):
        baseline_score = float(scores[idx + 1])
        if not math.isfinite(baseline_score):
            continue
        impact = round(float(actual_score - baseline_score), 6)
        if not math.isfinite(impact) or abs(impact) <= 1e-6:
            continue
        direction = "positive" if impact > 0 else "negative"
        contributions.append(
            {
                "feature": feat,
                "value": _format_display_value(
                    row_values.get(feat),
                    is_numeric=feat in numeric_set,
                ),
                "baseline_value": defaults_by_feature.get(feat),
                "impact": impact,
                "direction": direction,
            }
        )

    contributions.sort(key=lambda item: (-abs(float(item["impact"])), str(item["feature"])))
    return contributions[:_TOP_LOCAL_CONTRIBUTIONS]


def _build_perturbation_frame(
    row_values: dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
    target_features: list[str],
) -> pd.DataFrame:
    batch_rows: list[dict[str, Any]] = [row_values]
    for feat in target_features:
        perturbed = dict(row_values)
        perturbed[feat] = np.nan
        batch_rows.append(perturbed)
    return _prepare_feature_frame(pd.DataFrame(batch_rows), numeric_features, categorical_features)


def run_single_prediction(
    pipeline: Pipeline,
    task_type: str,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """Run a single-row prediction using exact training preprocessing parity."""
    numeric_features, categorical_features, _, _ = _extract_feature_groups(pipeline)
    expected_features = [*numeric_features, *categorical_features]
    expected_set = set(expected_features)
    numeric_set = set(numeric_features)

    warnings: list[str] = []
    extra_keys = sorted(str(k) for k in inputs if k not in expected_set)
    if extra_keys:
        warnings.append(f"Ignored unknown input field(s): {', '.join(extra_keys)}.")

    row_values: dict[str, Any] = {}
    for col in numeric_features:
        row_values[col] = _normalize_single_input_value(col, inputs.get(col), is_numeric=True)
    for col in categorical_features:
        row_values[col] = _normalize_single_input_value(col, inputs.get(col), is_numeric=False)

    defaults_by_feature = _extract_defaults_map(pipeline)
    target_features = expected_features[:_MAX_LOCAL_CONTRIBUTION_FEATURES]
    x_input = _prepare_feature_frame(
        pd.DataFrame([row_values]),
        numeric_features,
        categorical_features,
    )

    try:
        preds = pipeline.predict(x_input)
    except Exception as exc:
        raise InferenceValidationError(
            "PREDICTION_FAILED",
            "Model prediction failed for the provided input values.",
        ) from exc

    if task_type == "classification":
        predicted_value: str | float = str(preds[0])
        probabilities: list[dict[str, Any]] | None = None
        contributions: list[dict[str, Any]] = []
        if hasattr(pipeline, "predict_proba"):
            raw_classes = getattr(pipeline, "classes_", None)
            x_batch = _build_perturbation_frame(
                row_values,
                numeric_features,
                categorical_features,
                target_features,
            )
            try:
                proba_batch = np.asarray(pipeline.predict_proba(x_batch), dtype=float)
            except Exception:
                proba_batch = np.asarray(pipeline.predict_proba(x_input), dtype=float)

            if raw_classes is not None and len(proba_batch) > 0:
                proba_row = proba_batch[0]
                probabilities = sorted(
                    [
                        {"label": str(label), "probability": round(float(prob), 6)}
                        for label, prob in zip(raw_classes, proba_row, strict=True)
                    ],
                    key=lambda item: float(item["probability"]),
                    reverse=True,
                )
                class_strs = [str(label) for label in raw_classes]
                if predicted_value in class_strs and len(proba_batch) == 1 + len(target_features):
                    pred_idx = class_strs.index(predicted_value)
                    contributions = _compute_contributions_from_scores(
                        proba_batch[:, pred_idx],
                        target_features,
                        row_values,
                        defaults_by_feature,
                        numeric_set,
                    )
        return {
            "predicted_value": predicted_value,
            "probabilities": probabilities,
            "contributions": contributions,
            "warnings": warnings,
        }

    reg_value = _to_native_float(preds[0])
    if reg_value is None:
        raise InferenceValidationError(
            "PREDICTION_FAILED",
            "Model returned a non-finite regression prediction.",
        )

    reg_contributions: list[dict[str, Any]] = []
    if target_features:
        x_batch = _build_perturbation_frame(
            row_values,
            numeric_features,
            categorical_features,
            target_features,
        )
        try:
            reg_scores = np.asarray(pipeline.predict(x_batch), dtype=float).ravel()
            reg_contributions = _compute_contributions_from_scores(
                reg_scores,
                target_features,
                row_values,
                defaults_by_feature,
                numeric_set,
            )
        except Exception:
            reg_contributions = []

    return {
        "predicted_value": reg_value,
        "probabilities": None,
        "contributions": reg_contributions,
        "warnings": warnings,
    }


def validate_batch_dataframe(
    pipeline: Pipeline,
    df: pd.DataFrame,
    *,
    max_rows: int = MAX_BATCH_PREDICTION_ROWS,
) -> pd.DataFrame:
    """Validate batch CSV rows/columns against expected pipeline features before scoring."""
    numeric_features, categorical_features, _, _ = _extract_feature_groups(pipeline)
    if len(df) == 0:
        raise InferenceValidationError(
            "EMPTY_BATCH",
            "Uploaded CSV contains no data rows to score.",
        )
    if len(df) > max_rows:
        raise InferenceValidationError(
            "BATCH_TOO_LARGE",
            f"Batch CSV exceeds the maximum limit of {max_rows:,} rows.",
        )

    normalized = df.copy(deep=False)
    normalized.columns = [str(col).strip() for col in normalized.columns]
    expected_set = {*numeric_features, *categorical_features}
    if not any(col in expected_set for col in normalized.columns):
        raise InferenceValidationError(
            "MISSING_FEATURES",
            "Uploaded CSV does not contain any expected model feature columns.",
        )
    return normalized


def iter_batch_prediction_csv_chunks(
    pipeline: Pipeline,
    task_type: str,
    df: pd.DataFrame,
    *,
    target_column: str,
    chunk_size: int = DEFAULT_BATCH_CHUNK_SIZE,
    conformal_config: dict[str, Any] | None = None,
    confidence_level: float = 0.9,
) -> Iterator[str]:
    """Score a validated DataFrame in bounded chunks and yield CSV text slices."""
    numeric_features, categorical_features, _, _ = _extract_feature_groups(pipeline)
    expected_cols = [*numeric_features, *categorical_features]
    pred_col = f"predicted_{target_column}"
    step = max(1, chunk_size)
    raw_classes = getattr(pipeline, "classes_", None)
    pipe_classes = [str(c) for c in raw_classes] if raw_classes is not None else None

    for start in range(0, len(df), step):
        orig_chunk = df.iloc[start : start + step].copy()
        aligned_data = {
            col: (
                orig_chunk[col]
                if col in orig_chunk.columns
                else pd.Series(np.nan, index=orig_chunk.index)
            )
            for col in expected_cols
        }
        aligned_df = pd.DataFrame(aligned_data, index=orig_chunk.index)
        x_chunk = _prepare_feature_frame(aligned_df, numeric_features, categorical_features)

        try:
            preds = pipeline.predict(x_chunk)
        except Exception as exc:
            raise InferenceValidationError(
                "PREDICTION_FAILED",
                "Model batch prediction failed for rows in the uploaded CSV.",
            ) from exc

        if task_type == "classification":
            orig_chunk[pred_col] = [str(val) for val in preds]
            proba: np.ndarray[Any, Any] | None = None
            if hasattr(pipeline, "predict_proba"):
                proba = np.asarray(pipeline.predict_proba(x_chunk), dtype=float)
                if proba.ndim == 2 and proba.shape[0] == len(orig_chunk) and proba.shape[1] > 0:
                    orig_chunk["prediction_confidence"] = np.round(np.max(proba, axis=1), 6)
            if conformal_config is not None:
                extra_cols = build_batch_conformal_columns(
                    conformal_config,
                    task_type="classification",
                    confidence_level=confidence_level,
                    preds=np.asarray(preds),
                    proba=proba,
                    classes=pipe_classes,
                )
                for col_name, col_vals in extra_cols.items():
                    orig_chunk[col_name] = col_vals
        else:
            orig_chunk[pred_col] = np.round(np.asarray(preds, dtype=float), 6)
            if conformal_config is not None:
                extra_cols = build_batch_conformal_columns(
                    conformal_config,
                    task_type="regression",
                    confidence_level=confidence_level,
                    preds=np.asarray(preds),
                )
                for col_name, col_vals in extra_cols.items():
                    orig_chunk[col_name] = col_vals

        yield orig_chunk.to_csv(index=False, header=(start == 0))


def predict_batch_values(
    pipeline: Pipeline,
    task_type: str,
    df: pd.DataFrame,
    *,
    chunk_size: int = DEFAULT_BATCH_CHUNK_SIZE,
) -> np.ndarray[Any, Any]:
    """Score a validated DataFrame in bounded chunks and return a 1D predictions array."""
    numeric_features, categorical_features, _, _ = _extract_feature_groups(pipeline)
    expected_cols = [*numeric_features, *categorical_features]
    step = max(1, chunk_size)
    parts: list[np.ndarray[Any, Any]] = []

    for start in range(0, len(df), step):
        orig_chunk = df.iloc[start : start + step]
        aligned_data = {
            col: (
                orig_chunk[col]
                if col in orig_chunk.columns
                else pd.Series(np.nan, index=orig_chunk.index)
            )
            for col in expected_cols
        }
        aligned_df = pd.DataFrame(aligned_data, index=orig_chunk.index)
        x_chunk = _prepare_feature_frame(aligned_df, numeric_features, categorical_features)

        try:
            preds = pipeline.predict(x_chunk)
        except Exception as exc:
            raise InferenceValidationError(
                "PREDICTION_FAILED",
                "Model batch prediction failed for rows in the uploaded CSV.",
            ) from exc

        if task_type == "classification":
            parts.append(np.asarray([str(val) for val in preds], dtype=object))
        else:
            parts.append(np.asarray(preds, dtype=np.float32))

    if not parts:
        return np.empty(0, dtype=object if task_type == "classification" else np.float32)
    return np.concatenate(parts)
