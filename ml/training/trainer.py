"""Leak-free scikit-learn supervised ML training and target inspection engine."""

import gc
import io
import math
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge, SGDClassifier
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from ml.conformal import build_classification_conformal, build_regression_conformal
from ml.datasets.io import infer_schema
from ml.evaluation.metrics import evaluate_classification, evaluate_regression
from ml.preprocessing.pipeline import (
    PreprocessingValidationError,
    _compute_train_iqr_bounds,
    _prepare_feature_frame,
    apply_stateless_row_cleaning,
    build_preprocessing_pipeline,
    resolve_feature_groups,
)
from ml.preprocessing.transformers import Float32Transformer
from ml.training.config import TaskType, TrainingConfig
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


class TrainingValidationError(Exception):
    """Domain validation error surfaced with safe code and message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _safe_float(value: Any, *, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, digits)


def _display_model_name(model_name: str) -> str:
    labels = {
        "dummy_classifier": "Dummy Baseline (Most Frequent)",
        "logistic_regression": "Logistic Regression",
        "random_forest_classifier": "Random Forest Classifier",
        "hist_gradient_boosting_classifier": "HistGradientBoosting Classifier",
        "extra_trees_classifier": "Extra Trees Classifier",
        "sgd_classifier": "SGD Classifier",
        "dummy_regressor": "Dummy Baseline (Mean)",
        "ridge_regression": "Ridge Regression",
        "random_forest_regressor": "Random Forest Regressor",
        "hist_gradient_boosting_regressor": "HistGradientBoosting Regressor",
        "extra_trees_regressor": "Extra Trees Regressor",
        "elastic_net": "ElasticNet Regression",
    }
    return labels.get(model_name, model_name)


def _build_estimator(model_name: str, random_seed: int) -> Any:
    if model_name == "dummy_classifier":
        return DummyClassifier(strategy="most_frequent", random_state=random_seed)
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=300, random_state=random_seed)
    if model_name == "random_forest_classifier":
        return RandomForestClassifier(
            n_estimators=40,
            max_depth=12,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_seed,
            n_jobs=1,
        )
    if model_name == "hist_gradient_boosting_classifier":
        return HistGradientBoostingClassifier(
            max_iter=60,
            max_depth=8,
            max_bins=128,
            random_state=random_seed,
        )
    if model_name == "extra_trees_classifier":
        return ExtraTreesClassifier(
            n_estimators=40,
            max_depth=12,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_seed,
            n_jobs=1,
        )
    if model_name == "sgd_classifier":
        return SGDClassifier(
            loss="log_loss",
            penalty="l2",
            max_iter=1000,
            tol=1e-3,
            random_state=random_seed,
        )
    if model_name == "dummy_regressor":
        return DummyRegressor(strategy="mean")
    if model_name == "ridge_regression":
        return Ridge(max_iter=300, random_state=random_seed)
    if model_name == "random_forest_regressor":
        return RandomForestRegressor(
            n_estimators=40,
            max_depth=12,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_seed,
            n_jobs=1,
        )
    if model_name == "hist_gradient_boosting_regressor":
        return HistGradientBoostingRegressor(
            max_iter=60,
            max_depth=8,
            max_bins=128,
            random_state=random_seed,
        )
    if model_name == "extra_trees_regressor":
        return ExtraTreesRegressor(
            n_estimators=40,
            max_depth=12,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_seed,
            n_jobs=1,
        )
    if model_name == "elastic_net":
        return ElasticNet(
            alpha=0.1,
            l1_ratio=0.5,
            max_iter=500,
            random_state=random_seed,
        )
    raise TrainingValidationError("UNSUPPORTED_MODEL", f"Unsupported model: {model_name}.")


MAX_CV_ROWS = 5_000


def _model_rank_key(
    task_type: TaskType,
    metrics: dict[str, Any],
    is_baseline: bool,
) -> tuple[Any, ...]:
    if task_type == "classification":
        return (
            float(metrics.get("f1_weighted") or -1.0),
            float(metrics.get("accuracy") or -1.0),
            not is_baseline,
        )
    rmse_val = metrics.get("rmse")
    mae_val = metrics.get("mae")
    return (
        -(float(rmse_val) if rmse_val is not None else 1e18),
        -(float(mae_val) if mae_val is not None else 1e18),
    )


def _prepare_cv_context(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    config: TrainingConfig,
    warnings: list[str],
) -> tuple[pd.DataFrame, pd.Series, KFold | StratifiedKFold, str] | None:
    """Prepare memory-bounded, leakage-free CV splits strictly from the training fold."""
    if config.cv_folds is None:
        return None

    cv_folds = int(config.cv_folds)
    if len(x_train) < cv_folds:
        warnings.append(
            f"Cross-validation skipped because the training split has only {len(x_train)} row(s), "
            f"fewer than the requested {cv_folds} folds."
        )
        return None

    if len(x_train) > MAX_CV_ROWS:
        use_stratified_sample = False
        if config.task_type == "classification":
            counts = y_train.value_counts()
            n_classes = int(len(counts))
            min_class = int(counts.min()) if not counts.empty else 0
            remainder = len(x_train) - MAX_CV_ROWS
            use_stratified_sample = (
                min_class >= 2 and remainder >= n_classes and n_classes <= MAX_CV_ROWS
            )

        if use_stratified_sample:
            x_cv, _, y_cv, _ = train_test_split(
                x_train,
                y_train,
                train_size=MAX_CV_ROWS,
                random_state=config.random_seed,
                stratify=y_train,
            )
        else:
            sample_idx = x_train.sample(n=MAX_CV_ROWS, random_state=config.random_seed).index
            x_cv = x_train.loc[sample_idx]
            y_cv = y_train.loc[sample_idx]

        warnings.append(
            f"Cross-validation subsampled training rows to {MAX_CV_ROWS:,} "
            f"(seed={config.random_seed}) to stay within memory limits."
        )
    else:
        x_cv = x_train
        y_cv = y_train

    if config.task_type == "classification":
        counts = y_cv.value_counts()
        min_class_count = int(counts.min()) if not counts.empty else 0
        if min_class_count >= cv_folds:
            splitter: KFold | StratifiedKFold = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=config.random_seed,
            )
        else:
            splitter = KFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=config.random_seed,
            )
            warnings.append(
                f"StratifiedKFold fell back to standard KFold because the smallest class in the "
                f"training split has {min_class_count} sample(s) (fewer than {cv_folds} folds)."
            )
        return x_cv, y_cv, splitter, "f1_weighted"

    splitter = KFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=config.random_seed,
    )
    return x_cv, y_cv, splitter, "neg_root_mean_squared_error"


def _compute_candidate_cv_scores(
    model_name: str,
    numeric_features: list[str],
    categorical_features: list[str],
    config: TrainingConfig,
    cv_context: tuple[pd.DataFrame, pd.Series, KFold | StratifiedKFold, str],
    warnings: list[str],
) -> tuple[float | None, float | None]:
    """Run sequential single-threaded CV with an unfitted pipeline so folds remain leak-free."""
    x_cv, y_cv, splitter, scoring = cv_context
    prep_pipe = build_preprocessing_pipeline(
        numeric_features,
        categorical_features,
        config.preprocessing,
    )
    estimator = _build_estimator(model_name, config.random_seed)
    needs_dense = model_name in (
        "hist_gradient_boosting_classifier",
        "hist_gradient_boosting_regressor",
    )
    cv_pipe = Pipeline(
        steps=[
            ("preprocessing", prep_pipe),
            ("cast", Float32Transformer(to_dense=needs_dense)),
            ("model", estimator),
        ]
    )
    try:
        scores = cross_val_score(
            cv_pipe,
            x_cv,
            y_cv,
            cv=splitter,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        if scoring == "neg_root_mean_squared_error":
            scores = -scores
        if len(scores) == 0 or not bool(np.all(np.isfinite(scores))):
            warnings.append(
                f"Cross-validation for '{_display_model_name(model_name)}' "
                "produced non-finite scores."
            )
            return None, None
        return (
            _safe_float(float(np.mean(scores)), digits=6),
            _safe_float(float(np.std(scores)), digits=6),
        )
    except Exception:
        warnings.append(
            f"Cross-validation failed for '{_display_model_name(model_name)}' and was omitted."
        )
        return None, None
    finally:
        del cv_pipe


def inspect_target_column(
    df: pd.DataFrame,
    target_column: str,
    schema_columns: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate candidate target, suggest task type, and detect leakage/imbalance risks."""
    working = df.copy(deep=True)
    working.columns = [str(col) for col in working.columns]
    if target_column not in working.columns:
        raise TrainingValidationError(
            "TARGET_NOT_FOUND",
            f"Target column '{target_column}' was not found in this dataset.",
        )

    inferred = infer_schema(working)
    type_map: dict[str, str] = {
        str(col["name"]): str(col["effective_type"]) for col in inferred["columns"]
    }
    if schema_columns:
        for item in schema_columns:
            if isinstance(item, dict) and "name" in item and "effective_type" in item:
                col_name = str(item["name"])
                if col_name in type_map:
                    type_map[col_name] = str(item["effective_type"])

    target_type = type_map.get(target_column, "categorical")
    series = working[target_column]
    non_null = series.dropna()
    null_count = int(series.isna().sum())
    non_null_count = int(len(non_null))
    unique_count = int(non_null.nunique())

    if target_type == "datetime":
        raise TrainingValidationError(
            "INVALID_TARGET",
            f"Column '{target_column}' has datetime type and cannot be used directly as target.",
        )
    if non_null_count < 10:
        raise TrainingValidationError(
            "INVALID_TARGET",
            (
                f"Target '{target_column}' has only {non_null_count} non-null values "
                "(minimum 10 required)."
            ),
        )
    if unique_count < 2:
        raise TrainingValidationError(
            "INVALID_TARGET",
            f"Target '{target_column}' has fewer than 2 distinct non-null values.",
        )
    if target_type in ("categorical", "text") and unique_count == non_null_count:
        raise TrainingValidationError(
            "INVALID_TARGET",
            f"Target '{target_column}' has all unique values and looks like an identifier column.",
        )

    suggested_task: TaskType
    rationale: str
    if target_type in ("categorical", "boolean", "text"):
        if unique_count > 50:
            raise TrainingValidationError(
                "INVALID_TARGET",
                f"Categorical target '{target_column}' has {unique_count} classes (limit 50).",
            )
        suggested_task = "classification"
        rationale = (
            f"Suggested classification because '{target_column}' is {target_type} with "
            f"{unique_count} distinct classes."
        )
    else:
        num_vals = pd.to_numeric(non_null, errors="coerce").dropna()
        is_discrete_int = bool(
            not num_vals.empty and np.all(np.isclose(num_vals.to_numpy(), np.round(num_vals)))
        )
        if (
            is_discrete_int
            and unique_count <= 15
            and (unique_count / max(non_null_count, 1)) <= 0.25
        ):
            suggested_task = "classification"
            rationale = (
                f"Suggested classification because discrete numeric column '{target_column}' has "
                f"only {unique_count} distinct values (confirm regression if ordinal/continuous)."
            )
        else:
            suggested_task = "regression"
            rationale = (
                f"Suggested regression because numeric column '{target_column}' has "
                f"{unique_count} distinct values."
            )

    counts = non_null.map(str).value_counts()
    class_distribution = [
        {
            "label": str(label),
            "count": int(cnt),
            "ratio": round(float(cnt) / non_null_count, 4),
        }
        for label, cnt in counts.head(25).items()
    ]

    imbalance_warning: str | None = None
    if suggested_task == "classification" and not counts.empty:
        max_cnt = int(counts.iloc[0])
        min_cnt = int(counts.iloc[-1])
        if min_cnt > 0 and (max_cnt / min_cnt >= 3.0 or (min_cnt / non_null_count) < 0.15):
            imbalance_warning = (
                f"Class imbalance detected (largest class {max_cnt}, smallest class {min_cnt}). "
                "Prefer macro/weighted F1 and confusion matrices over accuracy alone."
            )

    numeric_summary: dict[str, float | None] | None = None
    target_num = pd.to_numeric(series, errors="coerce")
    if target_type == "numeric" and int(target_num.notna().sum()) >= 2:
        clean_num = target_num.dropna()
        numeric_summary = {
            "min": _safe_float(clean_num.min()),
            "max": _safe_float(clean_num.max()),
            "mean": _safe_float(clean_num.mean()),
            "median": _safe_float(clean_num.median()),
            "std": _safe_float(clean_num.std(ddof=1)),
        }

    leakage_warnings: list[str] = []
    target_str = series.astype(str)
    for col in working.columns:
        if col == target_column:
            continue
        col_type = type_map.get(col, "categorical")
        if col_type == "datetime":
            leakage_warnings.append(
                f"Column '{col}' is datetime; time-dependent data needs chronological validation."
            )
            continue
        if col_type == "numeric" and target_type == "numeric":
            col_num = pd.to_numeric(working[col], errors="coerce")
            pair = pd.DataFrame({"x": col_num, "y": target_num}).dropna()
            if len(pair) >= 5 and float(pair["x"].std()) > 0 and float(pair["y"].std()) > 0:
                corr = float(pair["x"].corr(pair["y"]))
                if not math.isnan(corr) and abs(corr) >= 0.99:
                    leakage_warnings.append(
                        f"Potential leakage: feature '{col}' has r={round(corr, 4)} "
                        f"with '{target_column}'."
                    )
        else:
            col_str = working[col].astype(str)
            valid_pair = series.notna() & working[col].notna()
            if int(valid_pair.sum()) >= 5:
                same_ratio = float((col_str[valid_pair] == target_str[valid_pair]).mean())
                if same_ratio >= 0.98:
                    pct = round(same_ratio * 100, 1)
                    leakage_warnings.append(
                        f"Potential leakage: feature '{col}' matches target '{target_column}' "
                        f"on {pct}% of rows."
                    )

    from ml.forecasting import detect_time_candidates

    time_candidates, recommended_time_column = detect_time_candidates(
        working, target_column, type_map
    )

    return {
        "target_column": target_column,
        "inferred_target_type": target_type,
        "suggested_task": suggested_task,
        "rationale": rationale,
        "row_count": int(len(working)),
        "non_null_count": non_null_count,
        "null_count": null_count,
        "unique_count": unique_count,
        "class_distribution": class_distribution,
        "numeric_summary": numeric_summary,
        "imbalance_warning": imbalance_warning,
        "leakage_warnings": leakage_warnings,
        "time_candidates": time_candidates,
        "recommended_time_column": recommended_time_column,
    }


def train_and_evaluate(
    df: pd.DataFrame,
    config: TrainingConfig,
    *,
    schema_columns: list[dict[str, Any]] | None = None,
    max_training_rows: int | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Train baseline and selected models using Milestone 4 preprocessing and held-out split."""
    if config.split_strategy == "chronological":
        from ml.forecasting import train_chronological_forecast

        return train_chronological_forecast(
            df,
            config,
            schema_columns=schema_columns,
            max_training_rows=max_training_rows,
        )

    working = df.copy(deep=True)
    working.columns = [str(col) for col in working.columns]

    if config.target_column not in working.columns:
        raise TrainingValidationError(
            "TARGET_NOT_FOUND",
            f"Target column '{config.target_column}' was not found in this dataset.",
        )

    try:
        cleaned_df, clean_stats = apply_stateless_row_cleaning(working, config.preprocessing)
    except PreprocessingValidationError as exc:
        raise TrainingValidationError(exc.code, exc.message) from exc

    # Supervised training cannot fit or evaluate on missing target rows.
    before_target_drop = len(cleaned_df)
    cleaned_df = cleaned_df.loc[cleaned_df[config.target_column].notna()].reset_index(drop=True)
    target_nulls_dropped = int(before_target_drop - len(cleaned_df))

    if len(cleaned_df) < 10:
        raise TrainingValidationError(
            "INSUFFICIENT_ROWS",
            "At least 10 rows with non-null targets must remain after cleaning to train models.",
        )

    training_sampled = False
    sampling_warning: str | None = None
    if max_training_rows is not None and len(cleaned_df) > max_training_rows:
        original_rows = int(len(cleaned_df))
        cleaned_df = cleaned_df.sample(
            n=max_training_rows, random_state=config.random_seed
        ).reset_index(drop=True)
        training_sampled = True
        sampling_warning = (
            f"Deterministically sampled {max_training_rows:,} of {original_rows:,} rows "
            f"(seed={config.random_seed}) to keep training within memory limits."
        )

    try:
        numeric_features, categorical_features, warnings = resolve_feature_groups(
            cleaned_df,
            config.preprocessing,
            schema_columns=schema_columns,
        )
    except PreprocessingValidationError as exc:
        raise TrainingValidationError(exc.code, exc.message) from exc

    if sampling_warning is not None:
        warnings.append(sampling_warning)

    if target_nulls_dropped > 0:
        warnings.append(
            f"Dropped {target_nulls_dropped} row(s) with missing target values before splitting."
        )

    if categorical_features and config.preprocessing.categorical_encoding == "none":
        raise TrainingValidationError(
            "INVALID_PREPROCESSING",
            "Categorical features require onehot or ordinal encoding before model training.",
        )

    y_raw = cleaned_df[config.target_column]
    y_target: pd.Series
    stratify_series: pd.Series | None = None
    class_distribution: list[dict[str, Any]] = []

    if config.task_type == "classification":
        y_target = y_raw.map(str)
        counts = y_target.value_counts()
        if len(counts) < 2:
            raise TrainingValidationError(
                "INVALID_TARGET",
                "Classification requires at least 2 distinct target classes.",
            )
        if len(counts) > 50 or (len(counts) == len(y_target) and len(y_target) > 10):
            raise TrainingValidationError(
                "INVALID_TARGET",
                (
                    f"Target '{config.target_column}' has {len(counts)} classes; select regression "
                    "or reduce target cardinality."
                ),
            )
        total_y = int(len(y_target))
        class_distribution = [
            {"label": str(lbl), "count": int(cnt), "ratio": round(float(cnt) / total_y, 4)}
            for lbl, cnt in counts.items()
        ]
        min_class_count = int(counts.min())
        min_test_rows = max(1, int(math.floor(len(cleaned_df) * config.test_size)))
        if config.stratify:
            if min_class_count >= 2 and min_test_rows >= len(counts):
                stratify_series = y_target
            else:
                warnings.append(
                    "Stratified split skipped because at least one class has fewer than 2 rows "
                    "or test split is smaller than class count."
                )
    else:
        y_numeric = pd.to_numeric(y_raw, errors="coerce")
        if int(y_numeric.isna().sum()) > 0:
            raise TrainingValidationError(
                "INVALID_TARGET",
                (
                    f"Target column '{config.target_column}' contains non-numeric values "
                    "incompatible with regression."
                ),
            )
        if y_numeric.nunique() < 2:
            raise TrainingValidationError(
                "INVALID_TARGET",
                (
                    f"Regression target '{config.target_column}' must have at least 2 distinct "
                    "numeric values."
                ),
            )
        y_target = y_numeric

    # Leakage prevention: split BEFORE fitting any learned transformer or outlier boundary.
    train_idx, test_idx = train_test_split(
        cleaned_df.index,
        test_size=config.test_size,
        random_state=config.random_seed,
        stratify=stratify_series,
    )
    train_df = cleaned_df.loc[train_idx].copy()
    test_df = cleaned_df.loc[test_idx].copy()
    y_train = y_target.loc[train_idx].copy()
    y_test = y_target.loc[test_idx].copy()

    outlier_summary, train_keep_mask = _compute_train_iqr_bounds(
        train_df,
        test_df,
        numeric_features,
        config.preprocessing.outlier_iqr_multiplier,
    )
    train_outliers_removed = 0
    if config.preprocessing.outlier_method == "iqr_drop_train":
        train_df = train_df.loc[train_keep_mask].copy()
        y_train = y_train.loc[train_keep_mask].copy()
        train_outliers_removed = int((~train_keep_mask).sum())
        if len(train_df) < 4:
            raise TrainingValidationError(
                "INSUFFICIENT_ROWS",
                "Too few training rows remain after dropping training outliers.",
            )

    x_train = _prepare_feature_frame(train_df, numeric_features, categorical_features)
    x_test = _prepare_feature_frame(test_df, numeric_features, categorical_features)
    for col in numeric_features:
        x_train[col] = x_train[col].astype(np.float32)
        x_test[col] = x_test[col].astype(np.float32)

    rows_after_cleaning = int(len(cleaned_df))
    del working, cleaned_df, train_df, test_df

    feature_bounds = build_feature_bounds(x_train, numeric_features, categorical_features)

    results: list[dict[str, Any]] = []
    best_rank_key: tuple[Any, ...] | None = None
    best_artifact_bytes = b""
    best_pipeline: Pipeline | None = None
    best_feature_importances: list[dict[str, Any]] = []
    best_feature_importance_method: str | None = None
    best_y_pred: np.ndarray[Any, Any] | None = None
    best_y_proba: np.ndarray[Any, Any] | None = None
    best_est_classes: list[str] | None = None
    class_labels = (
        sorted(str(v) for v in y_train.unique()) if config.task_type == "classification" else None
    )
    cv_context = _prepare_cv_context(x_train, y_train, config, warnings)
    cv_metric_name: str | None = (
        ("f1_weighted" if config.task_type == "classification" else "rmse")
        if config.cv_folds is not None
        else None
    )

    for model_name in config.models:
        prep_pipe = build_preprocessing_pipeline(
            numeric_features,
            categorical_features,
            config.preprocessing,
        )
        estimator = _build_estimator(model_name, config.random_seed)
        needs_dense = model_name in (
            "hist_gradient_boosting_classifier",
            "hist_gradient_boosting_regressor",
        )
        full_pipe = Pipeline(
            steps=[
                ("preprocessing", prep_pipe),
                ("cast", Float32Transformer(to_dense=needs_dense)),
                ("model", estimator),
            ]
        )
        full_pipe.fit(x_train, y_train)
        y_pred = full_pipe.predict(x_test)

        y_proba: Any = None
        est_classes: list[str] | None = None
        if config.task_type == "classification":
            y_proba = (
                full_pipe.predict_proba(x_test) if hasattr(full_pipe, "predict_proba") else None
            )
            est_classes = (
                [str(c) for c in full_pipe.classes_]
                if hasattr(full_pipe, "classes_")
                else class_labels
            )
            metrics = evaluate_classification(y_test, y_pred, y_proba, labels=est_classes)
        else:
            metrics = evaluate_regression(y_test, y_pred)

        cv_mean: float | None = None
        cv_std: float | None = None
        if cv_context is not None:
            cv_mean, cv_std = _compute_candidate_cv_scores(
                model_name,
                numeric_features,
                categorical_features,
                config,
                cv_context,
                warnings,
            )

        is_baseline = model_name in ("dummy_classifier", "dummy_regressor")
        results.append(
            {
                "model_name": model_name,
                "display_name": _display_model_name(model_name),
                "is_baseline": is_baseline,
                "metrics": metrics,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
            }
        )

        rank_key = _model_rank_key(config.task_type, metrics, is_baseline)
        if best_rank_key is None or rank_key > best_rank_key:
            buffer = io.BytesIO()
            joblib.dump(full_pipe, buffer, compress=3)
            best_artifact_bytes = buffer.getvalue()
            buffer.close()
            best_rank_key = rank_key
            best_pipeline = full_pipe
            best_y_pred = np.asarray(y_pred).copy()
            best_est_classes = list(est_classes) if est_classes is not None else None
            best_y_proba = None
            if y_proba is not None:
                proba_arr = np.asarray(y_proba, dtype=np.float32)
                if proba_arr.ndim == 2 and bool(np.all(np.isfinite(proba_arr))):
                    best_y_proba = proba_arr.copy()

        del full_pipe, y_pred, y_proba
        gc.collect()

    perm_importance_payload: dict[str, Any] | None = None
    if best_pipeline is not None:
        perm_importance_payload = compute_held_out_permutation_importance(
            best_pipeline,
            x_test,
            y_test,
            task_type=config.task_type,
            random_seed=config.random_seed,
            is_chronological=False,
        )
        best_estimator = best_pipeline.named_steps.get("model")
        if isinstance(
            best_estimator,
            (HistGradientBoostingClassifier, HistGradientBoostingRegressor),
        ):
            best_feature_importances = derive_positive_importances_from_permutation(
                perm_importance_payload,
                top_k=15,
            )
            best_feature_importance_method = "permutation" if best_feature_importances else None
        else:
            best_feature_importances, best_feature_importance_method = extract_feature_importances(
                best_pipeline,
                X_eval=x_test,
                y_eval=y_test,
                random_state=config.random_seed,
                top_k=15,
            )
        del best_pipeline
        gc.collect()

    top_feature_names = [str(item["feature"]) for item in best_feature_importances]
    threshold_curve: dict[str, Any] | None = None
    calibration: dict[str, Any] | None = None
    if (
        config.task_type == "classification"
        and best_est_classes is not None
        and len(best_est_classes) == 2
        and best_y_proba is not None
        and best_y_proba.shape == (len(y_test), 2)
    ):
        neg_label, pos_label = best_est_classes[0], best_est_classes[1]
        y_proba_pos = best_y_proba[:, 1]
        threshold_curve = build_binary_threshold_curve(y_test, y_proba_pos, pos_label, neg_label)
        calibration = build_binary_calibration(y_test, y_proba_pos, pos_label)

    top_errors = (
        build_top_errors(
            x_test,
            y_test,
            best_y_pred,
            config.task_type,
            top_feature_names,
            y_proba=best_y_proba,
            classes=best_est_classes,
            limit=20,
        )
        if best_y_pred is not None
        else []
    )
    conformal: dict[str, Any] | None
    if config.task_type == "classification":
        conformal = build_classification_conformal(y_test, best_y_proba, best_est_classes)
    else:
        conformal = (
            build_regression_conformal(y_test, best_y_pred, non_exchangeable_warning=False)
            if best_y_pred is not None
            else None
        )
    del best_y_pred, best_y_proba, best_est_classes
    gc.collect()

    results.sort(
        key=lambda item: _model_rank_key(
            config.task_type,
            item["metrics"],
            bool(item["is_baseline"]),
        ),
        reverse=True,
    )
    primary_metric = "f1_weighted" if config.task_type == "classification" else "rmse"

    best_entry = results[0]
    best_model_name = str(best_entry["model_name"])
    baseline_entry = next((r for r in results if r["is_baseline"]), results[-1])

    metrics_payload: dict[str, Any] = {
        "task_type": config.task_type,
        "target_column": config.target_column,
        "primary_metric": primary_metric,
        "cv_folds": config.cv_folds,
        "cv_metric": cv_metric_name,
        "best_model_name": best_model_name,
        "best_model_display_name": best_entry["display_name"],
        "baseline_model_name": baseline_entry["model_name"],
        "split": {
            "rows_before_cleaning": clean_stats["rows_before"],
            "rows_after_cleaning": rows_after_cleaning,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "train_outliers_removed": train_outliers_removed,
            "test_size": config.test_size,
            "random_seed": config.random_seed,
            "stratified": stratify_series is not None,
            "fitted_on_train_only": True,
            "training_sampled": training_sampled,
        },
        "class_distribution": class_distribution,
        "outlier_summary": outlier_summary,
        "models": results,
        "feature_importances": best_feature_importances,
        "feature_importance_method": best_feature_importance_method,
        "permutation_importance": perm_importance_payload,
        "threshold_curve": threshold_curve,
        "calibration": calibration,
        "top_errors": top_errors,
        "feature_bounds": feature_bounds,
        "conformal": conformal,
        "warnings": warnings,
        "disclosure": (
            "All metrics are evaluated on held-out test rows after fitting preprocessing strictly "
            "on training data. Performance depends on dataset size, seed, and feature quality."
        ),
    }
    return metrics_payload, best_artifact_bytes
