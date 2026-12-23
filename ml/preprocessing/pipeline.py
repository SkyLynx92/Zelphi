"""Leak-free scikit-learn ColumnTransformer & Pipeline builder and preview engine."""

import math
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore[import-untyped]
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from ml.datasets.io import infer_schema
from ml.preprocessing.config import (
    PiiAction,
    PreprocessingConfig,
)
from ml.preprocessing.config import (
    PreprocessingValidationError as PreprocessingValidationError,
)
from ml.preprocessing.transformers import IQRClipper
from ml.privacy import apply_pii_actions


def _serialize_cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return round(num, 4)
    if pd.isna(value):
        return None
    return str(value)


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


def apply_stateless_row_cleaning(
    df: pd.DataFrame,
    config: PreprocessingConfig,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply deterministic stateless cleaning (drops, dedupe, missing-row filtering)."""
    working = df.copy(deep=True)
    existing = set(str(col) for col in working.columns)
    working.columns = [str(col) for col in working.columns]

    if config.target_column is not None and config.target_column not in existing:
        raise PreprocessingValidationError(
            "COLUMN_NOT_FOUND",
            f"Target column '{config.target_column}' was not found in this dataset.",
        )

    missing_drops = [col for col in config.drop_columns if col not in existing]
    if missing_drops:
        raise PreprocessingValidationError(
            "COLUMN_NOT_FOUND",
            f"Drop column(s) not found in dataset: {', '.join(missing_drops)}.",
        )

    derived_names = {spec.name for spec in config.derived_features}
    if config.selected_features is not None:
        allowed_selected = existing | derived_names
        missing_selected = [col for col in config.selected_features if col not in allowed_selected]
        if missing_selected:
            raise PreprocessingValidationError(
                "COLUMN_NOT_FOUND",
                f"Selected feature(s) not found in dataset: {', '.join(missing_selected)}.",
            )

    missing_pii = [col for col in config.pii_actions if col not in existing]
    if missing_pii:
        raise PreprocessingValidationError(
            "COLUMN_NOT_FOUND",
            f"PII guardrail column(s) not found in dataset: {', '.join(missing_pii)}.",
        )

    pii_transform_actions: dict[str, PiiAction] = {
        col: act for col, act in config.pii_actions.items() if act in ("mask", "hash")
    }
    pii_drop_cols = [col for col, act in config.pii_actions.items() if act == "drop"]

    rows_before = int(len(working))
    if pii_transform_actions:
        working = apply_pii_actions(working, pii_transform_actions, include_drop=False)

    all_drop_cols = list(dict.fromkeys([*config.drop_columns, *pii_drop_cols]))
    if all_drop_cols:
        working = working.drop(columns=all_drop_cols)

    if config.derived_features:
        from ml.features import apply_derived_features

        working = apply_derived_features(
            working,
            config.derived_features,
            allow_missing_sources=False,
        )

    duplicates_removed = 0
    if config.drop_duplicates:
        before_dedupe = len(working)
        working = working.drop_duplicates()
        duplicates_removed = int(before_dedupe - len(working))

    missing_rows_removed = 0
    if config.missing_row_policy == "drop_any":
        before_na = len(working)
        working = working.dropna(axis=0, how="any")
        missing_rows_removed = int(before_na - len(working))
    elif config.missing_row_policy == "drop_target_only" and config.target_column is not None:
        before_na = len(working)
        working = working.dropna(axis=0, subset=[config.target_column])
        missing_rows_removed = int(before_na - len(working))

    return working.reset_index(drop=True), {
        "rows_before": rows_before,
        "rows_after_cleaning": int(len(working)),
        "duplicates_removed": duplicates_removed,
        "missing_rows_removed": missing_rows_removed,
        "pii_columns_acted": len(config.pii_actions),
        "derived_features_added": len(config.derived_features),
    }


def resolve_feature_groups(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    schema_columns: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Split remaining features into `(numeric_features, categorical_features, warnings)`."""
    inferred = infer_schema(df)
    type_map: dict[str, str] = {
        str(col["name"]): str(col["effective_type"]) for col in inferred["columns"]
    }
    if schema_columns:
        for item in schema_columns:
            if isinstance(item, dict) and "name" in item and "effective_type" in item:
                col_name = str(item["name"])
                if col_name in type_map:
                    type_map[col_name] = str(item["effective_type"])

    for col_name, action in config.pii_actions.items():
        if action in ("mask", "hash") and col_name in type_map:
            type_map[col_name] = "categorical"

    pii_drop_set = {col for col, act in config.pii_actions.items() if act == "drop"}
    excluded = set(config.drop_columns) | pii_drop_set

    if config.selected_features is not None:
        candidate_features = [
            col
            for col in config.selected_features
            if col != config.target_column and col not in excluded and col in df.columns
        ]
    else:
        candidate_features = [
            str(col)
            for col in df.columns
            if str(col) != config.target_column and str(col) not in excluded
        ]

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    warnings: list[str] = []
    skipped_cols: list[str] = []

    for col in candidate_features:
        eff_type = type_map.get(col, "categorical")
        if eff_type == "numeric":
            numeric_features.append(col)
        elif eff_type in ("categorical", "boolean"):
            categorical_features.append(col)
        else:
            skipped_cols.append(f"{col} ({eff_type})")

    if skipped_cols:
        warnings.append(
            "Skipped non-tabular datetime/text columns from ColumnTransformer: "
            + ", ".join(skipped_cols[:8])
            + ("..." if len(skipped_cols) > 8 else "")
        )

    if not numeric_features and not categorical_features:
        raise PreprocessingValidationError(
            "NO_FEATURES",
            "At least one numeric or categorical feature column must remain after cleaning.",
        )

    return numeric_features, categorical_features, warnings


def _prepare_feature_frame(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    feature_cols = [*numeric_features, *categorical_features]
    prepared = pd.DataFrame(index=df.index)
    for col in numeric_features:
        prepared[col] = pd.to_numeric(df[col], errors="coerce")
    for col in categorical_features:
        series = df[col]
        prepared[col] = series.where(series.notna(), other=np.nan).map(
            lambda val: np.nan if pd.isna(val) else str(val)
        )
    return prepared[feature_cols]


def build_preprocessing_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    config: PreprocessingConfig,
) -> Pipeline:
    """Construct a reproducible scikit-learn `Pipeline` with `ColumnTransformer`."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_features:
        num_steps: list[tuple[str, Any]] = []
        if config.numeric_imputation == "constant":
            num_steps.append(
                (
                    "imputer",
                    SimpleImputer(strategy="constant", fill_value=config.numeric_fill_value),
                )
            )
        elif config.numeric_imputation in ("median", "mean"):
            num_steps.append(("imputer", SimpleImputer(strategy=config.numeric_imputation)))

        if config.outlier_method == "iqr_clip":
            num_steps.append(("outlier_clip", IQRClipper(multiplier=config.outlier_iqr_multiplier)))

        if config.numeric_scaling == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif config.numeric_scaling == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))
        elif config.numeric_scaling == "robust":
            num_steps.append(("scaler", RobustScaler()))

        numeric_transformer: Any = Pipeline(steps=num_steps) if num_steps else "passthrough"
        transformers.append(("numeric", numeric_transformer, numeric_features))

    if categorical_features:
        cat_steps: list[tuple[str, Any]] = []
        if config.categorical_imputation == "constant":
            cat_steps.append(
                (
                    "imputer",
                    SimpleImputer(strategy="constant", fill_value=config.categorical_fill_value),
                )
            )
        elif config.categorical_imputation == "most_frequent":
            cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))

        if config.categorical_encoding == "onehot":
            cat_steps.append(
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        max_categories=25,
                        min_frequency=2,
                        sparse_output=True,
                    ),
                )
            )
        elif config.categorical_encoding == "ordinal":
            cat_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                    ),
                )
            )

        cat_transformer: Any = Pipeline(steps=cat_steps) if cat_steps else "passthrough"
        transformers.append(("categorical", cat_transformer, categorical_features))

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps: list[tuple[str, Any]] = [("preprocessor", column_transformer)]
    can_select_variance = (not categorical_features) or config.categorical_encoding != "none"
    if config.variance_threshold is not None and can_select_variance:
        steps.append(("feature_selector", VarianceThreshold(threshold=config.variance_threshold)))

    return Pipeline(steps=steps)


def build_cleaned_dataframe(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    *,
    schema_columns: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Apply human-readable data cleaning without scaling or feature encoding."""
    cleaned_df, _ = apply_stateless_row_cleaning(df, config)

    if config.selected_features is not None:
        allowed = set(config.selected_features)
        if config.target_column is not None:
            allowed.add(config.target_column)
        kept_cols = [str(col) for col in cleaned_df.columns if str(col) in allowed]
        cleaned_df = cleaned_df[kept_cols].copy()

    if cleaned_df.shape[1] == 0:
        raise PreprocessingValidationError(
            "NO_FEATURES",
            "At least one column must remain after cleaning.",
        )

    inferred = infer_schema(cleaned_df)
    type_map: dict[str, str] = {
        str(col["name"]): str(col["effective_type"]) for col in inferred["columns"]
    }
    if schema_columns:
        for item in schema_columns:
            if isinstance(item, dict) and "name" in item and "effective_type" in item:
                col_name = str(item["name"])
                if col_name in type_map:
                    type_map[col_name] = str(item["effective_type"])

    for col_name, action in config.pii_actions.items():
        if action in ("mask", "hash") and col_name in type_map:
            type_map[col_name] = "categorical"

    numeric_cols = [
        str(col)
        for col in cleaned_df.columns
        if str(col) != config.target_column and type_map.get(str(col)) == "numeric"
    ]
    categorical_cols = [
        str(col)
        for col in cleaned_df.columns
        if str(col) != config.target_column and type_map.get(str(col)) in ("categorical", "boolean")
    ]

    if config.outlier_method == "iqr_drop_train" and numeric_cols:
        keep_mask = pd.Series(True, index=cleaned_df.index)
        for col in numeric_cols:
            col_num = pd.to_numeric(cleaned_df[col], errors="coerce")
            valid = col_num.dropna()
            if valid.empty:
                continue
            q1 = float(valid.quantile(0.25))
            q3 = float(valid.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - config.outlier_iqr_multiplier * iqr
            upper = q3 + config.outlier_iqr_multiplier * iqr
            out_mask = col_num.notna() & ((col_num < lower) | (col_num > upper))
            keep_mask = keep_mask & (~out_mask)
        cleaned_df = cleaned_df.loc[keep_mask].reset_index(drop=True)

    for col in numeric_cols:
        series = pd.to_numeric(cleaned_df[col], errors="coerce")
        if config.numeric_imputation == "median" and series.notna().any():
            series = series.fillna(float(series.median()))
        elif config.numeric_imputation == "mean" and series.notna().any():
            series = series.fillna(float(series.mean()))
        elif config.numeric_imputation == "constant":
            series = series.fillna(config.numeric_fill_value)

        if config.outlier_method == "iqr_clip" and series.notna().any():
            valid = series.dropna()
            q1 = float(valid.quantile(0.25))
            q3 = float(valid.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - config.outlier_iqr_multiplier * iqr
            upper = q3 + config.outlier_iqr_multiplier * iqr
            series = series.clip(lower=lower, upper=upper)

        cleaned_df[col] = series

    for col in categorical_cols:
        if config.categorical_imputation == "most_frequent":
            modes = cleaned_df[col].dropna().mode()
            if not modes.empty:
                cleaned_df[col] = cleaned_df[col].fillna(modes.iloc[0])
        elif config.categorical_imputation == "constant":
            cleaned_df[col] = cleaned_df[col].fillna(config.categorical_fill_value)

    return cleaned_df.reset_index(drop=True)


def _compute_train_iqr_bounds(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_features: list[str],
    multiplier: float,
) -> tuple[list[dict[str, Any]], pd.Series]:
    outlier_summary: list[dict[str, Any]] = []
    train_keep_mask = pd.Series(True, index=train_df.index)

    for col in numeric_features:
        train_num = pd.to_numeric(train_df[col], errors="coerce").dropna()
        test_num = pd.to_numeric(test_df[col], errors="coerce").dropna()
        if train_num.empty:
            continue
        q1 = float(train_num.quantile(0.25))
        q3 = float(train_num.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        train_col = pd.to_numeric(train_df[col], errors="coerce")
        train_out_mask = train_col.notna() & ((train_col < lower) | (train_col > upper))
        train_keep_mask = train_keep_mask & (~train_out_mask)

        test_out_count = int(((test_num < lower) | (test_num > upper)).sum())
        outlier_summary.append(
            {
                "column": col,
                "lower_bound": _safe_float(lower),
                "upper_bound": _safe_float(upper),
                "train_outliers": int(train_out_mask.sum()),
                "test_outliers": test_out_count,
            }
        )

    return outlier_summary, train_keep_mask


def _resolve_output_column_names(
    pipeline: Pipeline,
    numeric_features: list[str],
    categorical_features: list[str],
    transformed_width: int,
) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        base_names = [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:
        base_names = [*numeric_features, *categorical_features]

    selector = pipeline.named_steps.get("feature_selector")
    if selector is not None:
        try:
            selected = selector.get_feature_names_out(base_names)
            return [str(name) for name in selected]
        except Exception:
            pass

    if len(base_names) == transformed_width:
        return base_names
    return [f"feature_{idx}" for idx in range(transformed_width)]


def _extract_preview_slice(
    matrix: Any,
    limit: int,
) -> tuple[int, int, np.ndarray[Any, Any]]:
    if sp.issparse(matrix):
        rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
        preview_arr = np.asarray(matrix[:limit].toarray())
        return rows, cols, preview_arr
    arr = np.asarray(matrix)
    return int(arr.shape[0]), int(arr.shape[1]), arr[:limit]


def _rows_to_records(
    matrix: np.ndarray[Any, Any],
    output_columns: list[str],
    limit: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    capped = matrix[:limit]
    for row in capped:
        records.append(
            {col_name: _serialize_cell(row[idx]) for idx, col_name in enumerate(output_columns)}
        )
    return records


def preview_preprocessing_pipeline(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    *,
    schema_columns: list[dict[str, Any]] | None = None,
    preview_limit: int = 25,
) -> dict[str, Any]:
    """Fit a leak-free preprocessing pipeline on train rows only and return previews."""
    cleaned_df, clean_stats = apply_stateless_row_cleaning(df, config)
    if len(cleaned_df) < 5:
        raise PreprocessingValidationError(
            "INSUFFICIENT_ROWS",
            (
                "At least 5 rows must remain after cleaning to perform a train/test "
                "preprocessing split."
            ),
        )

    numeric_features, categorical_features, warnings = resolve_feature_groups(
        cleaned_df,
        config,
        schema_columns=schema_columns,
    )

    if (
        config.variance_threshold is not None
        and categorical_features
        and config.categorical_encoding == "none"
    ):
        warnings.append(
            "VarianceThreshold feature selection skipped because categorical encoding is 'none'."
        )

    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=config.test_size,
        random_state=config.random_seed,
    )

    outlier_summary, train_keep_mask = _compute_train_iqr_bounds(
        train_df,
        test_df,
        numeric_features,
        config.outlier_iqr_multiplier,
    )

    train_outliers_removed = 0
    if config.outlier_method == "iqr_drop_train":
        filtered_train = train_df.loc[train_keep_mask].copy()
        train_outliers_removed = int(len(train_df) - len(filtered_train))
        if len(filtered_train) < 2:
            raise PreprocessingValidationError(
                "INSUFFICIENT_ROWS",
                "Too few training rows remain after dropping training outliers.",
            )
        train_df = filtered_train

    x_train = _prepare_feature_frame(train_df, numeric_features, categorical_features)
    x_test = _prepare_feature_frame(test_df, numeric_features, categorical_features)

    pipeline = build_preprocessing_pipeline(numeric_features, categorical_features, config)
    train_rows, train_cols, train_preview_arr = _extract_preview_slice(
        pipeline.fit_transform(x_train),
        preview_limit,
    )
    test_rows, _test_cols, test_preview_arr = _extract_preview_slice(
        pipeline.transform(x_test),
        preview_limit,
    )

    output_columns = _resolve_output_column_names(
        pipeline,
        numeric_features,
        categorical_features,
        train_cols,
    )

    pipeline_steps = [
        f"Numeric ({len(numeric_features)} cols): impute={config.numeric_imputation}, "
        f"outlier={config.outlier_method}, scale={config.numeric_scaling}",
        f"Categorical ({len(categorical_features)} cols): impute={config.categorical_imputation}, "
        f"encode={config.categorical_encoding}",
    ]
    if config.pii_actions:
        actions_summary = ", ".join(
            f"{col}={act}" for col, act in sorted(config.pii_actions.items())
        )
        pipeline_steps.insert(
            0, f"PII guardrails ({len(config.pii_actions)} cols): {actions_summary}"
        )
    if config.derived_features:
        derived_summary = ", ".join(
            f"{spec.name}={spec.op}" for spec in config.derived_features[:6]
        )
        if len(config.derived_features) > 6:
            derived_summary += ", ..."
        pipeline_steps.insert(
            1 if config.pii_actions else 0,
            f"Feature engineering ({len(config.derived_features)} derived cols): {derived_summary}",
        )
    if "feature_selector" in pipeline.named_steps:
        pipeline_steps.append(
            f"Feature selection: VarianceThreshold(threshold={config.variance_threshold})"
        )

    return {
        "summary": {
            **clean_stats,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "train_outliers_removed": train_outliers_removed,
            "input_feature_count": len(numeric_features) + len(categorical_features),
            "output_feature_count": len(output_columns),
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "target_column": config.target_column,
            "random_seed": config.random_seed,
            "test_size": config.test_size,
            "fitted_on_train_only": True,
        },
        "outlier_summary": outlier_summary,
        "output_columns": output_columns,
        "train_preview_rows": _rows_to_records(train_preview_arr, output_columns, preview_limit),
        "test_preview_rows": _rows_to_records(test_preview_arr, output_columns, preview_limit),
        "warnings": warnings,
        "pipeline_steps": pipeline_steps,
    }
