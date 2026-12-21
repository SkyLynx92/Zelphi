"""Deterministic grounded summary builder, report payload assembler, and CSV exporters."""

import csv
import io
import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal

from ml.privacy import (
    REDACTED_PII_TOKEN,
    collect_pii_columns_from_summary,
    redact_pii_from_grounded_summary,
    redact_pii_text,
)

_MAX_SUMMARY_COLUMNS = 20
_MAX_CORRELATION_PAIRS = 10
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _safe_csv_cell(value: Any) -> str:
    """Serialize a scalar cell safely and neutralize spreadsheet formula prefixes."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text.startswith(_FORMULA_PREFIXES):
        return f"'{text}"
    return text


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def collect_package_versions() -> dict[str, str]:
    """Return runtime Python and core ML/API package versions for reproducibility."""
    return {
        "python": platform.python_version(),
        "zelphi": _pkg_version("dataforge"),
        "pandas": _pkg_version("pandas"),
        "numpy": _pkg_version("numpy"),
        "scikit-learn": _pkg_version("scikit-learn"),
        "fastapi": _pkg_version("fastapi"),
    }


def _clean_feature_name(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return None


def _extract_correlation_features(pair: dict[str, Any]) -> tuple[str | None, str | None]:
    """Resolve feature pair names across EDA (x/y) and summary (column_x/column_y) schemas."""
    col_x = (
        _clean_feature_name(pair.get("x"))
        or _clean_feature_name(pair.get("column_x"))
        or _clean_feature_name(pair.get("feature_x"))
    )
    col_y = (
        _clean_feature_name(pair.get("y"))
        or _clean_feature_name(pair.get("column_y"))
        or _clean_feature_name(pair.get("feature_y"))
    )
    return col_x, col_y


def _compact_profile_summary(
    profile: dict[str, Any],
    *,
    focus_columns: list[str] | None = None,
) -> dict[str, Any]:
    summary = _as_dict(profile.get("summary"))
    raw_columns = _as_list(profile.get("columns"))

    focus_set = {col.strip() for col in focus_columns if col.strip()} if focus_columns else set()
    selected_columns: list[dict[str, Any]] = []
    for col in raw_columns:
        if not isinstance(col, dict):
            continue
        col_name = str(col.get("name", ""))
        if focus_set and col_name not in focus_set:
            continue
        entry: dict[str, Any] = {
            "name": col_name,
            "effective_type": col.get("effective_type"),
            "missing_count": col.get("missing_count"),
            "missing_pct": col.get("missing_pct"),
            "unique_count": col.get("unique_count"),
            "cardinality_ratio": col.get("cardinality_ratio"),
            "is_constant": col.get("is_constant"),
            "is_potential_id": col.get("is_potential_id"),
            "pii_finding": col.get("pii_finding"),
        }
        num_stats = col.get("numeric_stats")
        if isinstance(num_stats, dict):
            entry["numeric_stats"] = {
                "mean": num_stats.get("mean"),
                "median": num_stats.get("median"),
                "std": num_stats.get("std"),
                "min": num_stats.get("min"),
                "max": num_stats.get("max"),
                "q25": num_stats.get("q25"),
                "q75": num_stats.get("q75"),
                "iqr": num_stats.get("iqr"),
                "outlier_count": num_stats.get("outlier_count"),
                "outlier_pct": num_stats.get("outlier_pct"),
                "skewness": num_stats.get("skewness"),
            }
        cat_stats = col.get("categorical_stats")
        if isinstance(cat_stats, dict):
            top_values = _as_list(cat_stats.get("top_values"))
            entry["top_values"] = top_values[:5]
            entry["other_count"] = cat_stats.get("other_count")
        dt_stats = col.get("datetime_stats")
        if isinstance(dt_stats, dict):
            entry["datetime_stats"] = dt_stats
        selected_columns.append(entry)
        if len(selected_columns) >= _MAX_SUMMARY_COLUMNS:
            break

    pii_findings = _as_list(summary.get("pii_findings"))[:20]

    return {
        "row_count": summary.get("row_count"),
        "column_count": summary.get("column_count"),
        "duplicate_row_count": summary.get("duplicate_row_count"),
        "duplicate_row_pct": summary.get("duplicate_row_pct"),
        "total_missing_cells": summary.get("total_missing_cells"),
        "total_missing_pct": summary.get("total_missing_pct"),
        "iqr_multiplier": summary.get("iqr_multiplier"),
        "constant_columns": _as_list(summary.get("constant_columns"))[:15],
        "potential_id_columns": _as_list(summary.get("potential_id_columns"))[:15],
        "high_missing_columns": _as_list(summary.get("high_missing_columns"))[:15],
        "pii_findings": pii_findings,
        "pii_columns_detected": len(pii_findings),
        "columns": selected_columns,
        "truncated_column_count": max(0, len(raw_columns) - len(selected_columns)),
    }


def _compact_eda_summary(
    eda: dict[str, Any],
    *,
    focus_columns: list[str] | None = None,
) -> dict[str, Any]:
    focus_set = {col.strip() for col in focus_columns if col.strip()} if focus_columns else set()

    corr = _as_dict(eda.get("correlation_matrix"))
    raw_pairs = _as_list(corr.get("top_pairs"))
    top_pairs: list[dict[str, Any]] = []
    for pair in raw_pairs:
        if not isinstance(pair, dict):
            continue
        col_x, col_y = _extract_correlation_features(pair)
        if col_x is None and col_y is None:
            continue
        if focus_set and col_x not in focus_set and col_y not in focus_set:
            continue
        corr_val = pair.get("correlation")
        abs_corr = pair.get("abs_correlation")
        if abs_corr is None and isinstance(corr_val, (int, float)):
            abs_corr = abs(float(corr_val))
        top_pairs.append(
            {
                "x": col_x,
                "y": col_y,
                "column_x": col_x,
                "column_y": col_y,
                "correlation": corr_val,
                "abs_correlation": abs_corr,
            }
        )
        if len(top_pairs) >= _MAX_CORRELATION_PAIRS:
            break

    raw_boxes = _as_list(eda.get("box_plots"))
    box_summaries: list[dict[str, Any]] = []
    for box in raw_boxes:
        if not isinstance(box, dict):
            continue
        col_name = str(box.get("column", ""))
        if focus_set and col_name not in focus_set:
            continue
        box_summaries.append(
            {
                "column": col_name,
                "min": box.get("min"),
                "q25": box.get("q25"),
                "median": box.get("median"),
                "q75": box.get("q75"),
                "max": box.get("max"),
                "outlier_count": box.get("outlier_count"),
            }
        )
        if len(box_summaries) >= _MAX_SUMMARY_COLUMNS:
            break

    raw_cats = _as_list(eda.get("categorical_bars"))
    categorical_summaries: list[dict[str, Any]] = []
    for cat in raw_cats:
        if not isinstance(cat, dict):
            continue
        col_name = str(cat.get("column", ""))
        if focus_set and col_name not in focus_set:
            continue
        bars = _as_list(cat.get("bars"))
        categorical_summaries.append(
            {
                "column": col_name,
                "unique_count": cat.get("unique_count"),
                "top_categories": bars[:5],
            }
        )
        if len(categorical_summaries) >= _MAX_SUMMARY_COLUMNS:
            break

    raw_scatter = _as_list(eda.get("scatter_plots"))
    scatter_summaries = [
        {
            "x_column": item.get("x_column"),
            "y_column": item.get("y_column"),
            "total_valid_points": item.get("total_valid_points"),
            "sampled_points": item.get("sampled_points"),
        }
        for item in raw_scatter[:5]
        if isinstance(item, dict)
    ]

    raw_trends = _as_list(eda.get("time_trends"))
    trend_summaries = [
        {
            "datetime_column": item.get("datetime_column"),
            "value_column": item.get("value_column"),
            "granularity": item.get("granularity"),
            "period_count": len(_as_list(item.get("points"))),
        }
        for item in raw_trends[:5]
        if isinstance(item, dict)
    ]

    return {
        "total_row_count": eda.get("total_row_count"),
        "analyzed_row_count": eda.get("analyzed_row_count"),
        "sampled": bool(eda.get("sampled", False)),
        "numeric_columns": _as_list(eda.get("numeric_columns"))[:_MAX_SUMMARY_COLUMNS],
        "categorical_columns": _as_list(eda.get("categorical_columns"))[:_MAX_SUMMARY_COLUMNS],
        "datetime_columns": _as_list(eda.get("datetime_columns"))[:_MAX_SUMMARY_COLUMNS],
        "top_correlations": top_pairs,
        "correlation_note": corr.get(
            "note", "Correlation measures linear association only and does not imply causation."
        ),
        "box_plot_summaries": box_summaries,
        "categorical_summaries": categorical_summaries,
        "scatter_plots": scatter_summaries,
        "time_trends": trend_summaries,
    }


def _compact_experiment_summary(experiment: dict[str, Any]) -> dict[str, Any]:
    config = _as_dict(experiment.get("config_json"))
    metrics = _as_dict(experiment.get("metrics_json"))
    split = _as_dict(metrics.get("split"))
    raw_models = _as_list(metrics.get("models"))

    compact_models: list[dict[str, Any]] = []
    for row in raw_models[:10]:
        if not isinstance(row, dict):
            continue
        row_metrics = _as_dict(row.get("metrics"))
        scalar_metrics = {
            k: v
            for k, v in row_metrics.items()
            if isinstance(v, (int, float, str, bool)) or v is None
        }
        compact_models.append(
            {
                "model_name": row.get("model_name"),
                "display_name": row.get("display_name"),
                "is_baseline": bool(row.get("is_baseline", False)),
                "cv_mean": row.get("cv_mean"),
                "cv_std": row.get("cv_std"),
                "metrics": scalar_metrics,
            }
        )

    cv_folds = (
        metrics.get("cv_folds") if metrics.get("cv_folds") is not None else config.get("cv_folds")
    )
    compact_importances = [
        {
            "feature": item.get("feature"),
            "normalized_importance": item.get("normalized_importance"),
        }
        for item in _as_list(metrics.get("feature_importances"))[:5]
        if isinstance(item, dict) and item.get("feature") is not None
    ]

    compact_forecast: dict[str, Any] | None = None
    raw_forecast = metrics.get("forecast")
    if isinstance(raw_forecast, dict):
        compact_forecast = {
            "time_column": raw_forecast.get("time_column"),
            "inferred_frequency": raw_forecast.get("inferred_frequency"),
            "forecast_horizon": raw_forecast.get("forecast_horizon"),
            "best_smape": raw_forecast.get("best_smape"),
            "skill_vs_naive_pct": raw_forecast.get("skill_vs_naive_pct"),
            "exogenous_strategy": raw_forecast.get("exogenous_strategy"),
            "naive_baseline": _as_dict(raw_forecast.get("naive_baseline")),
        }

    compact_conformal: dict[str, Any] | None = None
    raw_conformal = metrics.get("conformal")
    if isinstance(raw_conformal, dict) and raw_conformal.get("available"):
        raw_levels = _as_dict(raw_conformal.get("levels"))
        ref_lvl: dict[str, Any] | None = None
        ref_level_num: float | None = None
        for lvl_key, lvl_val in (("0.90", 0.9), ("0.80", 0.8)):
            candidate_lvl = _as_dict(raw_levels.get(lvl_key))
            if candidate_lvl.get("available"):
                ref_lvl = candidate_lvl
                ref_level_num = lvl_val
                break
        if ref_lvl is not None:
            compact_conformal = {
                "method": raw_conformal.get("method"),
                "calibration_n": raw_conformal.get("calibration_n"),
                "non_exchangeable_warning": bool(
                    raw_conformal.get("non_exchangeable_warning", False)
                ),
                "reference_level": ref_level_num,
                "calibration_coverage": ref_lvl.get("calibration_coverage"),
            }
            if raw_conformal.get("method") == "split_conformal_residual":
                compact_conformal.update(
                    {
                        "half_width": ref_lvl.get("q_hat"),
                        "avg_interval_width": ref_lvl.get("avg_interval_width"),
                        "relative_width_pct": ref_lvl.get("relative_width_pct"),
                    }
                )
            elif raw_conformal.get("method") == "split_conformal_lac":
                compact_conformal.update(
                    {
                        "prob_threshold": ref_lvl.get("prob_threshold"),
                        "avg_set_size": ref_lvl.get("avg_set_size"),
                        "singleton_rate": ref_lvl.get("singleton_rate"),
                        "ambiguous_rate": ref_lvl.get("ambiguous_rate"),
                        "empty_set_rate": ref_lvl.get("empty_set_rate"),
                    }
                )

    summary_payload: dict[str, Any] = {
        "experiment_id": str(experiment.get("id", "")),
        "name": experiment.get("name"),
        "status": experiment.get("status"),
        "task_type": experiment.get("task_type"),
        "split_strategy": config.get("split_strategy", "random"),
        "target_column": experiment.get("target_column"),
        "primary_metric": metrics.get("primary_metric"),
        "cv_folds": cv_folds,
        "cv_metric": metrics.get("cv_metric"),
        "best_model_name": experiment.get("best_model_name") or metrics.get("best_model_name"),
        "baseline_model_name": metrics.get("baseline_model_name"),
        "random_seed": config.get("random_seed", split.get("random_seed")),
        "test_size": config.get("test_size", split.get("test_size")),
        "stratify": config.get("stratify", split.get("stratified")),
        "preprocessing": config.get("preprocessing"),
        "split": split,
        "class_distribution": _as_list(metrics.get("class_distribution"))[:15],
        "models": compact_models,
        "feature_importance_method": metrics.get("feature_importance_method"),
        "feature_importances": compact_importances,
        "warnings": _as_list(metrics.get("warnings"))[:10],
        "disclosure": metrics.get("disclosure"),
    }
    if compact_forecast is not None:
        summary_payload["forecast"] = compact_forecast
    if compact_conformal is not None:
        summary_payload["conformal"] = compact_conformal
    return summary_payload


def build_grounded_summary(
    *,
    dataset: dict[str, Any],
    scope: str,
    profile: dict[str, Any] | None = None,
    eda: dict[str, Any] | None = None,
    experiment: dict[str, Any] | None = None,
    focus_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble a compact, strictly computed summary (never containing raw dataset rows)."""
    schema_json = _as_dict(dataset.get("schema_json"))
    raw_schema_cols = _as_list(schema_json.get("columns"))
    schema_overview = [
        {
            "name": col.get("name"),
            "effective_type": col.get("effective_type"),
            "null_count": col.get("null_count"),
        }
        for col in raw_schema_cols[:_MAX_SUMMARY_COLUMNS]
        if isinstance(col, dict)
    ]

    summary: dict[str, Any] = {
        "scope": scope,
        "dataset": {
            "id": str(dataset.get("id", "")),
            "name": dataset.get("name"),
            "file_type": dataset.get("file_type"),
            "row_count": dataset.get("row_count"),
            "column_count": dataset.get("column_count"),
            "schema_columns": schema_overview,
        },
        "raw_rows_included": False,
    }

    if focus_columns:
        summary["focus_columns"] = [col.strip() for col in focus_columns if col.strip()][:10]
    if profile is not None:
        summary["profile"] = _compact_profile_summary(profile, focus_columns=focus_columns)
    if eda is not None:
        summary["eda"] = _compact_eda_summary(eda, focus_columns=focus_columns)
    if experiment is not None:
        summary["experiment"] = _compact_experiment_summary(experiment)

    return redact_pii_from_grounded_summary(summary)


def build_deterministic_report_payload(
    *,
    report_id: str,
    title: str,
    report_type: str,
    project: dict[str, Any],
    dataset: dict[str, Any],
    profile: dict[str, Any] | None = None,
    eda: dict[str, Any] | None = None,
    experiment: dict[str, Any] | None = None,
    executive_summary: dict[str, Any] | None = None,
    package_versions: dict[str, str] | None = None,
    generated_at: datetime | None = None,
    report_style: str | None = None,
) -> dict[str, Any]:
    """Build the canonical deterministic report payload matching stored backend outputs."""
    timestamp = (generated_at or datetime.now(UTC)).isoformat()
    versions = package_versions or collect_package_versions()
    redacted_sections = redact_pii_from_grounded_summary(
        {
            "profile": _compact_profile_summary(profile) if profile is not None else None,
            "eda": _compact_eda_summary(eda) if eda is not None else None,
            "experiment": (
                _compact_experiment_summary(experiment) if experiment is not None else None
            ),
        }
    )

    payload: dict[str, Any] = {
        "report_id": report_id,
        "title": title,
        "report_type": report_type,
        "report_style": report_style,
        "generated_at": timestamp,
        "project": {
            "id": str(project.get("id", "")),
            "name": project.get("name"),
        },
        "dataset": {
            "id": str(dataset.get("id", "")),
            "name": dataset.get("name"),
            "file_type": dataset.get("file_type"),
            "row_count": dataset.get("row_count"),
            "column_count": dataset.get("column_count"),
            "file_size_bytes": dataset.get("file_size_bytes"),
        },
        "package_versions": versions,
        "executive_summary": executive_summary,
        "profile": redacted_sections.get("profile"),
        "eda": redacted_sections.get("eda"),
        "experiment": redacted_sections.get("experiment"),
    }
    return payload


def export_analysis_to_csv(
    *,
    dataset_name: str,
    profile: dict[str, Any] | None,
    eda: dict[str, Any] | None,
    section: Literal["profile", "eda", "all"] = "all",
) -> str:
    """Export stored profile column stats and/or EDA correlations to CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "section",
            "dataset_name",
            "name",
            "type_or_metric",
            "count_or_value",
            "secondary_value",
            "details",
        ]
    )

    if section in ("profile", "all") and profile is not None:
        summary = _as_dict(profile.get("summary"))
        writer.writerow(
            [
                "profile_summary",
                _safe_csv_cell(dataset_name),
                "dataset_overview",
                "rows_columns_missing_pct_duplicates",
                _safe_csv_cell(summary.get("row_count")),
                _safe_csv_cell(summary.get("column_count")),
                _safe_csv_cell(
                    f"missing_pct={summary.get('total_missing_pct')}; "
                    f"duplicate_rows={summary.get('duplicate_row_count')}"
                ),
            ]
        )
        columns = _as_list(profile.get("columns"))
        for col in columns:
            if not isinstance(col, dict):
                continue
            num_stats = _as_dict(col.get("numeric_stats"))
            details_parts = [
                f"missing={col.get('missing_count')} ({col.get('missing_pct')}%)",
                f"unique={col.get('unique_count')}",
            ]
            if num_stats:
                details_parts.extend(
                    [
                        f"mean={num_stats.get('mean')}",
                        f"median={num_stats.get('median')}",
                        f"std={num_stats.get('std')}",
                        f"iqr_outliers={num_stats.get('outlier_count')}",
                    ]
                )
            writer.writerow(
                [
                    "profile_column",
                    _safe_csv_cell(dataset_name),
                    _safe_csv_cell(col.get("name")),
                    _safe_csv_cell(col.get("effective_type")),
                    _safe_csv_cell(col.get("non_null_count")),
                    _safe_csv_cell(col.get("missing_pct")),
                    _safe_csv_cell("; ".join(details_parts)),
                ]
            )

    if section in ("eda", "all") and eda is not None:
        corr = _as_dict(eda.get("correlation_matrix"))
        pairs = _as_list(corr.get("top_pairs"))
        for pair in pairs:
            if not isinstance(pair, dict):
                continue
            col_x, col_y = _extract_correlation_features(pair)
            if col_x is None and col_y is None:
                continue
            writer.writerow(
                [
                    "eda_correlation",
                    _safe_csv_cell(dataset_name),
                    _safe_csv_cell(
                        f"{col_x or 'Unavailable feature'} vs {col_y or 'Unavailable feature'}"
                    ),
                    "pearson_r",
                    _safe_csv_cell(pair.get("correlation")),
                    _safe_csv_cell(pair.get("abs_correlation")),
                    "Linear association only; does not imply causation.",
                ]
            )

        boxes = _as_list(eda.get("box_plots"))
        for box in boxes:
            if not isinstance(box, dict):
                continue
            writer.writerow(
                [
                    "eda_box_plot",
                    _safe_csv_cell(dataset_name),
                    _safe_csv_cell(box.get("column")),
                    "median_iqr",
                    _safe_csv_cell(box.get("median")),
                    _safe_csv_cell(box.get("outlier_count")),
                    _safe_csv_cell(
                        f"min={box.get('min')}; q25={box.get('q25')}; "
                        f"q75={box.get('q75')}; max={box.get('max')}"
                    ),
                ]
            )

        pii_cols = collect_pii_columns_from_summary({"profile": profile, "eda": eda})
        cats = _as_list(eda.get("categorical_bars"))
        for cat in cats:
            if not isinstance(cat, dict):
                continue
            col_name = str(cat.get("column", ""))
            bars = _as_list(cat.get("bars"))
            for bar in bars:
                if not isinstance(bar, dict):
                    continue
                raw_cat = bar.get("category")
                safe_cat = (
                    REDACTED_PII_TOKEN
                    if col_name in pii_cols
                    else redact_pii_text(str(raw_cat))
                    if raw_cat is not None
                    else raw_cat
                )
                writer.writerow(
                    [
                        "eda_category",
                        _safe_csv_cell(dataset_name),
                        _safe_csv_cell(col_name),
                        _safe_csv_cell(safe_cat),
                        _safe_csv_cell(bar.get("count")),
                        _safe_csv_cell(bar.get("pct")),
                        _safe_csv_cell(f"unique_count={cat.get('unique_count')}"),
                    ]
                )

    return output.getvalue()


def export_experiment_metrics_to_csv(
    *,
    experiment: dict[str, Any],
    package_versions: dict[str, str] | None = None,
) -> str:
    """Export experiment configuration, seed, and per-model metrics as CSV."""
    versions = package_versions or collect_package_versions()
    config = _as_dict(experiment.get("config_json"))
    metrics = _as_dict(experiment.get("metrics_json"))
    model_rows = _as_list(metrics.get("models"))

    metric_keys: list[str] = []
    seen_keys: set[str] = set()
    for row in model_rows:
        if not isinstance(row, dict):
            continue
        row_metrics = _as_dict(row.get("metrics"))
        for key, val in row_metrics.items():
            if key not in seen_keys and (isinstance(val, (int, float, str, bool)) or val is None):
                seen_keys.add(key)
                metric_keys.append(key)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "experiment_id",
            "experiment_name",
            "dataset_id",
            "task_type",
            "target_column",
            "random_seed",
            "test_size",
            "model_name",
            "display_name",
            "is_baseline",
            "is_best_model",
            "sklearn_version",
            *metric_keys,
        ]
    )

    best_name = experiment.get("best_model_name") or metrics.get("best_model_name")
    for row in model_rows:
        if not isinstance(row, dict):
            continue
        row_metrics = _as_dict(row.get("metrics"))
        model_name = row.get("model_name")
        writer.writerow(
            [
                _safe_csv_cell(experiment.get("id")),
                _safe_csv_cell(experiment.get("name")),
                _safe_csv_cell(experiment.get("dataset_id")),
                _safe_csv_cell(experiment.get("task_type")),
                _safe_csv_cell(experiment.get("target_column")),
                _safe_csv_cell(config.get("random_seed")),
                _safe_csv_cell(config.get("test_size")),
                _safe_csv_cell(model_name),
                _safe_csv_cell(row.get("display_name")),
                _safe_csv_cell(bool(row.get("is_baseline", False))),
                _safe_csv_cell(model_name == best_name),
                _safe_csv_cell(versions.get("scikit-learn")),
                *[_safe_csv_cell(row_metrics.get(key)) for key in metric_keys],
            ]
        )

    return output.getvalue()
