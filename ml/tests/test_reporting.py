"""Unit tests for deterministic reporting, grounded summaries, CSV export, and PDF rendering."""

import csv
import io
import re

from ml.reporting.builder import (
    build_deterministic_report_payload,
    build_grounded_summary,
    collect_package_versions,
    export_analysis_to_csv,
    export_experiment_metrics_to_csv,
)
from ml.reporting.pdf import render_report_pdf


def _sample_dataset() -> dict[str, object]:
    return {
        "id": "11111111-1111-1111-1111-111111111111",
        "name": "churn_data.csv",
        "file_type": "csv",
        "row_count": 200,
        "column_count": 4,
        "file_size_bytes": 4096,
        "schema_json": {
            "columns": [
                {"name": "age", "effective_type": "numeric", "null_count": 2},
                {"name": "monthly_spend", "effective_type": "numeric", "null_count": 0},
                {"name": "plan", "effective_type": "categorical", "null_count": 1},
                {"name": "churned", "effective_type": "boolean", "null_count": 0},
            ]
        },
    }


def _sample_profile() -> dict[str, object]:
    return {
        "summary": {
            "row_count": 200,
            "column_count": 4,
            "duplicate_row_count": 3,
            "duplicate_row_pct": 1.5,
            "total_missing_cells": 3,
            "total_missing_pct": 0.38,
            "iqr_multiplier": 1.5,
            "constant_columns": [],
            "potential_id_columns": [],
            "high_missing_columns": [],
        },
        "columns": [
            {
                "name": "age",
                "effective_type": "numeric",
                "non_null_count": 198,
                "missing_count": 2,
                "missing_pct": 1.0,
                "unique_count": 45,
                "cardinality_ratio": 0.2273,
                "is_constant": False,
                "is_potential_id": False,
                "numeric_stats": {
                    "mean": 37.5,
                    "median": 36.0,
                    "std": 10.2,
                    "min": 18.0,
                    "max": 72.0,
                    "q25": 29.0,
                    "q75": 45.0,
                    "iqr": 16.0,
                    "outlier_count": 2,
                    "outlier_pct": 1.01,
                    "skewness": 0.35,
                },
            }
        ],
    }


def _sample_eda() -> dict[str, object]:
    return {
        "total_row_count": 200,
        "analyzed_row_count": 200,
        "sampled": False,
        "numeric_columns": ["age", "monthly_spend"],
        "categorical_columns": ["plan", "churned"],
        "datetime_columns": [],
        "correlation_matrix": {
            "top_pairs": [
                {
                    "column_x": "age",
                    "column_y": "monthly_spend",
                    "correlation": 0.6123,
                    "abs_correlation": 0.6123,
                }
            ],
            "note": "Correlation measures linear association only and does not imply causation.",
        },
        "box_plots": [
            {
                "column": "age",
                "min": 18.0,
                "q25": 29.0,
                "median": 36.0,
                "q75": 45.0,
                "max": 72.0,
                "outlier_count": 2,
            }
        ],
        "categorical_bars": [
            {
                "column": "plan",
                "unique_count": 2,
                "bars": [{"category": "pro", "count": 120, "pct": 60.0}],
            }
        ],
        "scatter_plots": [],
        "time_trends": [],
    }


def _sample_experiment() -> dict[str, object]:
    return {
        "id": "22222222-2222-2222-2222-222222222222",
        "name": "Baseline Churn Model",
        "dataset_id": "11111111-1111-1111-1111-111111111111",
        "status": "succeeded",
        "task_type": "classification",
        "target_column": "churned",
        "best_model_name": "logistic_regression",
        "config_json": {
            "random_seed": 42,
            "test_size": 0.2,
            "stratify": True,
            "preprocessing": {"numeric_scaling": "standard"},
        },
        "metrics_json": {
            "primary_metric": "f1_weighted",
            "best_model_name": "logistic_regression",
            "baseline_model_name": "dummy_classifier",
            "split": {
                "train_rows": 160,
                "test_rows": 40,
                "random_seed": 42,
                "test_size": 0.2,
                "stratified": True,
                "fitted_on_train_only": True,
            },
            "models": [
                {
                    "model_name": "logistic_regression",
                    "display_name": "Logistic Regression",
                    "is_baseline": False,
                    "metrics": {"accuracy": 0.875, "f1_weighted": 0.8712},
                },
                {
                    "model_name": "dummy_classifier",
                    "display_name": "Dummy Classifier",
                    "is_baseline": True,
                    "metrics": {"accuracy": 0.6, "f1_weighted": 0.45},
                },
            ],
            "warnings": [],
            "disclosure": "Evaluated strictly on held-out test rows.",
        },
    }


def test_grounded_summary_excludes_raw_rows_and_preserves_computed_metrics() -> None:
    """Grounded summary stays compact, flags raw_rows_included=False, and retains computed stats."""
    summary = build_grounded_summary(
        dataset=_sample_dataset(),
        scope="experiment",
        profile=_sample_profile(),
        eda=_sample_eda(),
        experiment=_sample_experiment(),
        focus_columns=["age"],
    )
    assert summary["raw_rows_included"] is False
    assert "rows" not in summary["dataset"]
    assert summary["profile"]["duplicate_row_count"] == 3
    assert summary["eda"]["top_correlations"][0]["correlation"] == 0.6123
    assert summary["experiment"]["random_seed"] == 42
    assert summary["experiment"]["models"][0]["metrics"]["f1_weighted"] == 0.8712
    assert summary["experiment"]["cv_folds"] is None
    assert summary["experiment"]["cv_metric"] is None
    assert summary["experiment"]["feature_importances"] == []

    # Verify CV and top-5 compact feature importances are included when present
    exp_with_cv = _sample_experiment()
    exp_with_cv["config_json"]["cv_folds"] = 3  # type: ignore[index]
    exp_metrics = exp_with_cv["metrics_json"]
    exp_metrics["cv_folds"] = 3  # type: ignore[index]
    exp_metrics["cv_metric"] = "f1_weighted"  # type: ignore[index]
    exp_metrics["models"][0]["cv_mean"] = 0.865  # type: ignore[index]
    exp_metrics["models"][0]["cv_std"] = 0.012  # type: ignore[index]
    exp_metrics["feature_importance_method"] = "coefficients"  # type: ignore[index]
    exp_metrics["feature_importances"] = [  # type: ignore[index]
        {"feature": f"f{i}", "importance": 1.0 - i * 0.1, "normalized_importance": 0.3 - i * 0.04}
        for i in range(7)
    ]

    cv_summary = build_grounded_summary(
        dataset=_sample_dataset(),
        scope="experiment",
        experiment=exp_with_cv,
    )
    exp_summary = cv_summary["experiment"]
    assert exp_summary["cv_folds"] == 3
    assert exp_summary["cv_metric"] == "f1_weighted"
    assert exp_summary["models"][0]["cv_mean"] == 0.865
    assert exp_summary["models"][0]["cv_std"] == 0.012
    assert exp_summary["feature_importance_method"] == "coefficients"
    assert len(exp_summary["feature_importances"]) == 5
    assert exp_summary["feature_importances"][0] == {
        "feature": "f0",
        "normalized_importance": 0.3,
    }


def test_deterministic_report_and_pdf_render_exact_stored_results() -> None:
    """Deterministic report payload and PDF include dataset ID, seed, and exact metrics."""
    versions = collect_package_versions()
    assert "python" in versions and "scikit-learn" in versions
    assert "zelphi" in versions and "dataforge" not in versions

    payload = build_deterministic_report_payload(
        report_id="33333333-3333-3333-3333-333333333333",
        title="Churn Report (Special (chars) & Test)",
        report_type="full",
        project={"id": "44444444-4444-4444-4444-444444444444", "name": "Churn Study"},
        dataset=_sample_dataset(),
        profile=_sample_profile(),
        eda=_sample_eda(),
        experiment=_sample_experiment(),
        executive_summary={
            "is_ai_assisted": True,
            "label": "AI-Assisted Explanation",
            "model_name": "openai/gpt-oss-20b",
            "prompt_version": "v1.0.0",
            "narrative": "Logistic Regression reached 0.8712 weighted F1 vs 0.4500 baseline.",
            "key_points": ["Age and monthly_spend show r=0.6123 linear correlation."],
            "caveats": ["Correlation does not imply causation."],
        },
        package_versions=versions,
        report_style="technical",
    )

    assert payload["dataset"]["id"] == "11111111-1111-1111-1111-111111111111"
    assert payload["experiment"]["random_seed"] == 42
    assert payload["package_versions"] == versions
    assert payload["report_style"] == "technical"

    pdf_bytes = render_report_pdf(payload)
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    decoded = pdf_bytes.decode("latin-1")
    extracted = "\n".join(
        m.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
        for m in re.findall(r"\(((?:\\.|[^\\()])*)\) Tj", decoded)
    )
    assert "Style: Technical" in extracted
    assert "Summary Style: Technical" in extracted
    assert "AI-Assisted Executive Summary" in extracted
    assert "AI-Assisted Explanation (Grounded in Computed Results)" in extracted
    assert "Zelphi Report" in extracted
    assert "zelphi=" in extracted
    assert "age vs monthly_spend: r = 0.6123" in extracted
    assert "DataForge" not in decoded
    assert "dataforge" not in decoded.lower()
    assert "openai/gpt-oss-20b" not in decoded
    assert "| Model:" not in decoded
    assert "Source Label:" not in decoded
    assert "Prompt Version:" not in decoded
    assert "groq" not in decoded.lower()
    assert "None vs None" not in extracted
    assert "0.8712" in extracted
    assert "random_seed=42" in extracted
    assert "11111111-1111-1111-1111-111111111111" in extracted


def test_csv_exporters_emit_parseable_rows_and_neutralize_formulas() -> None:
    """CSV exporters preserve computed metrics and neutralize leading formula characters."""
    dataset = _sample_dataset()
    dataset["name"] = "=CMD()"
    analysis_csv = export_analysis_to_csv(
        dataset_name=str(dataset["name"]),
        profile=_sample_profile(),
        eda=_sample_eda(),
        section="all",
    )
    rows = list(csv.reader(io.StringIO(analysis_csv)))
    assert rows[0][0] == "section"
    assert any(row[0] == "profile_column" and row[2] == "age" for row in rows)
    assert any(row[0] == "eda_correlation" and row[4] == "0.6123" for row in rows)
    assert rows[1][1] == "'=CMD()"

    exp_csv = export_experiment_metrics_to_csv(
        experiment=_sample_experiment(),
        package_versions={"scikit-learn": "1.9.1"},
    )
    exp_rows = list(csv.reader(io.StringIO(exp_csv)))
    assert exp_rows[0][:6] == [
        "experiment_id",
        "experiment_name",
        "dataset_id",
        "task_type",
        "target_column",
        "random_seed",
    ]
    assert len(exp_rows) == 3
    assert exp_rows[1][5] == "42"
    assert exp_rows[1][7] == "logistic_regression"


def test_pdf_and_csv_resolve_eda_xy_correlation_keys_and_handle_missing_features() -> None:
    """Real EDA x/y pairs render with feature names; missing pairs never render 'None vs None'."""
    eda_xy = {
        "total_row_count": 100,
        "analyzed_row_count": 100,
        "sampled": False,
        "correlation_matrix": {
            "top_pairs": [
                {"x": "age", "y": "tenure_months", "correlation": 0.7245},
                {"x": "balance", "y": None, "correlation": 0.31},
                {"x": None, "y": None, "correlation": 0.1},
            ],
            "note": "Correlation measures linear association only.",
        },
        "box_plots": [],
        "categorical_bars": [],
        "scatter_plots": [],
        "time_trends": [],
    }
    payload = build_deterministic_report_payload(
        report_id="55555555-5555-5555-5555-555555555555",
        title="",
        report_type="eda",
        project={"id": "p-1", "name": "Demo"},
        dataset=_sample_dataset(),
        eda=eda_xy,
        executive_summary={
            "is_ai_assisted": False,
            "narrative": "Deterministic fallback summary.",
            "key_points": ["Computed locally."],
            "caveats": ["Correlation is not causation."],
        },
        package_versions={"python": "3.12.0", "dataforge": "0.1.0"},
    )

    decoded = render_report_pdf(payload).decode("latin-1")
    extracted = "\n".join(
        m.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
        for m in re.findall(r"\(((?:\\.|[^\\()])*)\) Tj", decoded)
    )
    assert "Zelphi Analysis Report" in extracted
    assert "Zelphi Report" in extracted
    assert "zelphi=0.1.0" in extracted
    assert "dataforge" not in decoded.lower()
    assert "Deterministic Fallback Summary (Computed Without AI)" in extracted
    assert "age vs tenure_months: r = 0.7245" in extracted
    assert "balance vs Unavailable feature: r = 0.3100" in extracted
    assert "None vs None" not in extracted

    csv_text = export_analysis_to_csv(
        dataset_name="demo.csv",
        profile=None,
        eda=eda_xy,
        section="eda",
    )
    assert "age vs tenure_months" in csv_text
    assert "None vs None" not in csv_text
