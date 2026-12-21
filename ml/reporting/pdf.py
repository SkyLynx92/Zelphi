"""Pure-Python deterministic PDF 1.4 renderer for Zelphi analysis and experiment reports."""

import textwrap
from typing import Any

_PAGE_WIDTH = 612
_PAGE_HEIGHT = 792
_MARGIN_LEFT = 48
_MARGIN_TOP = 54
_MARGIN_BOTTOM = 54


def _sanitize_pdf_text(text: str) -> str:
    """Normalize text into printable single-byte ASCII/WinAnsi and escape PDF string delimiters."""
    normalized = (
        text.replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2022", "*")
        .replace("\u00b1", "+/-")
        .replace("\u00b2", "^2")
    )
    ascii_chars = [
        ch if 32 <= ord(ch) <= 126 else " "
        for ch in normalized.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    ]
    cleaned = "".join(ascii_chars)
    return cleaned.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _PdfCanvas:
    """Minimal multi-page PDF 1.4 layout builder using built-in Helvetica Type1 fonts."""

    def __init__(self) -> None:
        self._pages: list[list[str]] = [[]]
        self._y: float = float(_PAGE_HEIGHT - _MARGIN_TOP)

    def _ensure_space(self, needed_height: float) -> None:
        if self._y - needed_height < _MARGIN_BOTTOM:
            self._pages.append([])
            self._y = _PAGE_HEIGHT - _MARGIN_TOP

    def add_heading(self, text: str, *, size: int = 14) -> None:
        self._ensure_space(size + 14)
        self._y -= 6
        escaped = _sanitize_pdf_text(text)
        self._pages[-1].append(
            f"BT /F2 {size} Tf {_MARGIN_LEFT} {self._y:.1f} Td ({escaped}) Tj ET"
        )
        self._y -= size + 6
        self._pages[-1].append(
            f"0.82 0.85 0.90 RG 0.6 w {_MARGIN_LEFT} {self._y + 2:.1f} m "
            f"{_PAGE_WIDTH - _MARGIN_LEFT} {self._y + 2:.1f} l S 0 0 0 RG"
        )
        self._y -= 8

    def add_subheading(self, text: str, *, size: int = 11) -> None:
        self._ensure_space(size + 8)
        escaped = _sanitize_pdf_text(text)
        self._pages[-1].append(
            f"BT /F2 {size} Tf {_MARGIN_LEFT} {self._y:.1f} Td ({escaped}) Tj ET"
        )
        self._y -= size + 5

    def add_paragraph(
        self,
        text: str,
        *,
        size: int = 10,
        indent: int = 0,
        bold: bool = False,
    ) -> None:
        max_chars = max(40, int((_PAGE_WIDTH - (2 * _MARGIN_LEFT) - indent) / (size * 0.52)))
        lines = textwrap.wrap(text.strip(), width=max_chars) or [""]
        font = "/F2" if bold else "/F1"
        line_height = size + 4
        for line in lines:
            self._ensure_space(line_height)
            escaped = _sanitize_pdf_text(line)
            self._pages[-1].append(
                f"BT {font} {size} Tf {_MARGIN_LEFT + indent} {self._y:.1f} Td ({escaped}) Tj ET"
            )
            self._y -= line_height
        self._y -= 2

    def add_bullet(self, text: str, *, size: int = 10) -> None:
        max_chars = max(36, int((_PAGE_WIDTH - (2 * _MARGIN_LEFT) - 14) / (size * 0.52)))
        lines = textwrap.wrap(text.strip(), width=max_chars) or [""]
        line_height = size + 4
        for idx, line in enumerate(lines):
            self._ensure_space(line_height)
            prefix = "* " if idx == 0 else "  "
            escaped = _sanitize_pdf_text(f"{prefix}{line}")
            self._pages[-1].append(
                f"BT /F1 {size} Tf {_MARGIN_LEFT + 8} {self._y:.1f} Td ({escaped}) Tj ET"
            )
            self._y -= line_height

    def add_spacer(self, height: float = 8) -> None:
        self._y -= height
        if self._y < _MARGIN_BOTTOM:
            self._pages.append([])
            self._y = _PAGE_HEIGHT - _MARGIN_TOP

    def build_bytes(self) -> bytes:
        total_pages = len(self._pages)
        page_streams: list[bytes] = []
        for idx, commands in enumerate(self._pages, start=1):
            footer = _sanitize_pdf_text(f"Zelphi Report  |  Page {idx} of {total_pages}")
            footer_cmd = f"BT /F1 8 Tf {_MARGIN_LEFT} 28 Td ({footer}) Tj ET"
            stream_text = "\n".join([*commands, footer_cmd]) + "\n"
            page_streams.append(stream_text.encode("latin-1", errors="replace"))

        # Object numbers:
        # 1: Catalog, 2: Pages, 3: Helvetica (/F1), 4: Helvetica-Bold (/F2),
        # then for each page i: (5 + 2*i) = Page, (6 + 2*i) = Content stream
        objects: list[bytes] = []
        page_ids = [5 + (2 * i) for i in range(total_pages)]
        kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)

        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(
            f"<< /Type /Pages /Kids [{kids_str}] /Count {total_pages} >>".encode("ascii")
        )
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

        for idx, stream_bytes in enumerate(page_streams):
            content_id = 6 + (2 * idx)
            page_dict = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_PAGE_WIDTH} {_PAGE_HEIGHT}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
            objects.append(page_dict)
            content_obj = (
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"endstream"
            )
            objects.append(content_obj)

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for obj_num, obj_body in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
            out.extend(obj_body)
            out.extend(b"\nendobj\n")

        xref_offset = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

        out.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                f"startxref\n{xref_offset}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(out)


def _format_scalar(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


_REPORT_STYLE_LABELS: dict[str, str] = {
    "executive": "Executive",
    "technical": "Technical",
    "concise": "Concise",
    "stakeholder": "Stakeholder",
}


def _resolve_style_label(raw_style: Any) -> str | None:
    if not isinstance(raw_style, str):
        return None
    cleaned = raw_style.strip()
    if not cleaned:
        return None
    return _REPORT_STYLE_LABELS.get(cleaned.lower(), cleaned.title())


def render_report_pdf(report_payload: dict[str, Any]) -> bytes:
    """Render a deterministic Zelphi report payload as PDF 1.4 bytes."""
    canvas = _PdfCanvas()

    title = str(report_payload.get("title") or "Zelphi Analysis Report")
    project = report_payload.get("project") or {}
    dataset = report_payload.get("dataset") or {}
    versions = report_payload.get("package_versions") or {}
    style_label = _resolve_style_label(report_payload.get("report_style"))

    canvas.add_heading(title, size=16)
    meta_parts = [
        f"Report ID: {report_payload.get('report_id', 'N/A')}",
        f"Type: {report_payload.get('report_type', 'full')}",
    ]
    if style_label:
        meta_parts.append(f"Style: {style_label}")
    meta_parts.append(f"Generated (UTC): {report_payload.get('generated_at', 'N/A')}")
    canvas.add_paragraph(" | ".join(meta_parts), size=9)
    canvas.add_paragraph(
        f"Project: {project.get('name', 'N/A')} ({project.get('id', 'N/A')})",
        size=10,
    )
    canvas.add_paragraph(
        f"Dataset: {dataset.get('name', 'N/A')} ({dataset.get('id', 'N/A')}) | "
        f"Format: {str(dataset.get('file_type', 'N/A')).upper()} | "
        f"Rows: {dataset.get('row_count', 'N/A')} | Columns: {dataset.get('column_count', 'N/A')}",
        size=10,
    )
    if isinstance(versions, dict) and versions:
        version_line = ", ".join(
            f"{'zelphi' if str(k).lower() == 'dataforge' else k}={v}" for k, v in versions.items()
        )
        canvas.add_paragraph(f"Environment Versions: {version_line}", size=9)

    exec_summary = report_payload.get("executive_summary")
    if isinstance(exec_summary, dict):
        is_ai = bool(exec_summary.get("is_ai_assisted"))
        heading = (
            "AI-Assisted Executive Summary"
            if is_ai
            else "Deterministic Executive Summary (AI Unavailable Fallback)"
        )
        canvas.add_heading(heading, size=13)
        attribution = (
            "AI-Assisted Explanation (Grounded in Computed Results)"
            if is_ai
            else "Deterministic Fallback Summary (Computed Without AI)"
        )
        canvas.add_paragraph(attribution, size=9, bold=True)
        if style_label and is_ai:
            canvas.add_paragraph(f"Summary Style: {style_label}", size=9)
        narrative = str(exec_summary.get("narrative") or "").strip()
        if narrative:
            canvas.add_paragraph(narrative, size=10)
        key_points = exec_summary.get("key_points")
        if isinstance(key_points, list) and key_points:
            canvas.add_subheading("Key Points", size=10)
            for point in key_points[:8]:
                canvas.add_bullet(str(point), size=9)
        caveats = exec_summary.get("caveats")
        if isinstance(caveats, list) and caveats:
            canvas.add_subheading("Caveats & Uncertainty", size=10)
            for caveat in caveats[:6]:
                canvas.add_bullet(str(caveat), size=9)

    profile = report_payload.get("profile")
    if isinstance(profile, dict):
        canvas.add_heading("Dataset Profiling Summary", size=13)
        canvas.add_paragraph(
            f"Rows: {profile.get('row_count', 'N/A')} | "
            f"Columns: {profile.get('column_count', 'N/A')} | "
            f"Duplicate Rows: {profile.get('duplicate_row_count', 0)} "
            f"({profile.get('duplicate_row_pct', 0)}%) | "
            f"Total Missing Cells: {profile.get('total_missing_cells', 0)} "
            f"({profile.get('total_missing_pct', 0)}%)",
            size=10,
        )
        cols = profile.get("columns")
        if isinstance(cols, list) and cols:
            canvas.add_subheading("Column Quality & Summary Statistics", size=10)
            for col in cols[:20]:
                if not isinstance(col, dict):
                    continue
                line = (
                    f"{col.get('name')} [{col.get('effective_type')}]: "
                    f"missing={col.get('missing_count')} ({col.get('missing_pct')}%), "
                    f"unique={col.get('unique_count')}"
                )
                num_stats = col.get("numeric_stats")
                if isinstance(num_stats, dict):
                    line += (
                        f", mean={_format_scalar(num_stats.get('mean'))}, "
                        f"median={_format_scalar(num_stats.get('median'))}, "
                        f"std={_format_scalar(num_stats.get('std'))}, "
                        f"outliers={num_stats.get('outlier_count', 0)}"
                    )
                canvas.add_bullet(line, size=9)

    eda = report_payload.get("eda")
    if isinstance(eda, dict):
        canvas.add_heading("Exploratory Data Analysis (EDA)", size=13)
        canvas.add_paragraph(
            f"Analyzed Rows: {eda.get('analyzed_row_count', 'N/A')} of "
            f"{eda.get('total_row_count', 'N/A')} | "
            f"Sampled: {'Yes' if eda.get('sampled') else 'No'}",
            size=10,
        )
        corr_note = eda.get("correlation_note")
        if corr_note:
            canvas.add_paragraph(f"Note: {corr_note}", size=9)
        top_corr = eda.get("top_correlations")
        if isinstance(top_corr, list) and top_corr:
            canvas.add_subheading("Top Linear Correlations (Pearson)", size=10)
            rendered_pairs = 0
            for pair in top_corr[:10]:
                if not isinstance(pair, dict):
                    continue
                raw_x = pair.get("x") or pair.get("column_x") or pair.get("feature_x")
                raw_y = pair.get("y") or pair.get("column_y") or pair.get("feature_y")
                col_x = raw_x.strip() if isinstance(raw_x, str) and raw_x.strip() else None
                col_y = raw_y.strip() if isinstance(raw_y, str) and raw_y.strip() else None
                if col_x is None and col_y is None:
                    continue
                label_x = col_x or "Unavailable feature"
                label_y = col_y or "Unavailable feature"
                canvas.add_bullet(
                    f"{label_x} vs {label_y}: r = {_format_scalar(pair.get('correlation'))}",
                    size=9,
                )
                rendered_pairs += 1
            if rendered_pairs == 0:
                canvas.add_paragraph("No valid feature correlation pairs available.", size=9)
        boxes = eda.get("box_plot_summaries")
        if isinstance(boxes, list) and boxes:
            canvas.add_subheading("Numeric Distribution Quartiles", size=10)
            for box in boxes[:12]:
                if not isinstance(box, dict):
                    continue
                canvas.add_bullet(
                    f"{box.get('column')}: min={_format_scalar(box.get('min'))}, "
                    f"q25={_format_scalar(box.get('q25'))}, "
                    f"median={_format_scalar(box.get('median'))}, "
                    f"q75={_format_scalar(box.get('q75'))}, "
                    f"max={_format_scalar(box.get('max'))}, "
                    f"outliers={box.get('outlier_count', 0)}",
                    size=9,
                )

    experiment = report_payload.get("experiment")
    if isinstance(experiment, dict):
        canvas.add_heading("ML Experiment Configuration & Evaluation", size=13)
        exp_name = experiment.get("name", "N/A")
        exp_id = experiment.get("experiment_id", "N/A")
        canvas.add_paragraph(
            f"Experiment: {exp_name} ({exp_id})",
            size=10,
            bold=True,
        )
        canvas.add_paragraph(
            f"Task: {experiment.get('task_type', 'N/A')} | "
            f"Target: {experiment.get('target_column', 'N/A')} | "
            f"Primary Metric: {experiment.get('primary_metric', 'N/A')} | "
            f"Best Model: {experiment.get('best_model_name', 'N/A')}",
            size=10,
        )
        canvas.add_paragraph(
            f"Reproducibility: random_seed={experiment.get('random_seed', 'N/A')} | "
            f"test_size={experiment.get('test_size', 'N/A')} | "
            f"stratify={experiment.get('stratify', 'N/A')}",
            size=9,
        )
        split = experiment.get("split")
        if isinstance(split, dict):
            canvas.add_paragraph(
                f"Split: train_rows={split.get('train_rows', 'N/A')}, "
                f"test_rows={split.get('test_rows', 'N/A')}, "
                f"fitted_on_train_only={split.get('fitted_on_train_only', True)}",
                size=9,
            )
        models = experiment.get("models")
        if isinstance(models, list) and models:
            canvas.add_subheading("Held-Out Test Metrics (vs. Baseline)", size=10)
            for row in models:
                if not isinstance(row, dict):
                    continue
                raw_metrics = row.get("metrics")
                row_metrics: dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
                metric_parts = [
                    f"{k}={_format_scalar(v)}"
                    for k, v in row_metrics.items()
                    if v is not None and not isinstance(v, (dict, list))
                ]
                tag = " [BASELINE]" if row.get("is_baseline") else ""
                canvas.add_bullet(
                    f"{row.get('display_name') or row.get('model_name')}{tag}: "
                    + ", ".join(metric_parts[:8]),
                    size=9,
                )
        conformal = experiment.get("conformal")
        if isinstance(conformal, dict):
            lvl_pct = int(round(float(conformal.get("reference_level") or 0.9) * 100))
            cal_n = conformal.get("calibration_n", "N/A")
            cov = conformal.get("calibration_coverage")
            cov_text = (
                f"{round(float(cov) * 100.0, 1)}%" if isinstance(cov, (int, float)) else "N/A"
            )
            canvas.add_subheading("Split-Conformal Uncertainty Calibration", size=10)
            if conformal.get("method") == "split_conformal_residual":
                summary_line = (
                    f"{lvl_pct}% confidence level (n={cal_n}): "
                    f"+/-{_format_scalar(conformal.get('half_width'))} interval half-width | "
                    f"Calibration coverage: {cov_text}."
                )
            else:
                sing_rate = conformal.get("singleton_rate")
                amb_rate = conformal.get("ambiguous_rate") or 0.0
                emp_rate = conformal.get("empty_set_rate") or 0.0
                sing_pct = (
                    f"{round(float(sing_rate) * 100.0, 1)}%"
                    if isinstance(sing_rate, (int, float))
                    else "N/A"
                )
                rev_pct = (
                    f"{round((float(amb_rate) + float(emp_rate)) * 100.0, 1)}%"
                    if isinstance(amb_rate, (int, float)) and isinstance(emp_rate, (int, float))
                    else "N/A"
                )
                summary_line = (
                    f"{lvl_pct}% confidence level (n={cal_n}): "
                    f"Avg set size={_format_scalar(conformal.get('avg_set_size'))} | "
                    f"Singletons={sing_pct} | Flagged for review={rev_pct} | Coverage={cov_text}."
                )
            if conformal.get("non_exchangeable_warning"):
                summary_line += (
                    " Note: chronological time-series residuals relax i.i.d. exchangeability."
                )
            canvas.add_paragraph(summary_line, size=9)
        disclosure = experiment.get("disclosure")
        if disclosure:
            canvas.add_paragraph(f"Disclosure: {disclosure}", size=9)

    canvas.add_spacer(6)
    canvas.add_paragraph(
        "Serialized Python model artifacts (.joblib) must only be loaded from trusted sources "
        "and compatible Python/scikit-learn environments.",
        size=8,
    )
    return canvas.build_bytes()
