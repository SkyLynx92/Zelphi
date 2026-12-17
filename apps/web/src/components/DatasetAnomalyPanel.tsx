"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { useTheme } from "@/components/ThemeProvider";
import {
  exportAnomalyCsv,
  listPreprocessingConfigs,
  runDatasetAnomalyDetection,
  type AnomalyContamination,
  type AnomalyRunRequestInput,
  type AnomalyRunResponse,
  type ColumnSchemaItem,
  type PreprocessingConfigRecord,
} from "@/lib/api";
import { getChartTheme } from "@/lib/theme";

const INLIER_COLOR = "#10B981";
const ANOMALY_COLOR = "#F59E0B";

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function formatCellValue(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") {
    return Number.isInteger(value)
      ? value.toLocaleString()
      : value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  }
  return String(value);
}

function AnomalyScatterTooltip({
  active,
  payload,
  isDark,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{
    payload?: {
      x: number;
      y: number;
      is_anomaly: boolean;
      anomaly_score: number;
      row_index: number;
    };
  }>;
  isDark: boolean;
}) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }
  const point = payload[0]?.payload;
  if (!point) {
    return null;
  }

  const label = point.is_anomaly ? "Anomaly Flagged" : "Inlier";
  const dotColor = point.is_anomaly ? ANOMALY_COLOR : INLIER_COLOR;
  const bg = isDark ? "#171717" : "#FCFBF8";
  const border = isDark ? "#2E2E2E" : "#E4DFD3";
  const primaryText = isDark ? "#F5F5F4" : "#1F1E1B";
  const secondaryText = isDark ? "#E5E7EB" : "#5E5A50";

  return (
    <div
      style={{
        backgroundColor: bg,
        border: `1px solid ${border}`,
        borderRadius: "0.5rem",
        color: primaryText,
        padding: "0.5rem 0.75rem",
        fontSize: "12px",
        boxShadow: "0 8px 20px rgba(0, 0, 0, 0.25)",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "0.375rem",
          fontWeight: 600,
          color: primaryText,
          marginBottom: "0.25rem",
        }}
      >
        <span
          aria-hidden="true"
          style={{
            display: "inline-block",
            width: "8px",
            height: "8px",
            borderRadius: "9999px",
            backgroundColor: dotColor,
          }}
        />
        <span>{label}</span>
      </div>
      <div style={{ color: secondaryText, lineHeight: 1.5 }}>
        <div>Row #{point.row_index + 1}</div>
        <div>Anomaly Score: {point.anomaly_score.toFixed(4)}</div>
        <div>SVD 1: {point.x.toFixed(4)}</div>
        <div>SVD 2: {point.y.toFixed(4)}</div>
      </div>
    </div>
  );
}

export function DatasetAnomalyPanel({
  datasetId,
  accessToken,
  columns,
}: {
  datasetId: string;
  accessToken: string;
  columns: ColumnSchemaItem[];
}) {
  const { resolvedTheme } = useTheme();
  const chartTheme = getChartTheme(resolvedTheme);

  const eligibleColumns = useMemo(
    () => columns.filter((col) => col.effective_type !== "datetime" && col.effective_type !== "text"),
    [columns],
  );

  const [prepConfigs, setPrepConfigs] = useState<PreprocessingConfigRecord[]>([]);
  const [selectedPrepId, setSelectedPrepId] = useState<string>("__inline__");
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>(() =>
    eligibleColumns.map((col) => col.name),
  );
  const [contaminationOption, setContaminationOption] = useState<string>("auto");
  const [numericScaling, setNumericScaling] = useState<"standard" | "minmax" | "robust">("robust");
  const [randomSeed, setRandomSeed] = useState<number>(42);

  const [running, setRunning] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [result, setResult] = useState<AnomalyRunResponse | null>(null);
  const [lastPayload, setLastPayload] = useState<AnomalyRunRequestInput | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  useEffect(() => {
    setSelectedFeatures((prev) => {
      if (prev.length === 0 && eligibleColumns.length > 0) {
        return eligibleColumns.map((col) => col.name);
      }
      const allowed = new Set(eligibleColumns.map((col) => col.name));
      const kept = prev.filter((name) => allowed.has(name));
      return kept.length > 0 ? kept : eligibleColumns.map((col) => col.name);
    });
  }, [eligibleColumns]);

  const loadPrepConfigs = useCallback(
    async (signal?: AbortSignal) => {
      try {
        const res = await listPreprocessingConfigs(accessToken, datasetId, signal);
        setPrepConfigs(res.items);
        const defaultCfg = res.items.find((item) => item.is_default);
        if (defaultCfg) {
          setSelectedPrepId((prev) => (prev === "__inline__" ? defaultCfg.id : prev));
        }
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
      }
    },
    [accessToken, datasetId],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadPrepConfigs(controller.signal);
    return () => controller.abort();
  }, [loadPrepConfigs]);

  function handleToggleFeature(colName: string) {
    setSelectedFeatures((prev) =>
      prev.includes(colName) ? prev.filter((item) => item !== colName) : [...prev, colName],
    );
  }

  function buildPayload(): AnomalyRunRequestInput {
    const contamination: AnomalyContamination =
      contaminationOption === "auto" ? "auto" : Number(contaminationOption) || "auto";
    return {
      preprocessing_config_id: selectedPrepId === "__inline__" ? null : selectedPrepId,
      selected_features:
        selectedFeatures.length > 0 && selectedFeatures.length < eligibleColumns.length
          ? selectedFeatures
          : null,
      contamination,
      numeric_scaling: numericScaling,
      random_seed: randomSeed,
    };
  }

  async function handleRunAnomalyDetection() {
    if (eligibleColumns.length > 0 && selectedFeatures.length === 0) {
      setErrorMessage("Select at least one feature column to run anomaly detection.");
      return;
    }
    const payload = buildPayload();
    setRunning(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const response = await runDatasetAnomalyDetection(accessToken, datasetId, payload);
      setResult(response);
      setLastPayload(payload);
      setStatusMessage(
        `Flagged ${response.anomaly_count.toLocaleString()} anomal${
          response.anomaly_count === 1 ? "y" : "ies"
        } (${response.anomaly_rate_pct}%) across ${response.row_count.toLocaleString()} rows.`,
      );
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to run anomaly detection.",
      );
    } finally {
      setRunning(false);
    }
  }

  async function handleDownloadCsv() {
    if (!result) return;
    const payload = lastPayload ?? buildPayload();
    setExporting(true);
    setErrorMessage(null);
    try {
      const { blob, filename } = await exportAnomalyCsv(accessToken, datasetId, payload);
      triggerBlobDownload(blob, filename);
      setStatusMessage(`Downloaded "${filename}".`);
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to export anomaly CSV.",
      );
    } finally {
      setExporting(false);
    }
  }

  const variancePct = result
    ? (
        ((result.explained_variance_ratio[0] ?? 0) + (result.explained_variance_ratio[1] ?? 0)) *
        100
      ).toFixed(1)
    : null;

  const inlierPoints = useMemo(
    () => (result ? result.points.filter((pt) => !pt.is_anomaly) : []),
    [result],
  );
  const anomalyPoints = useMemo(
    () => (result ? result.points.filter((pt) => pt.is_anomaly) : []),
    [result],
  );

  const isDark = resolvedTheme === "dark";
  const tooltipContentStyle = {
    backgroundColor: isDark ? "#171717" : "#FCFBF8",
    borderColor: isDark ? "#2E2E2E" : "#E4DFD3",
    borderRadius: "0.5rem",
    color: isDark ? "#F5F5F4" : "#1F1E1B",
    fontSize: "12px",
  };
  const tooltipTextStyle = {
    color: isDark ? "#F5F5F4" : "#1F1E1B",
  };

  return (
    <section className="space-y-6">
      <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Unsupervised Anomaly Detection &amp; Outlier Scoring
            </h2>
            <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
              Scores unusual rows with <span className="font-mono">IsolationForest</span> on sparse
              preprocessed features and highlights outliers on a 2D{" "}
              <span className="font-mono">TruncatedSVD</span> projection.
            </p>
          </div>
          <span className="rounded-full bg-[#E6F4EC] px-3 py-1 text-xs font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
            IsolationForest · 2D SVD
          </span>
        </div>

        {errorMessage ? (
          <p
            role="alert"
            className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
          >
            {errorMessage}
          </p>
        ) : null}

        {statusMessage ? (
          <p
            role="status"
            className="mt-4 rounded-lg border border-emerald-200 bg-[#E6F4EC] px-3 py-2 text-sm text-emerald-900 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
          >
            {statusMessage}
          </p>
        ) : null}

        <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label
              htmlFor="anomaly-prep-config"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Preprocessing Pipeline
            </label>
            <select
              id="anomaly-prep-config"
              value={selectedPrepId}
              onChange={(e) => setSelectedPrepId(e.target.value)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED]"
            >
              <option value="__inline__">Default Safe Pipeline (median + onehot)</option>
              {prepConfigs.map((cfg) => (
                <option key={cfg.id} value={cfg.id}>
                  {cfg.name} (v{cfg.version}){cfg.is_default ? " [Default]" : ""}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="anomaly-contamination-select"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Contamination
            </label>
            <select
              id="anomaly-contamination-select"
              value={contaminationOption}
              onChange={(e) => setContaminationOption(e.target.value)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED]"
            >
              <option value="auto">Auto</option>
              <option value="0.01">1% (0.01)</option>
              <option value="0.02">2% (0.02)</option>
              <option value="0.05">5% (0.05)</option>
              <option value="0.1">10% (0.10)</option>
              <option value="0.15">15% (0.15)</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="anomaly-scaling"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Numeric Scaling
            </label>
            <select
              id="anomaly-scaling"
              value={numericScaling}
              onChange={(e) =>
                setNumericScaling(e.target.value as "standard" | "minmax" | "robust")
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED]"
            >
              <option value="robust">Robust (IQR)</option>
              <option value="standard">Standard (Z-score)</option>
              <option value="minmax">Min-Max (0–1)</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="anomaly-seed"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Random Seed
            </label>
            <input
              id="anomaly-seed"
              type="number"
              min="0"
              value={randomSeed}
              onChange={(e) => setRandomSeed(Number(e.target.value) || 0)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED]"
            />
          </div>
        </div>

        {eligibleColumns.length > 0 ? (
          <div className="mt-4">
            <p className="text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
              Features Included ({selectedFeatures.length} of {eligibleColumns.length})
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {eligibleColumns.map((col) => (
                <label
                  key={col.name}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[#E4DFD3] bg-[#F0ECE3] px-2.5 py-1 text-xs text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED]"
                >
                  <input
                    type="checkbox"
                    checked={selectedFeatures.includes(col.name)}
                    onChange={() => handleToggleFeature(col.name)}
                    className="accent-[#006239] dark:accent-[#3ECF8E]"
                  />
                  <span>{col.name}</span>
                </label>
              ))}
            </div>
          </div>
        ) : null}

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-[#E4DFD3] pt-4 dark:border-[#262626]">
          <span className="text-xs text-[#5E5A50] dark:text-[#898989]">
            Scores deterministically on up to 5,000 rows while preserving extreme values before
            scoring.
          </span>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!result || exporting || running}
              onClick={() => void handleDownloadCsv()}
              className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3.5 py-2 text-xs font-medium text-[#1F1E1B] transition-colors hover:bg-[#F0ECE3] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED] dark:hover:bg-[#2A2A2A]"
            >
              {exporting ? "Exporting CSV..." : "Download Scored CSV"}
            </button>
            <button
              type="button"
              disabled={running}
              onClick={() => void handleRunAnomalyDetection()}
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
            >
              {running ? "Scanning Anomalies..." : "Run Anomaly Detection"}
            </button>
          </div>
        </div>
      </div>

      {result ? (
        <>
          <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
                Anomalies Flagged
              </dt>
              <dd className="mt-1 font-mono text-lg font-semibold tabular-nums text-amber-600 dark:text-amber-400">
                {result.anomaly_count.toLocaleString()}
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
                Anomaly Rate
              </dt>
              <dd className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                {result.anomaly_rate_pct.toFixed(2)}%
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
                Max Anomaly Score
              </dt>
              <dd className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                {result.max_anomaly_score.toFixed(4)}
              </dd>
              <p className="mt-0.5 font-mono text-[10px] text-[#5E5A50] dark:text-[#898989]">
                Threshold &gt; {result.score_threshold.toFixed(4)}
              </p>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
                2D SVD Variance
              </dt>
              <dd className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#006239] dark:text-[#3ECF8E]">
                {variancePct}%
              </dd>
            </div>
          </dl>

          {result.warnings.length > 0 ? (
            <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
              {result.warnings.map((warn, idx) => (
                <p key={idx}>{warn}</p>
              ))}
            </div>
          ) : null}

          {result.anomaly_count === 0 ? (
            <div
              role="note"
              className="rounded-xl border border-[#E4DFD3] bg-[#F0ECE3] p-4 text-xs text-[#5E5A50] dark:border-[#262626] dark:bg-[#222222] dark:text-[#A1A1A1]"
            >
              No rows crossed the anomaly threshold under{" "}
              <span className="font-mono font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                contamination=&quot;{String(result.contamination)}&quot;
              </span>
              . Try selecting a fixed rate such as{" "}
              <span className="font-mono font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                2%
              </span>{" "}
              or{" "}
              <span className="font-mono font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                5%
              </span>{" "}
              to inspect the highest-scoring tail records.
            </div>
          ) : null}

          <article
            aria-label="2D anomaly scatter plot"
            className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
          >
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                  2D Anomaly Projection (TruncatedSVD)
                </h3>
                <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                  Component 1 vs. Component 2 across {result.feature_count} encoded features.
                </p>
              </div>
              {result.sampled_for_scatter ? (
                <span className="rounded-full border border-[#E4DFD3] bg-[#F0ECE3] px-2.5 py-1 text-xs font-medium text-[#5E5A50] dark:border-[#262626] dark:bg-[#222222] dark:text-[#A1A1A1]">
                  Showing {result.scatter_point_count} of {result.row_count.toLocaleString()} rows
                </span>
              ) : null}
            </div>

            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
                  <CartesianGrid stroke={chartTheme.grid} strokeDasharray="3 3" />
                  <XAxis
                    type="number"
                    dataKey="x"
                    name="SVD 1"
                    stroke={chartTheme.axis}
                    tick={{ fill: chartTheme.tick, fontSize: 11 }}
                  />
                  <YAxis
                    type="number"
                    dataKey="y"
                    name="SVD 2"
                    stroke={chartTheme.axis}
                    tick={{ fill: chartTheme.tick, fontSize: 11 }}
                  />
                  <Tooltip
                    contentStyle={tooltipContentStyle}
                    itemStyle={tooltipTextStyle}
                    labelStyle={tooltipTextStyle}
                    content={<AnomalyScatterTooltip isDark={isDark} />}
                    cursor={{ strokeDasharray: "3 3", stroke: chartTheme.cursorStroke }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Scatter name="Inliers" data={inlierPoints} fill={INLIER_COLOR} />
                  {anomalyPoints.length > 0 ? (
                    <Scatter name="Anomalies" data={anomalyPoints} fill={ANOMALY_COLOR} />
                  ) : null}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </article>

          {result.feature_deviations.length > 0 ? (
            <article className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                Top Deviating Numeric Features
              </h3>
              <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
                Standardized shift comparing flagged anomalies against inliers.
              </p>
              <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {result.feature_deviations.map((dev) => {
                  const sign = dev.z_shift >= 0 ? "+" : "";
                  return (
                    <div
                      key={dev.feature}
                      className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3]/70 p-3 dark:border-[#262626] dark:bg-[#222222]"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-mono text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          {dev.feature}
                        </span>
                        <span
                          className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                            dev.direction === "higher"
                              ? "bg-amber-100 text-amber-900 dark:bg-amber-950/70 dark:text-amber-300"
                              : "bg-sky-100 text-sky-900 dark:bg-sky-950/70 dark:text-sky-300"
                          }`}
                        >
                          {sign}
                          {dev.z_shift.toFixed(2)}σ {dev.direction}
                        </span>
                      </div>
                      <dl className="mt-2 space-y-0.5 text-[11px] text-[#5E5A50] dark:text-[#A1A1A1]">
                        <div className="flex justify-between gap-2">
                          <dt>Anomaly mean</dt>
                          <dd className="font-mono font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                            {dev.anomaly_mean.toLocaleString(undefined, {
                              maximumFractionDigits: 3,
                            })}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt>Inlier mean</dt>
                          <dd className="font-mono">
                            {dev.inlier_mean.toLocaleString(undefined, {
                              maximumFractionDigits: 3,
                            })}
                          </dd>
                        </div>
                      </dl>
                    </div>
                  );
                })}
              </div>
            </article>
          ) : null}

          {result.top_anomalies.length > 0 ? (
            <article className="overflow-hidden rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <div className="border-b border-[#E4DFD3] px-5 py-4 dark:border-[#262626]">
                <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                  Top Anomalous Rows ({result.top_anomalies.length})
                </h3>
                <p className="mt-0.5 text-xs text-[#5E5A50] dark:text-[#898989]">
                  Ranked by descending IsolationForest anomaly score (higher indicates stronger
                  isolation).
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#262626]">
                  <thead className="bg-[#F0ECE3] text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:bg-[#222222] dark:text-[#A1A1A1]">
                    <tr>
                      <th className="whitespace-nowrap px-3 py-2.5">Rank</th>
                      <th className="whitespace-nowrap px-3 py-2.5">Row #</th>
                      <th className="whitespace-nowrap px-3 py-2.5">Anomaly Score</th>
                      {result.display_columns.map((col) => (
                        <th key={col} className="whitespace-nowrap px-3 py-2.5 font-mono">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E4DFD3] text-[#5E5A50] dark:divide-[#262626] dark:text-[#A1A1A1]">
                    {result.top_anomalies.map((row) => (
                      <tr
                        key={row.row_index}
                        className="transition-colors hover:bg-[#F0ECE3]/60 dark:hover:bg-[#222222]/60"
                      >
                        <td className="whitespace-nowrap px-3 py-2.5 font-mono font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          #{row.rank}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2.5 font-mono">
                          {row.row_index + 1}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2.5">
                          <span className="rounded bg-amber-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-900 dark:bg-amber-950/70 dark:text-amber-300">
                            {row.anomaly_score.toFixed(4)}
                          </span>
                        </td>
                        {result.display_columns.map((col) => (
                          <td
                            key={col}
                            className="max-w-[12rem] truncate whitespace-nowrap px-3 py-2.5 font-mono text-[#1F1E1B] dark:text-[#EDEDED]"
                          >
                            {formatCellValue(row.values[col])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          ) : null}
        </>
      ) : null}
    </section>
  );
}
