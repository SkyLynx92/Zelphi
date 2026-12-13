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
  exportClusteredCsv,
  listPreprocessingConfigs,
  runDatasetClustering,
  type ClusteringRunRequestInput,
  type ClusteringRunResponse,
  type ColumnSchemaItem,
  type PreprocessingConfigRecord,
} from "@/lib/api";
import { getChartTheme } from "@/lib/theme";

const CLUSTER_COLORS = [
  "#10B981", // Emerald
  "#EAB308", // Gold
  "#38BDF8", // Sky
  "#A855F7", // Violet
  "#F97316", // Coral / Orange
  "#14B8A6", // Teal
  "#6366F1", // Indigo
  "#F43F5E", // Rose
] as const;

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

function ClusterScatterTooltip({
  active,
  payload,
  isDark,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{
    name?: string;
    color?: string;
    payload?: { x: number; y: number; cluster_id: number; row_index: number };
  }>;
  isDark: boolean;
}) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }
  const first = payload[0];
  const point = first?.payload;
  if (!point) {
    return null;
  }
  const clusterLabel = `Cluster ${point.cluster_id + 1}`;
  const dotColor = CLUSTER_COLORS[point.cluster_id % CLUSTER_COLORS.length] ?? "#10B981";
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
        <span>{clusterLabel}</span>
      </div>
      <div style={{ color: secondaryText, lineHeight: 1.5 }}>
        <div>SVD 1: {point.x.toFixed(4)}</div>
        <div>SVD 2: {point.y.toFixed(4)}</div>
        <div>Row #{point.row_index + 1}</div>
      </div>
    </div>
  );
}

export function DatasetClusteringPanel({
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
  const [clusterOption, setClusterOption] = useState<string>("3");
  const [numericScaling, setNumericScaling] = useState<"standard" | "minmax" | "robust">("standard");
  const [randomSeed, setRandomSeed] = useState<number>(42);

  const [running, setRunning] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [result, setResult] = useState<ClusteringRunResponse | null>(null);
  const [lastPayload, setLastPayload] = useState<ClusteringRunRequestInput | null>(null);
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

  function buildPayload(): ClusteringRunRequestInput {
    const isAuto = clusterOption === "auto";
    return {
      preprocessing_config_id: selectedPrepId === "__inline__" ? null : selectedPrepId,
      selected_features:
        selectedFeatures.length > 0 && selectedFeatures.length < eligibleColumns.length
          ? selectedFeatures
          : null,
      n_clusters: isAuto ? 3 : Number(clusterOption) || 3,
      auto_k: isAuto,
      numeric_scaling: numericScaling,
      random_seed: randomSeed,
    };
  }

  async function handleRunClustering() {
    if (eligibleColumns.length > 0 && selectedFeatures.length === 0) {
      setErrorMessage("Select at least one feature column to run clustering.");
      return;
    }
    const payload = buildPayload();
    setRunning(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const response = await runDatasetClustering(accessToken, datasetId, payload);
      setResult(response);
      setLastPayload(payload);
      setStatusMessage(
        `Discovered ${response.n_clusters} clusters across ${response.row_count.toLocaleString()} rows.`,
      );
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to run clustering.");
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
      const { blob, filename } = await exportClusteredCsv(accessToken, datasetId, payload);
      triggerBlobDownload(blob, filename);
      setStatusMessage(`Downloaded "${filename}".`);
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to export clustered CSV.",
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
      <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Unsupervised Clustering &amp; Segmentation
            </h2>
            <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
              Segments rows with <span className="font-mono">MiniBatchKMeans</span> on sparse
              preprocessed features and projects segments onto 2D components via{" "}
              <span className="font-mono">TruncatedSVD</span>.
            </p>
          </div>
          <span className="rounded-full bg-[#E6F4EC] px-3 py-1 text-xs font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
            MiniBatchKMeans · 2D SVD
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
              htmlFor="cluster-prep-config"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Preprocessing Pipeline
            </label>
            <select
              id="cluster-prep-config"
              value={selectedPrepId}
              onChange={(e) => setSelectedPrepId(e.target.value)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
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
              htmlFor="cluster-k-select"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Clusters (k)
            </label>
            <select
              id="cluster-k-select"
              value={clusterOption}
              onChange={(e) => setClusterOption(e.target.value)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="auto">Auto (2–6)</option>
              {[2, 3, 4, 5, 6, 7, 8].map((k) => (
                <option key={k} value={String(k)}>
                  {k} Clusters
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="cluster-scaling"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Numeric Scaling
            </label>
            <select
              id="cluster-scaling"
              value={numericScaling}
              onChange={(e) =>
                setNumericScaling(e.target.value as "standard" | "minmax" | "robust")
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="standard">Standard (Z-score)</option>
              <option value="minmax">Min-Max (0–1)</option>
              <option value="robust">Robust (IQR)</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="cluster-seed"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Random Seed
            </label>
            <input
              id="cluster-seed"
              type="number"
              min="0"
              value={randomSeed}
              onChange={(e) => setRandomSeed(Number(e.target.value) || 0)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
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
                  className="inline-flex items-center gap-1.5 rounded-md border border-[#E4DFD3] bg-[#F0ECE3] px-2.5 py-1 text-xs text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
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

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]">
          <span className="text-xs text-[#5E5A50] dark:text-[#898989]">
            Runs deterministically on up to 5,000 cleaned rows without modifying the original
            dataset.
          </span>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!result || exporting || running}
              onClick={() => void handleDownloadCsv()}
              className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3.5 py-2 text-xs font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
            >
              {exporting ? "Exporting CSV..." : "Download Clustered CSV"}
            </button>
            <button
              type="button"
              disabled={running}
              onClick={() => void handleRunClustering()}
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
            >
              {running ? "Clustering..." : "Run Clustering"}
            </button>
          </div>
        </div>
      </div>

      {result ? (
        <>
          <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Chosen k</dt>
              <dd className="mt-1 text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {result.n_clusters}
                {result.auto_k_used ? (
                  <span className="ml-2 rounded bg-[#E6F4EC] px-1.5 py-0.5 text-[10px] font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                    Auto
                  </span>
                ) : null}
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Silhouette Score</dt>
              <dd className="mt-1 text-lg font-semibold text-[#006239] dark:text-[#3ECF8E]">
                {result.silhouette_score !== null ? result.silhouette_score.toFixed(4) : "—"}
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Inertia</dt>
              <dd className="mt-1 text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {result.inertia.toLocaleString(undefined, { maximumFractionDigits: 2 })}
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">2D SVD Variance</dt>
              <dd className="mt-1 text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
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

          <article
            aria-label="2D cluster scatter plot"
            className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
          >
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                  2D Cluster Projection (TruncatedSVD)
                </h3>
                <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                  Component 1 vs. Component 2 across {result.feature_count} encoded features.
                </p>
              </div>
              {result.sampled_for_scatter ? (
                <span className="rounded-full border border-[#E4DFD3] bg-[#F0ECE3] px-2.5 py-1 text-xs font-medium text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#232323] dark:text-[#A1A1A1]">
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
                    content={<ClusterScatterTooltip isDark={isDark} />}
                    cursor={{ strokeDasharray: "3 3", stroke: chartTheme.cursorStroke }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  {result.clusters.map((cluster, idx) => {
                    const clusterPoints = result.points.filter(
                      (pt) => pt.cluster_id === cluster.cluster_id,
                    );
                    const color = CLUSTER_COLORS[idx % CLUSTER_COLORS.length]!;
                    return (
                      <Scatter
                        key={cluster.cluster_id}
                        name={cluster.label}
                        data={clusterPoints}
                        fill={color}
                      />
                    );
                  })}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </article>

          {result.auto_k_used && result.k_scan.length > 0 ? (
            <article className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                Auto-k Silhouette &amp; Inertia Scan
              </h3>
              <div className="mt-3 overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                  <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                    <tr>
                      <th className="px-3 py-2">k</th>
                      <th className="px-3 py-2">Silhouette Score</th>
                      <th className="px-3 py-2">Inertia</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E4DFD3] text-[#5E5A50] dark:divide-[#2A2A2A] dark:text-[#A1A1A1]">
                    {result.k_scan.map((item) => {
                      const isWinner = item.k === result.n_clusters;
                      return (
                        <tr
                          key={item.k}
                          className={
                            isWinner
                              ? "bg-[#E6F4EC]/50 font-semibold text-[#1F1E1B] dark:bg-[#006239]/15 dark:text-[#EDEDED]"
                              : ""
                          }
                        >
                          <td className="px-3 py-2">
                            {item.k}{" "}
                            {isWinner ? (
                              <span className="ml-1 rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] text-emerald-900 dark:bg-[#006239]/30 dark:text-[#3ECF8E]">
                                Selected
                              </span>
                            ) : null}
                          </td>
                          <td className="px-3 py-2">
                            {item.silhouette !== null ? item.silhouette.toFixed(4) : "—"}
                          </td>
                          <td className="px-3 py-2">
                            {item.inertia.toLocaleString(undefined, { maximumFractionDigits: 2 })}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </article>
          ) : null}

          <div className="space-y-3">
            <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Cluster Profiles
            </h3>
            <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
              {result.clusters.map((cluster, idx) => {
                const color = CLUSTER_COLORS[idx % CLUSTER_COLORS.length]!;
                const numEntries = Object.entries(cluster.numeric_means);
                const catEntries = Object.entries(cluster.categorical_modes);
                return (
                  <article
                    key={cluster.cluster_id}
                    className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
                  >
                    <div className="flex items-center justify-between gap-2 border-b border-[#E4DFD3] pb-2.5 dark:border-[#2A2A2A]">
                      <div className="flex items-center gap-2">
                        <span
                          aria-hidden="true"
                          className="inline-block h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: color }}
                        />
                        <h4 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          {cluster.label}
                        </h4>
                      </div>
                      <span className="rounded bg-[#F0ECE3] px-2 py-0.5 text-xs font-medium text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                        {cluster.count.toLocaleString()} rows ({cluster.percentage}%)
                      </span>
                    </div>

                    {numEntries.length > 0 ? (
                      <div className="mt-3">
                        <p className="text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                          Numeric Means
                        </p>
                        <dl className="mt-1 space-y-1 text-xs">
                          {numEntries.map(([col, val]) => (
                            <div key={col} className="flex items-center justify-between gap-2">
                              <dt className="truncate text-[#5E5A50] dark:text-[#A1A1A1]">{col}</dt>
                              <dd className="font-mono font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                                {val !== null ? val.toFixed(2) : "—"}
                              </dd>
                            </div>
                          ))}
                        </dl>
                      </div>
                    ) : null}

                    {catEntries.length > 0 ? (
                      <div className="mt-3">
                        <p className="text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                          Top Categories
                        </p>
                        <dl className="mt-1 space-y-1 text-xs">
                          {catEntries.map(([col, val]) => (
                            <div key={col} className="flex items-center justify-between gap-2">
                              <dt className="truncate text-[#5E5A50] dark:text-[#A1A1A1]">{col}</dt>
                              <dd className="truncate font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                                {val ?? "—"}
                              </dd>
                            </div>
                          ))}
                        </dl>
                      </div>
                    ) : null}
                  </article>
                );
              })}
            </div>
          </div>
        </>
      ) : null}
    </section>
  );
}
