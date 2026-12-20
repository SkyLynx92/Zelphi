"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";

import { useAuth } from "@/components/AuthProvider";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import {
  compareExperiments,
  deleteExperiment,
  exportExperimentMetrics,
  formatModelName,
  listExperiments,
  listProjects,
  type ExperimentCompareResponse,
  type ExperimentRecord,
  type JobStatus,
  type Project,
  type TaskType,
} from "@/lib/api";

type SortBy = "newest" | "metric";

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

function formatMetric(value: unknown): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toFixed(4);
}

function getPrimaryMetricInfo(exp: ExperimentRecord): {
  label: string;
  value: number | null;
} {
  const isClassification = exp.task_type === "classification";
  const label = isClassification ? "F1 (W)" : "RMSE";
  const models = exp.metrics_json?.models ?? [];
  const bestEntry =
    models.find((m) => m.model_name === exp.best_model_name) ??
    models.find((m) => !m.is_baseline) ??
    models[0];
  if (!bestEntry) {
    return { label, value: null };
  }
  const raw = isClassification ? bestEntry.metrics.f1_weighted : bestEntry.metrics.rmse;
  return {
    label,
    value: typeof raw === "number" && !Number.isNaN(raw) ? raw : null,
  };
}

function statusBadgeClass(status: JobStatus): string {
  switch (status) {
    case "succeeded":
      return "bg-emerald-100 text-emerald-900 dark:bg-[#006239]/15 dark:text-[#3ECF8E]";
    case "running":
    case "queued":
      return "bg-emerald-100 text-emerald-900 dark:bg-[#006239]/15 dark:text-[#3ECF8E]";
    case "failed":
      return "bg-rose-100 text-rose-900 dark:bg-rose-950/70 dark:text-rose-200";
    case "cancelled":
    default:
      return "bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]";
  }
}

export function ExperimentsWorkspace() {
  const { user, accessToken, loading: authLoading } = useAuth();

  const [projects, setProjects] = useState<Project[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);

  const [projectFilter, setProjectFilter] = useState<string>("");
  const [taskTypeFilter, setTaskTypeFilter] = useState<"" | TaskType>("");
  const [statusFilter, setStatusFilter] = useState<"" | JobStatus>("");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [sortBy, setSortBy] = useState<SortBy>("newest");

  const [loading, setLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [comparing, setComparing] = useState(false);
  const [comparison, setComparison] = useState<ExperimentCompareResponse | null>(null);
  const [baselineCompareId, setBaselineCompareId] = useState<string>("");

  const [exportingId, setExportingId] = useState<string | null>(null);
  const [experimentToDelete, setExperimentToDelete] = useState<ExperimentRecord | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const loadProjectsList = useCallback(
    async (signal?: AbortSignal) => {
      if (!accessToken) {
        setProjects([]);
        return;
      }
      try {
        const result = await listProjects(accessToken, { includeArchived: true, signal });
        setProjects(result.items);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        // Non-fatal: experiment list still works with fallback project IDs.
      }
    },
    [accessToken],
  );

  const loadExperimentsList = useCallback(
    async (signal?: AbortSignal) => {
      if (!accessToken) {
        setExperiments([]);
        return;
      }
      setLoading(true);
      setErrorMessage(null);
      try {
        const result = await listExperiments(accessToken, {
          projectId: projectFilter || undefined,
          taskType: taskTypeFilter || undefined,
          status: statusFilter || undefined,
          limit: 100,
          signal,
        });
        setExperiments(result.items);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorMessage(error instanceof Error ? error.message : "Failed to load experiments.");
      } finally {
        setLoading(false);
      }
    },
    [accessToken, projectFilter, taskTypeFilter, statusFilter],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadProjectsList(controller.signal);
    return () => controller.abort();
  }, [loadProjectsList]);

  useEffect(() => {
    const controller = new AbortController();
    void loadExperimentsList(controller.signal);
    return () => controller.abort();
  }, [loadExperimentsList]);

  const projectNamesById = useMemo(() => {
    const map = new Map<string, string>();
    for (const proj of projects) {
      map.set(proj.id, proj.name);
    }
    return map;
  }, [projects]);

  const summary = useMemo(() => {
    let succeeded = 0;
    let classification = 0;
    let regression = 0;
    for (const exp of experiments) {
      if (exp.status === "succeeded") succeeded += 1;
      if (exp.task_type === "classification") classification += 1;
      if (exp.task_type === "regression") regression += 1;
    }
    return {
      total: experiments.length,
      succeeded,
      classification,
      regression,
    };
  }, [experiments]);

  const visibleExperiments = useMemo(() => {
    const needle = searchQuery.trim().toLowerCase();
    const filtered = needle
      ? experiments.filter((exp) => {
          const projectName = (projectNamesById.get(exp.project_id) ?? "").toLowerCase();
          return (
            exp.name.toLowerCase().includes(needle) ||
            exp.target_column.toLowerCase().includes(needle) ||
            (exp.best_model_name ?? "").toLowerCase().includes(needle) ||
            projectName.includes(needle)
          );
        })
      : experiments;

    const sorted = [...filtered];
    if (sortBy === "newest") {
      sorted.sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
    } else {
      sorted.sort((a, b) => {
        const metricA = getPrimaryMetricInfo(a).value;
        const metricB = getPrimaryMetricInfo(b).value;
        if (metricA === null && metricB === null) {
          return Date.parse(b.created_at) - Date.parse(a.created_at);
        }
        if (metricA === null) return 1;
        if (metricB === null) return -1;
        if (a.task_type === "regression" && b.task_type === "regression") {
          return metricA - metricB;
        }
        return metricB - metricA;
      });
    }
    return sorted;
  }, [experiments, projectNamesById, searchQuery, sortBy]);

  function toggleCompareId(experimentId: string) {
    setErrorMessage(null);
    setCompareIds((prev) =>
      prev.includes(experimentId)
        ? prev.filter((id) => id !== experimentId)
        : [...prev, experimentId],
    );
  }

  async function handleCompareSelected() {
    if (!accessToken || compareIds.length < 2) return;
    setComparing(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const result = await compareExperiments(accessToken, compareIds);
      setComparison(result);
      setBaselineCompareId(result.items[0]?.experiment_id ?? "");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to compare experiments.");
    } finally {
      setComparing(false);
    }
  }

  async function handleExportMetrics(exp: ExperimentRecord, format: "csv" | "json") {
    if (!accessToken) return;
    setExportingId(exp.id);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const blob = await exportExperimentMetrics(accessToken, exp.id, format);
      const safeName = exp.name.trim().replaceAll(/\s+/g, "_") || exp.id;
      triggerBlobDownload(blob, `${safeName}_metrics.${format}`);
      setStatusMessage(`Exported ${format.toUpperCase()} metrics for "${exp.name}".`);
    } catch (error) {
      setErrorMessage(
        error instanceof Error
          ? error.message
          : `Failed to export ${format.toUpperCase()} metrics.`,
      );
    } finally {
      setExportingId(null);
    }
  }

  async function handleConfirmDelete() {
    if (!accessToken || !experimentToDelete) return;
    const targetId = experimentToDelete.id;
    const targetName = experimentToDelete.name;
    setDeleting(true);
    setDeleteError(null);
    setStatusMessage(null);
    try {
      await deleteExperiment(accessToken, targetId);
      setExperiments((prev) => prev.filter((item) => item.id !== targetId));
      setCompareIds((prev) => prev.filter((id) => id !== targetId));
      setComparison((prev) => {
        if (!prev) return null;
        const remaining = prev.items.filter((item) => item.experiment_id !== targetId);
        if (remaining.length < 2) {
          setBaselineCompareId("");
          return null;
        }
        setBaselineCompareId((cur) =>
          remaining.some((item) => item.experiment_id === cur)
            ? cur
            : (remaining[0]?.experiment_id ?? ""),
        );
        return { ...prev, items: remaining };
      });
      setExperimentToDelete(null);
      setStatusMessage(`Deleted experiment "${targetName}".`);
    } catch (error) {
      setDeleteError(error instanceof Error ? error.message : "Failed to delete experiment.");
    } finally {
      setDeleting(false);
    }
  }

  if (authLoading) {
    return (
      <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
        Checking authentication status…
      </div>
    );
  }

  if (!user || !accessToken) {
    return (
      <section className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
        <h1 className="text-xl font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
          Experiments Hub
        </h1>
        <p className="mt-2 text-sm text-[#5E5A50] dark:text-[#898989]">
          Sign in to inspect, filter, and compare your Zelphi machine learning experiments across
          projects.
        </p>
        <Link
          href="/auth"
          className="mt-4 inline-block rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
        >
          Go to sign in
        </Link>
      </section>
    );
  }

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-[#E4DFD3] pb-5 dark:border-[#262626]">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
            Modeling
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
            Experiments Hub
          </h1>
          <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
            Track, filter, compare, and export trained ML experiments across all of your projects.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={comparing || compareIds.length < 2 || compareIds.length > 10}
            onClick={() => void handleCompareSelected()}
            className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white shadow-sm transition-colors hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
          >
            {comparing ? "Comparing…" : `Compare Selected (${compareIds.length})`}
          </button>
          <Link
            href="/datasets"
            className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-4 py-2 text-xs font-medium text-[#1F1E1B] transition-colors hover:bg-[#F0ECE3] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED] dark:hover:bg-[#2A2A2A]"
          >
            Open Model Lab
          </Link>
        </div>
      </header>

      {errorMessage ? (
        <div
          role="alert"
          className="flex items-start justify-between gap-3 rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
        >
          <span>{errorMessage}</span>
          <button
            type="button"
            aria-label="Dismiss error"
            onClick={() => setErrorMessage(null)}
            className="shrink-0 rounded px-1.5 py-0.5 text-sm font-semibold leading-none text-rose-700 hover:bg-rose-100 dark:text-rose-300 dark:hover:bg-rose-900/60"
          >
            ×
          </button>
        </div>
      ) : null}

      {statusMessage ? (
        <div
          role="status"
          className="rounded-lg border border-emerald-200 bg-[#E6F4EC] p-4 text-sm text-emerald-900 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
        >
          {statusMessage}
        </div>
      ) : null}

      <section aria-label="Experiment summary" className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
          <p className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
            Total Experiments
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
            {summary.total}
          </p>
        </div>
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
          <p className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
            Succeeded
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#006239] dark:text-[#3ECF8E]">
            {summary.succeeded}
          </p>
        </div>
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
          <p className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
            Classification
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
            {summary.classification}
          </p>
        </div>
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
          <p className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
            Regression
          </p>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
            {summary.regression}
          </p>
        </div>
      </section>

      <section
        aria-label="Filter experiments"
        className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
      >
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <div>
            <label
              htmlFor="exp-project-filter"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Project
            </label>
            <select
              id="exp-project-filter"
              value={projectFilter}
              onChange={(e) => setProjectFilter(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] focus:border-[#006239] focus:outline-none dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="">All projects</option>
              {projects.map((proj) => (
                <option key={proj.id} value={proj.id}>
                  {proj.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="exp-task-filter"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Task type
            </label>
            <select
              id="exp-task-filter"
              value={taskTypeFilter}
              onChange={(e) => setTaskTypeFilter(e.target.value as "" | TaskType)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] focus:border-[#006239] focus:outline-none dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="">All tasks</option>
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="exp-status-filter"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Status
            </label>
            <select
              id="exp-status-filter"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as "" | JobStatus)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] focus:border-[#006239] focus:outline-none dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="">All statuses</option>
              <option value="succeeded">Succeeded</option>
              <option value="running">Running</option>
              <option value="queued">Queued</option>
              <option value="failed">Failed</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="exp-search-input"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Search
            </label>
            <input
              id="exp-search-input"
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Name, target, or model…"
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989]"
            />
          </div>

          <div>
            <label
              htmlFor="exp-sort-select"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Sort by
            </label>
            <select
              id="exp-sort-select"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortBy)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] focus:border-[#006239] focus:outline-none dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="newest">Newest first</option>
              <option value="metric">Primary metric</option>
            </select>
          </div>
        </div>
      </section>

      {comparison ? (
        <section
          aria-label="Experiment comparison"
          className="space-y-4 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
        >
          {(() => {
            const baselineItem =
              comparison.items.find((item) => item.experiment_id === baselineCompareId) ??
              comparison.items[0]!;
            const isRegression = comparison.task_type === "regression";
            const metricKey = isRegression ? "rmse" : "f1_weighted";
            const baselineMetricRaw = baselineItem.best_metrics[metricKey];
            const baselineMetricVal =
              typeof baselineMetricRaw === "number" && !Number.isNaN(baselineMetricRaw)
                ? baselineMetricRaw
                : null;

            const experimentsById = new Map(experiments.map((e) => [e.id, e]));
            const resolvedConfigs = comparison.items.map((item) => {
              const summaryCfg = item.config_summary ?? {};
              const localExp = experimentsById.get(item.experiment_id);
              const cvVal =
                summaryCfg.cv_folds !== undefined
                  ? summaryCfg.cv_folds
                  : localExp?.config_json?.cv_folds;
              const scalingVal =
                summaryCfg.numeric_scaling !== undefined
                  ? summaryCfg.numeric_scaling
                  : localExp?.config_json?.preprocessing?.numeric_scaling;
              const imputationVal =
                summaryCfg.numeric_imputation !== undefined
                  ? summaryCfg.numeric_imputation
                  : localExp?.config_json?.preprocessing?.numeric_imputation;
              const encodingVal =
                summaryCfg.categorical_encoding !== undefined
                  ? summaryCfg.categorical_encoding
                  : localExp?.config_json?.preprocessing?.categorical_encoding;
              const outlierVal =
                summaryCfg.outlier_method !== undefined
                  ? summaryCfg.outlier_method
                  : localExp?.config_json?.preprocessing?.outlier_method;
              const selectedFeatures = Array.isArray(summaryCfg.selected_features)
                ? (summaryCfg.selected_features as string[])
                : (localExp?.config_json?.preprocessing?.selected_features ?? null);
              const featuresLabel = Array.isArray(selectedFeatures)
                ? `${selectedFeatures.length} selected (${selectedFeatures.slice(0, 3).join(", ")}${
                    selectedFeatures.length > 3 ? "…" : ""
                  })`
                : "All features";

              const splitStrategyVal =
                summaryCfg.split_strategy !== undefined
                  ? summaryCfg.split_strategy
                  : (localExp?.config_json?.split_strategy ?? "random");
              const timeColVal =
                summaryCfg.time_column !== undefined
                  ? summaryCfg.time_column
                  : (localExp?.config_json?.time_column ?? null);
              const horizonVal =
                summaryCfg.forecast_horizon !== undefined
                  ? summaryCfg.forecast_horizon
                  : localExp?.config_json?.forecast_horizon;
              const isChrono = splitStrategyVal === "chronological";

              return {
                id: item.experiment_id,
                name: item.name,
                model: formatModelName(item.best_model_name),
                split_strategy: isChrono ? "Chronological" : "Random",
                time_column:
                  isChrono && typeof timeColVal === "string" && timeColVal ? timeColVal : "—",
                forecast_horizon:
                  isChrono && typeof horizonVal === "number" ? `${horizonVal} steps` : "—",
                cv_folds:
                  typeof cvVal === "number"
                    ? `${cvVal}-Fold ${isChrono ? "TimeSeriesSplit" : "CV"}`
                    : "Holdout only",
                scaling: typeof scalingVal === "string" ? scalingVal : "—",
                imputation: typeof imputationVal === "string" ? imputationVal : "—",
                encoding: typeof encodingVal === "string" ? encodingVal : "—",
                outliers: typeof outlierVal === "string" ? outlierVal : "—",
                features: featuresLabel,
              };
            });

            const configRows: Array<{
              key: keyof (typeof resolvedConfigs)[number];
              label: string;
            }> = [
              { key: "model", label: "Best Model" },
              { key: "split_strategy", label: "Split Strategy" },
              { key: "time_column", label: "Time Column" },
              { key: "forecast_horizon", label: "Forecast Horizon" },
              { key: "cv_folds", label: "Validation" },
              { key: "scaling", label: "Scaling" },
              { key: "imputation", label: "Imputation" },
              { key: "encoding", label: "Encoding" },
              { key: "outliers", label: "Outliers" },
              { key: "features", label: "Features" },
            ];

            return (
              <>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      Cross-Project Comparison
                    </h2>
                    <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                      Task: {comparison.task_type} · Primary metric: {comparison.primary_metric}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <label className="inline-flex items-center gap-2 text-xs text-[#5E5A50] dark:text-[#A1A1A1]">
                      <span>Baseline Run</span>
                      <select
                        aria-label="Baseline run"
                        value={baselineItem.experiment_id}
                        onChange={(e) => setBaselineCompareId(e.target.value)}
                        className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1 text-xs text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                      >
                        {comparison.items.map((item) => (
                          <option key={item.experiment_id} value={item.experiment_id}>
                            {item.name}
                          </option>
                        ))}
                      </select>
                    </label>
                    <button
                      type="button"
                      onClick={() => {
                        setComparison(null);
                        setBaselineCompareId("");
                      }}
                      className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                    >
                      Clear comparison
                    </button>
                  </div>
                </div>

                <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                  <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                    <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                      <tr>
                        <th className="px-3 py-2">Experiment</th>
                        <th className="px-3 py-2">Target</th>
                        <th className="px-3 py-2">Best Model</th>
                        <th className="px-3 py-2">
                          {isRegression ? "Best RMSE" : "Best F1 (W)"}
                        </th>
                        <th className="px-3 py-2">vs. Baseline</th>
                        <th className="px-3 py-2">
                          {isRegression ? "Baseline RMSE" : "Baseline F1 (W)"}
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E4DFD3] text-[#5E5A50] dark:divide-[#2A2A2A] dark:text-[#A1A1A1]">
                      {comparison.items.map((item) => {
                        const isBaselineRow = item.experiment_id === baselineItem.experiment_id;
                        const itemMetricRaw = item.best_metrics[metricKey];
                        const itemMetricVal =
                          typeof itemMetricRaw === "number" && !Number.isNaN(itemMetricRaw)
                            ? itemMetricRaw
                            : null;
                        const delta =
                          !isBaselineRow && itemMetricVal !== null && baselineMetricVal !== null
                            ? itemMetricVal - baselineMetricVal
                            : null;
                        const isImproved =
                          delta !== null && Math.abs(delta) >= 1e-6
                            ? isRegression
                              ? delta < 0
                              : delta > 0
                            : null;
                        const signedDelta =
                          delta !== null
                            ? `${delta > 0 ? "+" : delta < 0 ? "-" : ""}${Math.abs(delta).toFixed(4)} ${
                                isRegression ? "RMSE" : "F1"
                              }`
                            : "—";

                        return (
                          <tr key={item.experiment_id}>
                            <td className="px-3 py-2 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                              {item.name}
                            </td>
                            <td className="px-3 py-2">{item.target_column}</td>
                            <td className="px-3 py-2">{formatModelName(item.best_model_name)}</td>
                            <td className="px-3 py-2 font-mono font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                              {formatMetric(item.best_metrics[metricKey])}
                            </td>
                            <td className="px-3 py-2 font-mono">
                              {isBaselineRow ? (
                                <span className="rounded-full border border-[#E4DFD3] bg-[#F0ECE3] px-2 py-0.5 text-[11px] font-medium text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#A1A1A1]">
                                  Baseline
                                </span>
                              ) : isImproved === null ? (
                                <span>{signedDelta}</span>
                              ) : (
                                <span
                                  className={`inline-block rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                                    isImproved
                                      ? "border-[#3ECF8E]/35 bg-[#E6F4EC] text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]"
                                      : "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-300"
                                  }`}
                                >
                                  {signedDelta}
                                </span>
                              )}
                            </td>
                            <td className="px-3 py-2 font-mono">
                              {formatMetric(item.baseline_metrics[metricKey])}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div className="space-y-2">
                  <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                    Configuration Diff
                  </p>
                  <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                    <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                      <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                        <tr>
                          <th className="px-3 py-1.5">Setting</th>
                          {resolvedConfigs.map((cfg) => (
                            <th key={cfg.id} className="px-3 py-1.5">
                              {cfg.name}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E4DFD3] text-[#5E5A50] dark:divide-[#2A2A2A] dark:text-[#A1A1A1]">
                        {configRows.map((rowMeta) => {
                          const values = resolvedConfigs.map((cfg) => String(cfg[rowMeta.key]));
                          const hasDiff = new Set(values).size > 1;
                          return (
                            <tr
                              key={rowMeta.key}
                              className={
                                hasDiff ? "bg-amber-50/70 dark:bg-amber-950/25" : undefined
                              }
                            >
                              <td className="whitespace-nowrap px-3 py-1.5 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                                {rowMeta.label}
                                {hasDiff ? (
                                  <span className="ml-1.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-900 dark:bg-amber-900/50 dark:text-amber-200">
                                    Diff
                                  </span>
                                ) : null}
                              </td>
                              {resolvedConfigs.map((cfg) => (
                                <td key={cfg.id} className="px-3 py-1.5 font-mono">
                                  {cfg[rowMeta.key]}
                                </td>
                              ))}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            );
          })()}
        </section>
      ) : null}

      <section
        aria-label="Experiments list"
        className="overflow-hidden rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]"
      >
        {loading ? (
          <p className="p-6 text-sm text-[#5E5A50] dark:text-[#898989]">Loading experiments…</p>
        ) : visibleExperiments.length === 0 ? (
          <div className="p-8 text-center">
            <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl border border-[#E4DFD3] bg-[#F0ECE3] text-[#006239] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#3ECF8E]">
              <svg
                aria-hidden="true"
                viewBox="0 0 20 20"
                fill="none"
                stroke="currentColor"
                strokeWidth={1.75}
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-5 w-5"
              >
                <path d="M7.5 3.25h5M8.5 3.25v4.3l-4.2 6.8a1.25 1.25 0 0 0 1.07 1.9h9.26a1.25 1.25 0 0 0 1.07-1.9l-4.2-6.8v-4.3" />
                <path d="M6.3 12h7.4" />
              </svg>
            </div>
            <p className="text-sm text-[#5E5A50] dark:text-[#898989]">
              {experiments.length === 0
                ? "No experiments match these filters yet. Train a baseline model from any dataset's Model Lab."
                : "No experiments match your current search query."}
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-sm dark:divide-[#262626]">
              <thead className="bg-[#F0ECE3] text-xs font-medium uppercase tracking-wide text-[#5E5A50] dark:bg-[#222222] dark:text-[#A1A1A1]">
                <tr>
                  <th className="px-3 py-2.5">Select</th>
                  <th className="px-3 py-2.5">Experiment</th>
                  <th className="px-3 py-2.5">Task &amp; Target</th>
                  <th className="px-3 py-2.5">Best Model</th>
                  <th className="px-3 py-2.5">Primary Metric</th>
                  <th className="px-3 py-2.5">Status</th>
                  <th className="px-3 py-2.5">Created</th>
                  <th className="px-3 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E4DFD3] text-[#5E5A50] dark:divide-[#262626] dark:text-[#A1A1A1]">
                {visibleExperiments.map((exp) => {
                  const projectName =
                    projectNamesById.get(exp.project_id) ?? `${exp.project_id.slice(0, 8)}…`;
                  const metric = getPrimaryMetricInfo(exp);
                  const createdDate = new Date(exp.created_at).toLocaleDateString();
                  const isSucceeded = exp.status === "succeeded";
                  const rowCvFolds =
                    exp.metrics_json?.cv_folds ??
                    (typeof exp.config_json?.cv_folds === "number"
                      ? exp.config_json.cv_folds
                      : null);
                  return (
                    <tr
                      key={exp.id}
                      className="transition-colors hover:bg-[#F0ECE3]/60 dark:hover:bg-[#222222]/60"
                    >
                      <td className="px-3 py-2.5">
                        <input
                          type="checkbox"
                          disabled={!isSucceeded}
                          title={
                            isSucceeded
                              ? "Select for comparison"
                              : "Only succeeded experiments can be compared"
                          }
                          aria-label={`Compare ${exp.name}`}
                          checked={compareIds.includes(exp.id)}
                          onChange={() => toggleCompareId(exp.id)}
                          className="h-4 w-4 rounded border-[#D6D0C2] accent-[#006239] disabled:cursor-not-allowed disabled:opacity-40 dark:border-[#333333] dark:bg-[#171717] dark:accent-[#3ECF8E]"
                        />
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex flex-wrap items-center gap-1.5 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                          <span>{exp.name}</span>
                          {exp.config_json?.split_strategy === "chronological" ? (
                            <span className="rounded bg-[#E6F4EC] px-1.5 py-0.5 text-[10px] font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                              Forecast
                            </span>
                          ) : null}
                          {rowCvFolds ? (
                            <span className="rounded bg-[#E6F4EC] px-1.5 py-0.5 text-[10px] font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                              {rowCvFolds}-Fold CV
                            </span>
                          ) : null}
                        </div>
                        <div className="mt-0.5 text-xs text-[#5E5A50] dark:text-[#898989]">
                          <Link
                            href={`/projects/${exp.project_id}`}
                            className="font-medium text-[#006239] hover:underline dark:text-[#3ECF8E]"
                          >
                            {projectName}
                          </Link>
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-xs">
                        <span className="capitalize">{exp.task_type}</span> ·{" "}
                        <span className="font-mono text-[#1F1E1B] dark:text-[#EDEDED]">
                          {exp.target_column}
                        </span>
                      </td>
                      <td className="px-3 py-2.5 text-xs">
                        {formatModelName(exp.best_model_name)}
                      </td>
                      <td className="px-3 py-2.5 text-xs">
                        <span className="text-[#5E5A50] dark:text-[#898989]">{metric.label}: </span>
                        <span className="font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          {formatMetric(metric.value)}
                        </span>
                      </td>
                      <td className="px-3 py-2.5">
                        <span
                          className={`inline-block rounded px-2 py-0.5 text-[11px] font-medium uppercase ${statusBadgeClass(exp.status)}`}
                        >
                          {exp.status}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 text-xs text-[#5E5A50] dark:text-[#898989]">
                        {createdDate}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 text-right">
                        <div className="flex flex-nowrap items-center justify-end gap-1 whitespace-nowrap">
                          {isSucceeded && exp.artifact_path ? (
                            <Link
                              href={`/playground?experimentId=${exp.id}`}
                              title="Open Interactive Inference Playground"
                              className="rounded-md border border-[#3ECF8E]/40 bg-[#E6F4EC] px-2 py-1 text-xs font-medium text-[#006239] hover:bg-[#D5ECDF] dark:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#006239]/25"
                            >
                              Predict
                            </Link>
                          ) : (
                            <span
                              aria-disabled="true"
                              title="Only succeeded experiments can run predictions"
                              className="cursor-not-allowed rounded-md border border-[#E4DFD3] bg-[#FCFBF8] px-2 py-1 text-xs font-medium text-[#5E5A50] opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#898989]"
                            >
                              Predict
                            </span>
                          )}
                          <Link
                            href={`/datasets/${exp.dataset_id}`}
                            className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2 py-1 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                          >
                            Model Lab
                          </Link>
                          <button
                            type="button"
                            disabled={!isSucceeded || exportingId === exp.id}
                            title={
                              isSucceeded
                                ? "Export metrics as CSV"
                                : "Only succeeded experiments can be exported"
                            }
                            aria-label={`Export CSV metrics for ${exp.name}`}
                            onClick={() => void handleExportMetrics(exp, "csv")}
                            className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2 py-1 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] disabled:cursor-not-allowed disabled:opacity-40 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                          >
                            CSV
                          </button>
                          <button
                            type="button"
                            disabled={!isSucceeded || exportingId === exp.id}
                            title={
                              isSucceeded
                                ? "Export metrics as JSON"
                                : "Only succeeded experiments can be exported"
                            }
                            aria-label={`Export JSON metrics for ${exp.name}`}
                            onClick={() => void handleExportMetrics(exp, "json")}
                            className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2 py-1 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] disabled:cursor-not-allowed disabled:opacity-40 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                          >
                            JSON
                          </button>
                          <button
                            type="button"
                            aria-label={`Delete ${exp.name}`}
                            onClick={() => {
                              setDeleteError(null);
                              setExperimentToDelete(exp);
                            }}
                            className="rounded-md border border-rose-200 bg-[#FCFBF8] px-2 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 dark:border-rose-800/80 dark:bg-[#171717] dark:text-rose-300 dark:hover:bg-rose-950/60"
                          >
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <ConfirmDialog
        open={experimentToDelete !== null}
        title="Delete this experiment?"
        message={
          experimentToDelete
            ? `Experiment "${experimentToDelete.name}" (${experimentToDelete.task_type} · ${experimentToDelete.target_column}) will be permanently removed.`
            : ""
        }
        supportingText="The experiment history entry and any saved model artifact will be permanently deleted."
        confirmLabel="Delete experiment"
        loadingLabel="Deleting..."
        destructive
        loading={deleting}
        errorMessage={deleteError}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => {
          if (!deleting) {
            setExperimentToDelete(null);
            setDeleteError(null);
          }
        }}
      />
    </div>
  );
}
