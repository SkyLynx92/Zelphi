"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { AiExplanationCard } from "@/components/AiExplanationCard";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import { useTheme } from "@/components/ThemeProvider";
import {
  compareExperiments,
  createExperiment,
  deleteExperiment,
  exportExperimentMetrics,
  exportExperimentModel,
  getAnalysisJob,
  getExperiment,
  inspectDatasetTarget,
  listDatasetExperiments,
  listPreprocessingConfigs,
  runExperimentFairnessAudit,
  type ColumnSchemaItem,
  type ConformalConfidenceLevel,
  type ConformalLevelKey,
  type ExperimentCompareResponse,
  type ExperimentRecord,
  type FairnessAuditResponse,
  type PreprocessingConfigRecord,
  type SplitStrategy,
  type TargetInspectResponse,
  type TaskType,
  type TimeCandidateInfo,
} from "@/lib/api";
import { getChartTheme } from "@/lib/theme";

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

const CLASSIFICATION_OPTIONS = [
  { id: "dummy_classifier", label: "Dummy Baseline (Most Frequent)", baseline: true },
  { id: "logistic_regression", label: "Logistic Regression", baseline: false },
  { id: "random_forest_classifier", label: "Random Forest Classifier", baseline: false },
  { id: "hist_gradient_boosting_classifier", label: "HistGradientBoosting Classifier", baseline: false },
  { id: "extra_trees_classifier", label: "Extra Trees Classifier", baseline: false },
  { id: "sgd_classifier", label: "SGD Classifier", baseline: false },
];

const REGRESSION_OPTIONS = [
  { id: "dummy_regressor", label: "Dummy Baseline (Mean)", baseline: true },
  { id: "ridge_regression", label: "Ridge Regression", baseline: false },
  { id: "random_forest_regressor", label: "Random Forest Regressor", baseline: false },
  { id: "hist_gradient_boosting_regressor", label: "HistGradientBoosting Regressor", baseline: false },
  { id: "extra_trees_regressor", label: "Extra Trees Regressor", baseline: false },
  { id: "elastic_net", label: "ElasticNet Regression", baseline: false },
];

function formatMetric(value: unknown): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toFixed(4);
}

function escapeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "";
  const raw = String(value);
  const neutralized = /^[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw;
  if (/[",\n\r]/.test(neutralized)) {
    return `"${neutralized.replaceAll('"', '""')}"`;
  }
  return neutralized;
}

export function DatasetModelLabPanel({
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
  const tooltipContentStyle = {
    backgroundColor: chartTheme.tooltipBackground,
    borderColor: chartTheme.tooltipBorder,
    borderRadius: "0.5rem",
    color: chartTheme.tooltipText,
    fontSize: "12px",
  };
  const tooltipLabelStyle = { color: chartTheme.tooltipLabel, fontWeight: 600 };
  const tooltipItemStyle = { color: chartTheme.tooltipText };
  const [targetColumn, setTargetColumn] = useState<string>(
    columns[columns.length - 1]?.name ?? "",
  );
  const [inspection, setInspection] = useState<TargetInspectResponse | null>(null);
  const [inspecting, setInspecting] = useState(false);

  const [taskType, setTaskType] = useState<TaskType>("classification");
  const [selectedModels, setSelectedModels] = useState<string[]>([
    "dummy_classifier",
    "logistic_regression",
    "random_forest_classifier",
  ]);
  const [experimentName, setExperimentName] = useState("");
  const [selectedPrepId, setSelectedPrepId] = useState<string>("__inline__");
  const [testSize, setTestSize] = useState(0.2);
  const [cvFolds, setCvFolds] = useState<"" | "3" | "5">("");
  const [randomSeed, setRandomSeed] = useState(42);
  const [stratify, setStratify] = useState(true);
  const [splitStrategy, setSplitStrategy] = useState<SplitStrategy>("random");
  const [timeColumn, setTimeColumn] = useState("");
  const [forecastHorizon, setForecastHorizon] = useState(14);
  const [enableLagFeatures, setEnableLagFeatures] = useState(true);

  const [prepConfigs, setPrepConfigs] = useState<PreprocessingConfigRecord[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [activeExperiment, setActiveExperiment] = useState<ExperimentRecord | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [comparison, setComparison] = useState<ExperimentCompareResponse | null>(null);

  const [loadingList, setLoadingList] = useState(false);
  const [training, setTraining] = useState(false);
  const [jobProgress, setJobProgress] = useState<number | null>(null);
  const [comparing, setComparing] = useState(false);
  const [ackModelWarning, setAckModelWarning] = useState(false);
  const [exportingModel, setExportingModel] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [refreshingActive, setRefreshingActive] = useState(false);
  const [selectedThreshold, setSelectedThreshold] = useState(0.5);
  const [fpCost, setFpCost] = useState(1);
  const [fnCost, setFnCost] = useState(5);
  const detailCardRef = useRef<HTMLDivElement | null>(null);
  const [experimentToDelete, setExperimentToDelete] = useState<ExperimentRecord | null>(null);
  const [deletingExperiment, setDeletingExperiment] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const [fairnessSliceColumn, setFairnessSliceColumn] = useState("");
  const [fairnessPositiveLabel, setFairnessPositiveLabel] = useState("");
  const [fairnessReferenceGroup, setFairnessReferenceGroup] = useState("");
  const [fairnessNumBins, setFairnessNumBins] = useState(4);
  const [fairnessResult, setFairnessResult] = useState<FairnessAuditResponse | null>(null);
  const [runningFairness, setRunningFairness] = useState(false);
  const [fairnessError, setFairnessError] = useState<string | null>(null);
  const [conformalLevel, setConformalLevel] = useState<ConformalConfidenceLevel>(0.9);
  const [importanceView, setImportanceView] = useState<"native" | "permutation">("native");

  useEffect(() => {
    if (!targetColumn && columns.length > 0) {
      setTargetColumn(columns[columns.length - 1]?.name ?? "");
    }
  }, [columns, targetColumn]);

  const activeThresholdDefault =
    activeExperiment?.metrics_json?.threshold_curve?.optimal_f1_threshold;
  useEffect(() => {
    setSelectedThreshold(
      typeof activeThresholdDefault === "number" ? activeThresholdDefault : 0.5,
    );
  }, [activeExperiment?.id, activeThresholdDefault]);

  useEffect(() => {
    setFairnessResult(null);
    setFairnessError(null);
    setFairnessPositiveLabel("");
    setFairnessReferenceGroup("");
    const nonTargetCols = columns.filter((col) => col.name !== activeExperiment?.target_column);
    setFairnessSliceColumn(nonTargetCols[0]?.name ?? "");
  }, [activeExperiment?.id, activeExperiment?.target_column, columns]);

  useEffect(() => {
    const levels = activeExperiment?.metrics_json?.conformal?.levels;
    if (levels?.["0.90"]?.available) {
      setConformalLevel(0.9);
    } else if (levels?.["0.80"]?.available) {
      setConformalLevel(0.8);
    } else if (levels?.["0.95"]?.available) {
      setConformalLevel(0.95);
    } else {
      setConformalLevel(0.9);
    }
  }, [activeExperiment?.id, activeExperiment?.metrics_json?.conformal]);

  const availableTimeCandidates = useMemo<TimeCandidateInfo[]>(() => {
    if (inspection?.time_candidates !== undefined) {
      return inspection.time_candidates.filter((item) => item.column !== targetColumn);
    }
    return columns
      .filter((col) => col.effective_type === "datetime" && col.name !== targetColumn)
      .map((col) => ({
        column: col.name,
        valid_ratio: 1,
        unique_timestamps: 0,
        min_timestamp: "",
        max_timestamp: "",
        inferred_frequency: "auto",
        median_step_seconds: 86400,
        regularity_ratio: 1,
        has_duplicates: false,
        duplicate_count: 0,
        panel_warning: null,
      }));
  }, [columns, inspection?.time_candidates, targetColumn]);

  const selectedTimeCandidate = useMemo(
    () => availableTimeCandidates.find((c) => c.column === timeColumn) ?? null,
    [availableTimeCandidates, timeColumn],
  );

  useEffect(() => {
    if (availableTimeCandidates.length === 0) {
      setTimeColumn("");
      if (splitStrategy === "chronological") {
        setSplitStrategy("random");
      }
      return;
    }
    const preferred =
      inspection?.recommended_time_column &&
      availableTimeCandidates.some((c) => c.column === inspection.recommended_time_column)
        ? inspection.recommended_time_column
        : availableTimeCandidates[0]!.column;
    setTimeColumn((prev) =>
      prev && availableTimeCandidates.some((c) => c.column === prev) ? prev : preferred,
    );
  }, [availableTimeCandidates, inspection?.recommended_time_column, splitStrategy]);

  const thresholdOptimizer = useMemo(() => {
    const curve = activeExperiment?.metrics_json?.threshold_curve;
    if (!curve || !curve.points || curve.points.length === 0) {
      return null;
    }
    const safeFp = Number.isFinite(fpCost) && fpCost >= 0 ? fpCost : 0;
    const safeFn = Number.isFinite(fnCost) && fnCost >= 0 ? fnCost : 0;

    let activePoint = curve.points[0]!;
    let bestDist = Math.abs(activePoint.threshold - selectedThreshold);
    let optimalCostPoint = curve.points[0]!;
    let minCost = optimalCostPoint.fp * safeFp + optimalCostPoint.fn * safeFn;

    for (const pt of curve.points) {
      const dist = Math.abs(pt.threshold - selectedThreshold);
      if (dist < bestDist) {
        bestDist = dist;
        activePoint = pt;
      }
      const ptCost = pt.fp * safeFp + pt.fn * safeFn;
      if (
        ptCost < minCost ||
        (ptCost === minCost &&
          Math.abs(pt.threshold - 0.5) < Math.abs(optimalCostPoint.threshold - 0.5))
      ) {
        minCost = ptCost;
        optimalCostPoint = pt;
      }
    }

    return {
      curve,
      activePoint,
      activeCost: activePoint.fp * safeFp + activePoint.fn * safeFn,
      optimalCostPoint,
      optimalCost: minCost,
    };
  }, [activeExperiment?.metrics_json?.threshold_curve, fpCost, fnCost, selectedThreshold]);

  const loadWorkspaceData = useCallback(
    async (signal?: AbortSignal) => {
      setLoadingList(true);
      try {
        const [prepRes, expRes] = await Promise.all([
          listPreprocessingConfigs(accessToken, datasetId, signal),
          listDatasetExperiments(accessToken, datasetId, signal),
        ]);
        setPrepConfigs(prepRes.items);
        const defaultPrep = prepRes.items.find((item) => item.is_default);
        if (defaultPrep) {
          setSelectedPrepId((prev) => (prev === "__inline__" ? defaultPrep.id : prev));
        }
        setExperiments(expRes.items);
        if (expRes.items.length > 0) {
          setActiveExperiment((prev) => prev ?? expRes.items[0] ?? null);
        }
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorMessage(
          error instanceof Error ? error.message : "Failed to load Model Lab metadata.",
        );
      } finally {
        setLoadingList(false);
      }
    },
    [accessToken, datasetId],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadWorkspaceData(controller.signal);
    return () => controller.abort();
  }, [loadWorkspaceData]);

  function handleTaskTypeChange(nextTask: TaskType) {
    setTaskType(nextTask);
    if (nextTask === "classification") {
      setSplitStrategy("random");
      setSelectedModels(["dummy_classifier", "logistic_regression", "random_forest_classifier"]);
    } else {
      setSelectedModels(["dummy_regressor", "ridge_regression", "random_forest_regressor"]);
    }
  }

  function handleSplitStrategyChange(nextStrategy: SplitStrategy) {
    setSplitStrategy(nextStrategy);
    if (nextStrategy === "chronological") {
      setStratify(false);
      if (taskType !== "regression") {
        setTaskType("regression");
        setSelectedModels([
          "dummy_regressor",
          "ridge_regression",
          "random_forest_regressor",
          "extra_trees_regressor",
          "hist_gradient_boosting_regressor",
        ]);
      }
    }
  }

  function handleToggleModel(modelId: string, isBaseline: boolean) {
    if (isBaseline) return;
    setSelectedModels((prev) =>
      prev.includes(modelId) ? prev.filter((item) => item !== modelId) : [...prev, modelId],
    );
  }

  async function handleInspectTarget() {
    if (!targetColumn) return;
    setInspecting(true);
    setErrorMessage(null);
    try {
      const res = await inspectDatasetTarget(accessToken, datasetId, targetColumn);
      setInspection(res);
      handleTaskTypeChange(res.suggested_task);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to inspect target column.");
    } finally {
      setInspecting(false);
    }
  }

  async function handleStartTraining() {
    if (!targetColumn) {
      setErrorMessage("Select a target column before starting training.");
      return;
    }
    if (splitStrategy === "chronological" && !timeColumn) {
      setErrorMessage("Select a time column for chronological forecasting.");
      return;
    }
    setTraining(true);
    setJobProgress(0);
    setErrorMessage(null);
    setStatusMessage(null);

    const boundedHorizon = Math.min(60, Math.max(1, Math.round(forecastHorizon || 14)));
    try {
      const created = await createExperiment(accessToken, datasetId, {
        name: experimentName.trim() || undefined,
        task_type: splitStrategy === "chronological" ? "regression" : taskType,
        target_column: targetColumn,
        models: selectedModels,
        test_size: testSize,
        random_seed: randomSeed,
        stratify: splitStrategy === "chronological" ? false : stratify,
        cv_folds: cvFolds ? (Number(cvFolds) as 3 | 5) : null,
        ...(splitStrategy === "chronological"
          ? {
              split_strategy: "chronological" as const,
              time_column: timeColumn,
              forecast_horizon: boundedHorizon,
              enable_lag_features: enableLagFeatures,
            }
          : {}),
        preprocessing_config_id: selectedPrepId === "__inline__" ? null : selectedPrepId,
      });
      setActiveExperiment(created);

      let latestExp = created;
      for (let attempt = 0; attempt < 120; attempt += 1) {
        if (latestExp.status === "succeeded" || latestExp.status === "failed") {
          break;
        }
        await new Promise((resolve) => setTimeout(resolve, 400));
        if (created.job_id) {
          try {
            const job = await getAnalysisJob(accessToken, created.job_id);
            setJobProgress(job.progress);
          } catch {
            // Keep polling experiment record directly if job endpoint hiccups.
          }
        }
        latestExp = await getExperiment(accessToken, created.id);
        setActiveExperiment(latestExp);
      }

      if (latestExp.status === "failed") {
        setErrorMessage(latestExp.error_message_safe ?? "Model training job failed.");
      } else if (latestExp.status === "succeeded") {
        setStatusMessage(
          `Experiment "${latestExp.name}" succeeded. Best model: ${latestExp.best_model_name}.`,
        );
      }
      await loadWorkspaceData();
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to start model training.",
      );
    } finally {
      setTraining(false);
      setJobProgress(null);
    }
  }

  async function handleCompareSelected() {
    if (compareIds.length < 2) {
      setErrorMessage("Select at least two experiments to compare.");
      return;
    }
    setComparing(true);
    setErrorMessage(null);
    try {
      const res = await compareExperiments(accessToken, compareIds);
      setComparison(res);
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to compare selected experiments.",
      );
    } finally {
      setComparing(false);
    }
  }

  function handleSelectExperiment(exp: ExperimentRecord) {
    setActiveExperiment(exp);
    setAckModelWarning(false);
    window.setTimeout(() => {
      detailCardRef.current?.scrollIntoView?.({ behavior: "smooth", block: "start" });
    }, 0);
  }

  async function handleRefreshActiveExperiment() {
    if (!activeExperiment) return;
    setRefreshingActive(true);
    setErrorMessage(null);
    try {
      const fresh = await getExperiment(accessToken, activeExperiment.id);
      setActiveExperiment(fresh);
      setExperiments((prev) => prev.map((item) => (item.id === fresh.id ? fresh : item)));
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to refresh experiment status.",
      );
    } finally {
      setRefreshingActive(false);
    }
  }

  async function handleConfirmDeleteExperiment() {
    if (!experimentToDelete) return;
    const targetId = experimentToDelete.id;
    const targetName = experimentToDelete.name;
    setDeletingExperiment(true);
    setDeleteError(null);
    setErrorMessage(null);
    try {
      await deleteExperiment(accessToken, targetId);
      setCompareIds((prev) => prev.filter((id) => id !== targetId));
      if (activeExperiment?.id === targetId) {
        setActiveExperiment(null);
      }
      setExperimentToDelete(null);
      setStatusMessage(`Deleted experiment "${targetName}".`);
      await loadWorkspaceData();
    } catch (error) {
      setDeleteError(error instanceof Error ? error.message : "Failed to delete experiment.");
    } finally {
      setDeletingExperiment(false);
    }
  }

  const modelOptions =
    taskType === "classification" ? CLASSIFICATION_OPTIONS : REGRESSION_OPTIONS;
  const activeMetrics = activeExperiment?.metrics_json ?? null;
  const bestModelEntry =
    activeMetrics?.models.find((m) => m.model_name === activeMetrics.best_model_name) ??
    activeMetrics?.models[0] ??
    null;

  const fairnessSliceOptions = useMemo(
    () => columns.filter((col) => col.name !== activeExperiment?.target_column),
    [columns, activeExperiment?.target_column],
  );
  const selectedFairnessColumnMeta = useMemo(
    () => fairnessSliceOptions.find((col) => col.name === fairnessSliceColumn) ?? null,
    [fairnessSliceOptions, fairnessSliceColumn],
  );
  const fairnessClassOptions = useMemo(() => {
    if (fairnessResult?.available_classes && fairnessResult.available_classes.length > 0) {
      return fairnessResult.available_classes;
    }
    const labelsFromCm = bestModelEntry?.metrics.confusion_matrix?.labels ?? [];
    if (labelsFromCm.length > 0) return labelsFromCm;
    return (activeMetrics?.class_distribution ?? []).map((item) => item.label);
  }, [
    fairnessResult?.available_classes,
    bestModelEntry?.metrics.confusion_matrix?.labels,
    activeMetrics?.class_distribution,
  ]);

  async function handleRunFairnessAudit() {
    if (!activeExperiment || !fairnessSliceColumn) return;
    setRunningFairness(true);
    setFairnessError(null);
    try {
      const response = await runExperimentFairnessAudit(accessToken, activeExperiment.id, {
        slice_column: fairnessSliceColumn,
        positive_label:
          activeExperiment.task_type === "classification" ? fairnessPositiveLabel || null : null,
        reference_group: fairnessReferenceGroup || null,
        num_bins: fairnessNumBins,
        evaluation_scope: "auto",
      });
      setFairnessResult(response);
    } catch (error) {
      setFairnessError(
        error instanceof Error ? error.message : "Failed to run subgroup fairness audit.",
      );
    } finally {
      setRunningFairness(false);
    }
  }

  const forecastTimelineData = useMemo(() => {
    const forecast = activeMetrics?.forecast;
    if (!forecast) return [];
    const rows: Array<{
      timestamp: string;
      train_actual: number | null;
      held_out_actual: number | null;
      held_out_predicted: number | null;
      future_forecast: number | null;
      band_range: [number, number] | null;
    }> = [];
    for (const pt of forecast.train_tail ?? []) {
      rows.push({
        timestamp: pt.timestamp,
        train_actual: pt.actual,
        held_out_actual: null,
        held_out_predicted: null,
        future_forecast: null,
        band_range: null,
      });
    }
    for (const pt of forecast.held_out ?? []) {
      rows.push({
        timestamp: pt.timestamp,
        train_actual: null,
        held_out_actual: pt.actual,
        held_out_predicted: pt.predicted,
        future_forecast: null,
        band_range: null,
      });
    }
    for (const pt of forecast.future ?? []) {
      const hasBand =
        typeof pt.lower_95 === "number" &&
        typeof pt.upper_95 === "number" &&
        Number.isFinite(pt.lower_95) &&
        Number.isFinite(pt.upper_95);
      rows.push({
        timestamp: pt.timestamp,
        train_actual: null,
        held_out_actual: null,
        held_out_predicted: null,
        future_forecast: pt.forecast,
        band_range: hasBand ? [pt.lower_95 as number, pt.upper_95 as number] : null,
      });
    }
    return rows;
  }, [activeMetrics?.forecast]);

  function handleDownloadForecastCsv() {
    const forecast = activeMetrics?.forecast;
    if (!forecast || !forecast.future || forecast.future.length === 0) return;
    const header = "step,timestamp,forecast,lower_95,upper_95";
    const lines = forecast.future.map((pt) =>
      [
        escapeCsvCell(pt.step),
        escapeCsvCell(pt.timestamp),
        escapeCsvCell(pt.forecast),
        escapeCsvCell(pt.lower_95),
        escapeCsvCell(pt.upper_95),
      ].join(","),
    );
    const csvContent = [header, ...lines].join("\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8" });
    const safeTarget =
      (activeExperiment?.target_column ?? "target").replaceAll(/[^A-Za-z0-9._-]+/g, "_") ||
      "target";
    triggerBlobDownload(blob, `${safeTarget}_forecast_${forecast.forecast_horizon}steps.csv`);
  }

  return (
    <section className="space-y-6">
      <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Model Lab &amp; Experiment Setup
            </h2>
            <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
              Fits the saved preprocessing pipeline strictly on training folds before evaluating baseline
              and candidate models on held-out test rows.
            </p>
          </div>
          <span className="rounded-full bg-[#E6F4EC] px-3 py-1 text-xs font-medium text-emerald-800 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
            Held-Out Test Evaluation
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

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 px-3.5 py-2.5 dark:border-[#262626] dark:bg-[#121212]/60">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
              Modeling Mode
            </span>
            <div
              role="group"
              aria-label="Modeling mode"
              className="inline-flex rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-1 dark:border-[#2E2E2E] dark:bg-[#141414]"
            >
              <button
                type="button"
                aria-pressed={splitStrategy === "random"}
                onClick={() => handleSplitStrategyChange("random")}
                className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                  splitStrategy === "random"
                    ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                    : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Standard Tabular
              </button>
              <button
                type="button"
                aria-pressed={splitStrategy === "chronological"}
                disabled={availableTimeCandidates.length === 0}
                title={
                  availableTimeCandidates.length === 0
                    ? "Inspect a target with a parseable datetime column to unlock Time-Series Forecast"
                    : "Chronological holdout split with lag/calendar features and future horizon"
                }
                onClick={() => handleSplitStrategyChange("chronological")}
                className={`rounded-md px-3 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
                  splitStrategy === "chronological"
                    ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                    : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Time-Series Forecast
              </button>
            </div>
          </div>
          {availableTimeCandidates.length === 0 ? (
            <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
              No datetime column detected yet — inspect target or upload a dataset with dates to enable Time-Series Forecast.
            </p>
          ) : (
            <p className="text-[11px] font-medium text-[#006239] dark:text-[#3ECF8E]">
              {availableTimeCandidates.length} time column candidate
              {availableTimeCandidates.length === 1 ? "" : "s"} available
            </p>
          )}
        </div>

        <div className="mt-5 grid gap-4 md:grid-cols-3">
          <div>
            <label
              htmlFor="lab-target"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Target Column
            </label>
            <div className="mt-1 flex gap-2">
              <select
                id="lab-target"
                value={targetColumn}
                onChange={(e) => setTargetColumn(e.target.value)}
                className="w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              >
                {columns.map((col) => (
                  <option key={col.name} value={col.name}>
                    {col.name} ({col.effective_type})
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={inspecting || !targetColumn}
                onClick={() => void handleInspectTarget()}
                className="shrink-0 rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
              >
                {inspecting ? "Inspecting..." : "Inspect"}
              </button>
            </div>
          </div>

          <div>
            <label
              htmlFor="lab-task"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Task Type (Confirm)
            </label>
            <select
              id="lab-task"
              disabled={splitStrategy === "chronological"}
              value={taskType}
              onChange={(e) => handleTaskTypeChange(e.target.value as TaskType)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] disabled:opacity-60 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="lab-prep"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Preprocessing Configuration
            </label>
            <select
              id="lab-prep"
              value={selectedPrepId}
              onChange={(e) => setSelectedPrepId(e.target.value)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="__inline__">Default Safe Pipeline (median + standard + onehot)</option>
              {prepConfigs.map((cfg) => (
                <option key={cfg.id} value={cfg.id}>
                  {cfg.name} (v{cfg.version}){cfg.is_default ? " [Default]" : ""}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-3 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <label
                htmlFor="lab-exp-name"
                className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                Experiment Name (optional)
              </label>
              <input
                id="lab-exp-name"
                type="text"
                placeholder={`${taskType} (${targetColumn || "target"})`}
                value={experimentName}
                onChange={(e) => setExperimentName(e.target.value)}
                className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989]"
              />
            </div>

            <div>
              <label
                htmlFor="lab-test-size"
                className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                Held-Out Test Ratio
              </label>
              <input
                id="lab-test-size"
                type="number"
                min="0.1"
                max="0.5"
                step="0.05"
                value={testSize}
                onChange={(e) => setTestSize(Number(e.target.value) || 0.2)}
                className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              />
            </div>

            <div>
              <label
                htmlFor="lab-cv-folds"
                className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                {splitStrategy === "chronological"
                  ? "Expanding-Window TimeSeriesSplit"
                  : "Cross-Validation"}
              </label>
              <select
                id="lab-cv-folds"
                value={cvFolds}
                onChange={(e) => setCvFolds(e.target.value as "" | "3" | "5")}
                className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              >
                <option value="">Off (Holdout only)</option>
                <option value="3">
                  {splitStrategy === "chronological" ? "3-Fold TimeSeriesSplit" : "3-Fold CV"}
                </option>
                <option value="5">
                  {splitStrategy === "chronological" ? "5-Fold TimeSeriesSplit" : "5-Fold CV"}
                </option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label
                  htmlFor="lab-seed"
                  className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
                >
                  Random Seed
                </label>
                <input
                  id="lab-seed"
                  type="number"
                  min="0"
                  value={randomSeed}
                  onChange={(e) => setRandomSeed(Number(e.target.value) || 0)}
                  className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                />
              </div>
              <div className="flex items-end pb-1.5">
                <label className="flex items-center gap-1.5 text-xs text-[#1F1E1B] dark:text-[#EDEDED]">
                  <input
                    type="checkbox"
                    disabled={taskType !== "classification" || splitStrategy === "chronological"}
                    checked={splitStrategy === "chronological" ? false : stratify}
                    onChange={(e) => setStratify(e.target.checked)}
                    className="accent-[#006239] dark:accent-[#3ECF8E]"
                  />
                  Stratify split
                </label>
              </div>
            </div>
          </div>

          {splitStrategy === "chronological" ? (
            <div className="md:col-span-3 space-y-3 rounded-lg border border-[#3ECF8E]/35 bg-[#E6F4EC]/50 p-4 dark:border-[#3ECF8E]/25 dark:bg-[#006239]/10">
              <div className="grid gap-4 sm:grid-cols-3">
                <div>
                  <label
                    htmlFor="lab-time-col"
                    className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
                  >
                    Time Column
                  </label>
                  <select
                    id="lab-time-col"
                    value={timeColumn}
                    onChange={(e) => setTimeColumn(e.target.value)}
                    className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                  >
                    {availableTimeCandidates.map((cand) => (
                      <option key={cand.column} value={cand.column}>
                        {cand.column} ({cand.inferred_frequency})
                      </option>
                    ))}
                  </select>
                  {selectedTimeCandidate ? (
                    <p className="mt-1 text-[11px] text-[#5E5A50] dark:text-[#A1A1A1]">
                      Cadence:{" "}
                      <span className="font-medium capitalize text-[#006239] dark:text-[#3ECF8E]">
                        {selectedTimeCandidate.inferred_frequency}
                      </span>
                      {selectedTimeCandidate.unique_timestamps > 0
                        ? ` · ${selectedTimeCandidate.unique_timestamps.toLocaleString()} unique timestamps`
                        : ""}
                    </p>
                  ) : null}
                </div>

                <div>
                  <label
                    htmlFor="lab-forecast-horizon"
                    className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
                  >
                    Forecast Horizon (1–60 steps)
                  </label>
                  <input
                    id="lab-forecast-horizon"
                    type="number"
                    min={1}
                    max={60}
                    value={forecastHorizon}
                    onChange={(e) =>
                      setForecastHorizon(
                        Math.min(60, Math.max(1, Number(e.target.value) || 1)),
                      )
                    }
                    className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                  />
                </div>

                <div className="flex items-center pt-4">
                  <label
                    htmlFor="lab-enable-lags"
                    className="flex items-center gap-2 text-xs font-medium text-[#1F1E1B] dark:text-[#EDEDED]"
                  >
                    <input
                      id="lab-enable-lags"
                      type="checkbox"
                      checked={enableLagFeatures}
                      onChange={(e) => setEnableLagFeatures(e.target.checked)}
                      className="accent-[#006239] dark:accent-[#3ECF8E]"
                    />
                    Autoregressive Lags &amp; Calendar Features
                  </label>
                </div>
              </div>

              {selectedTimeCandidate?.has_duplicates && selectedTimeCandidate.panel_warning ? (
                <p
                  role="alert"
                  className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200"
                >
                  {selectedTimeCandidate.panel_warning}
                </p>
              ) : null}
            </div>
          ) : null}
        </div>

        {inspection ? (
          <div className="mt-4 rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-3 text-xs text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
            <p className="font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              {inspection.rationale}
            </p>
            <p className="mt-1">
              Non-null: {inspection.non_null_count} · Nulls: {inspection.null_count} · Unique:{" "}
              {inspection.unique_count}
            </p>
            {inspection.imbalance_warning ? (
              <p className="mt-1 font-medium text-amber-800 dark:text-amber-300">
                {inspection.imbalance_warning}
              </p>
            ) : null}
            {inspection.leakage_warnings.map((warn, idx) => (
              <p key={idx} className="mt-1 font-medium text-rose-700 dark:text-rose-300">
                {warn}
              </p>
            ))}
          </div>
        ) : null}

        <div className="mt-5">
          <p className="text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
            Models to Train (baseline always included)
          </p>
          <div className="mt-2 flex flex-wrap gap-2">
            {modelOptions.map((opt) => (
              <label
                key={opt.id}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#E4DFD3] bg-[#F0ECE3] px-3 py-1.5 text-xs text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              >
                <input
                  type="checkbox"
                  disabled={opt.baseline}
                  checked={selectedModels.includes(opt.id)}
                  onChange={() => handleToggleModel(opt.id, opt.baseline)}
                  className="accent-[#006239] dark:accent-[#3ECF8E]"
                />
                <span>{opt.label}</span>
              </label>
            ))}
          </div>
        </div>

        <div className="mt-5 flex items-center justify-between border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]">
          <span className="text-xs text-[#5E5A50] dark:text-[#898989]">
            {training
              ? `Training models in background worker${jobProgress !== null ? ` (${jobProgress}%)` : ""}...`
              : "Models and fitted preprocessing pipelines are saved as private owner-scoped artifacts."}
          </span>
          <button
            type="button"
            disabled={training || !targetColumn}
            onClick={() => void handleStartTraining()}
            className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
          >
            {training ? "Training..." : "Start Training"}
          </button>
        </div>
      </div>

      {activeExperiment ? (
        <div ref={detailCardRef}>
          {activeExperiment.status === "succeeded" && activeMetrics ? (
            <div className="space-y-4 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                Evaluation: {activeExperiment.name}
              </h3>
              <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                Best: <span className="font-medium">{activeMetrics.best_model_display_name}</span> ·
                Train {activeMetrics.split.train_rows} / Test {activeMetrics.split.test_rows} · Seed{" "}
                {activeMetrics.split.random_seed}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {activeMetrics.forecast ? (
                <span className="rounded bg-[#E6F4EC] px-2.5 py-1 text-xs font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                  Chronological Forecast
                </span>
              ) : null}
              {activeMetrics.cv_folds ? (
                <span className="rounded bg-[#E6F4EC] px-2.5 py-1 text-xs font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                  {activeMetrics.cv_folds}-Fold CV
                </span>
              ) : null}
              <span className="rounded bg-[#E6F4EC] px-2.5 py-1 text-xs font-medium text-emerald-800 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                {activeExperiment.task_type}
              </span>
            </div>
          </div>

          <p className="rounded bg-[#F0ECE3] px-3 py-2 text-xs text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
            {activeMetrics.disclosure}
          </p>

          {activeMetrics.warnings.length > 0 ? (
            <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
              {activeMetrics.warnings.map((w, idx) => (
                <p key={idx}>{w}</p>
              ))}
            </div>
          ) : null}

          <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
            {activeExperiment.task_type === "classification" ? (
              <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                  <tr>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2">Accuracy</th>
                    <th className="px-3 py-2">Precision (Weighted)</th>
                    <th className="px-3 py-2">Recall (Weighted)</th>
                    <th className="px-3 py-2">F1 (Macro)</th>
                    <th className="px-3 py-2">F1 (Weighted)</th>
                    <th className="px-3 py-2">ROC-AUC</th>
                    {activeMetrics.cv_folds ? (
                      <th className="whitespace-nowrap px-3 py-2">CV F1 (Mean ± Std)</th>
                    ) : null}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E4DFD3] text-[#5E5A50] dark:divide-[#2A2A2A] dark:text-[#A1A1A1]">
                  {activeMetrics.models.map((row) => (
                    <tr key={row.model_name} className="hover:bg-[#F0ECE3] dark:hover:bg-[#1F1F1F]">
                      <td className="px-3 py-2 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                        {row.display_name}{" "}
                        {row.model_name === activeMetrics.best_model_name ? (
                          <span className="ml-1 rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] text-emerald-900 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                            Best
                          </span>
                        ) : null}
                      </td>
                      <td className="px-3 py-2">{formatMetric(row.metrics.accuracy)}</td>
                      <td className="px-3 py-2">{formatMetric(row.metrics.precision_weighted)}</td>
                      <td className="px-3 py-2">{formatMetric(row.metrics.recall_weighted)}</td>
                      <td className="px-3 py-2">{formatMetric(row.metrics.f1_macro)}</td>
                      <td className="px-3 py-2 font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                        {formatMetric(row.metrics.f1_weighted)}
                      </td>
                      <td className="px-3 py-2">{formatMetric(row.metrics.roc_auc)}</td>
                      {activeMetrics.cv_folds ? (
                        <td className="whitespace-nowrap px-3 py-2">
                          {typeof row.cv_mean === "number" && typeof row.cv_std === "number"
                            ? `${formatMetric(row.cv_mean)} ± ${formatMetric(row.cv_std)}`
                            : "—"}
                        </td>
                      ) : null}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                  <tr>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2">RMSE</th>
                    <th className="px-3 py-2">MAE</th>
                    <th className="px-3 py-2">MSE</th>
                    <th className="px-3 py-2">R²</th>
                    {activeMetrics.forecast ? (
                      <th className="whitespace-nowrap px-3 py-2">sMAPE (%)</th>
                    ) : null}
                    {activeMetrics.cv_folds ? (
                      <th className="whitespace-nowrap px-3 py-2">CV RMSE (Mean ± Std)</th>
                    ) : null}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E4DFD3] text-[#5E5A50] dark:divide-[#2A2A2A] dark:text-[#A1A1A1]">
                  {activeMetrics.models.map((row) => (
                    <tr key={row.model_name} className="hover:bg-[#F0ECE3] dark:hover:bg-[#1F1F1F]">
                      <td className="px-3 py-2 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                        {row.display_name}{" "}
                        {row.model_name === activeMetrics.best_model_name ? (
                          <span className="ml-1 rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] text-emerald-900 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                            Best
                          </span>
                        ) : null}
                      </td>
                      <td className="px-3 py-2 font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                        {formatMetric(row.metrics.rmse)}
                      </td>
                      <td className="px-3 py-2">{formatMetric(row.metrics.mae)}</td>
                      <td className="px-3 py-2">{formatMetric(row.metrics.mse)}</td>
                      <td className="px-3 py-2">{formatMetric(row.metrics.r2)}</td>
                      {activeMetrics.forecast ? (
                        <td className="whitespace-nowrap px-3 py-2">
                          {typeof row.metrics.smape === "number"
                            ? `${row.metrics.smape.toFixed(2)}%`
                            : "—"}
                        </td>
                      ) : null}
                      {activeMetrics.cv_folds ? (
                        <td className="whitespace-nowrap px-3 py-2">
                          {typeof row.cv_mean === "number" && typeof row.cv_std === "number"
                            ? `${formatMetric(row.cv_mean)} ± ${formatMetric(row.cv_std)}`
                            : "—"}
                        </td>
                      ) : null}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          {activeMetrics.forecast ? (() => {
            const forecast = activeMetrics.forecast;
            const isDarkTheme = resolvedTheme === "dark";
            const skill = forecast.skill_vs_naive_pct;
            const beatsNaive = typeof skill === "number" && skill > 0;
            const forecastTooltipStyle = {
              backgroundColor: isDarkTheme ? "#171717" : "#FCFBF8",
              borderColor: isDarkTheme ? "#2E2E2E" : "#E4DFD3",
              borderRadius: "0.5rem",
              fontSize: "12px",
            };
            const forecastTooltipText = {
              color: isDarkTheme ? "#F5F5F4" : "#1F1E1B",
            };

            return (
              <div className="space-y-4 rounded-xl border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h4 className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      Forecast Timeline &amp; Horizon ({forecast.forecast_horizon} steps ·{" "}
                      {forecast.inferred_frequency})
                    </h4>
                    <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                      Ordered by <span className="font-mono">{forecast.time_column}</span> with
                      unshuffled tail evaluation and 95% residual intervals.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                        beatsNaive
                          ? "border-[#3ECF8E]/35 bg-[#E6F4EC] text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]"
                          : "border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200"
                      }`}
                    >
                      vs. Naive Baseline:{" "}
                      {typeof skill === "number"
                        ? `${skill > 0 ? "+" : ""}${skill.toFixed(1)}% RMSE skill`
                        : "—"}
                    </span>
                    {forecast.exogenous_strategy === "carry_forward_last_observed" ? (
                      <span className="rounded-full border border-[#E4DFD3] bg-[#FCFBF8] px-2.5 py-0.5 text-[11px] text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#171717] dark:text-[#A1A1A1]">
                        Exogenous: Last-Observed Carry-Forward
                      </span>
                    ) : null}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                  <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                    <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                      Held-Out RMSE
                    </p>
                    <p className="mt-0.5 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      {formatMetric(bestModelEntry?.metrics.rmse)}
                    </p>
                  </div>
                  <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                    <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                      Held-Out MAE
                    </p>
                    <p className="mt-0.5 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      {formatMetric(bestModelEntry?.metrics.mae)}
                    </p>
                  </div>
                  <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                    <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                      Held-Out sMAPE
                    </p>
                    <p className="mt-0.5 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      {typeof forecast.best_smape === "number"
                        ? `${forecast.best_smape.toFixed(2)}%`
                        : "—"}
                    </p>
                  </div>
                  <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                    <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                      Naive RMSE
                    </p>
                    <p className="mt-0.5 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      {formatMetric(forecast.naive_baseline?.rmse)}
                    </p>
                  </div>
                </div>

                {forecastTimelineData.length > 0 ? (
                  <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] p-3 dark:border-[#262626] dark:bg-[#171717]">
                    <div className="h-64 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart data={forecastTimelineData}>
                          <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} />
                          <XAxis
                            dataKey="timestamp"
                            stroke={chartTheme.axis}
                            tick={{ fill: chartTheme.tick, fontSize: 10 }}
                            minTickGap={24}
                          />
                          <YAxis
                            stroke={chartTheme.axis}
                            tick={{ fill: chartTheme.tick, fontSize: 11 }}
                          />
                          <Tooltip
                            contentStyle={forecastTooltipStyle}
                            labelStyle={forecastTooltipText}
                            itemStyle={forecastTooltipText}
                            formatter={(val: unknown, name: string) => {
                              if (Array.isArray(val) && val.length === 2) {
                                return [
                                  `${formatMetric(val[0])} – ${formatMetric(val[1])}`,
                                  name,
                                ];
                              }
                              return [formatMetric(val), name];
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: "12px" }} />
                          <ReferenceLine
                            x={forecast.split_timestamp}
                            stroke={chartTheme.tick}
                            strokeDasharray="4 4"
                            label={{
                              value: "Split",
                              position: "top",
                              fill: chartTheme.tick,
                              fontSize: 10,
                            }}
                          />
                          <ReferenceLine
                            x={forecast.forecast_start_timestamp}
                            stroke={isDarkTheme ? "#3ECF8E" : "#006239"}
                            strokeDasharray="4 4"
                            label={{
                              value: "Forecast",
                              position: "top",
                              fill: isDarkTheme ? "#3ECF8E" : "#006239",
                              fontSize: 10,
                            }}
                          />
                          <Area
                            type="monotone"
                            dataKey="band_range"
                            name="95% Interval"
                            stroke="none"
                            fill={isDarkTheme ? "#3ECF8E" : "#006239"}
                            fillOpacity={isDarkTheme ? 0.18 : 0.14}
                            connectNulls={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="train_actual"
                            name="Train Actuals"
                            stroke={isDarkTheme ? "#737373" : "#8A8478"}
                            strokeWidth={1.5}
                            dot={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="held_out_actual"
                            name="Held-Out Actuals"
                            stroke={isDarkTheme ? "#60A5FA" : "#2563EB"}
                            strokeWidth={2}
                            dot={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="held_out_predicted"
                            name="Held-Out Predicted"
                            stroke={isDarkTheme ? "#FBBF24" : "#D97706"}
                            strokeWidth={2}
                            strokeDasharray="4 3"
                            dot={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="future_forecast"
                            name="Future Forecast"
                            stroke={isDarkTheme ? "#3ECF8E" : "#006239"}
                            strokeWidth={2.25}
                            dot={false}
                          />
                        </ComposedChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                ) : null}

                {forecast.future && forecast.future.length > 0 ? (
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                        Future Horizon Projections ({forecast.future.length} steps)
                      </p>
                      <button
                        type="button"
                        onClick={handleDownloadForecastCsv}
                        className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] dark:bg-[#006239] dark:hover:bg-[#007746]"
                      >
                        Download Forecast CSV
                      </button>
                    </div>
                    <div className="max-h-60 overflow-y-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                      <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                        <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                          <tr>
                            <th className="px-3 py-1.5">Step</th>
                            <th className="px-3 py-1.5">Timestamp</th>
                            <th className="px-3 py-1.5">Forecast</th>
                            <th className="px-3 py-1.5">Lower 95%</th>
                            <th className="px-3 py-1.5">Upper 95%</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#E4DFD3] bg-[#FCFBF8] text-[#1F1E1B] dark:divide-[#2A2A2A] dark:bg-[#171717] dark:text-[#EDEDED]">
                          {forecast.future.map((pt) => (
                            <tr key={pt.step}>
                              <td className="px-3 py-1.5 font-mono">+{pt.step}</td>
                              <td className="px-3 py-1.5 font-mono">{pt.timestamp}</td>
                              <td className="px-3 py-1.5 font-mono font-semibold text-[#006239] dark:text-[#3ECF8E]">
                                {formatMetric(pt.forecast)}
                              </td>
                              <td className="px-3 py-1.5 font-mono">
                                {formatMetric(pt.lower_95)}
                              </td>
                              <td className="px-3 py-1.5 font-mono">
                                {formatMetric(pt.upper_95)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : null}
              </div>
            );
          })() : null}

          {(() => {
            const hasNativeImportances = Boolean(
              activeMetrics.feature_importances && activeMetrics.feature_importances.length > 0,
            );
            const permImportance = activeMetrics.permutation_importance ?? null;
            const hasPermImportances = Boolean(
              permImportance && permImportance.items && permImportance.items.length > 0,
            );
            const isBaselineWinner =
              activeMetrics.best_model_name === "dummy_classifier" ||
              activeMetrics.best_model_name === "dummy_regressor";

            if (!hasNativeImportances && !hasPermImportances && isBaselineWinner) {
              return (
                <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                  Global feature importances are unavailable for baseline or legacy experiments.
                </p>
              );
            }

            if (!hasNativeImportances && !hasPermImportances) {
              return (
                <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                  Global feature importances are unavailable for baseline or legacy experiments.
                </p>
              );
            }

            const maxPositiveMean = hasPermImportances
              ? Math.max(
                  ...permImportance!.items.map((item) =>
                    item.importance_mean > 0 ? item.importance_mean : 0,
                  ),
                  1e-6,
                )
              : 1e-6;

            return (
              <div className="space-y-3 rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-4 dark:border-[#2A2A2A] dark:bg-[#1F1F1F]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      Top Feature Importances
                    </p>
                    <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                      {importanceView === "native"
                        ? `Aggregated back to original input columns for ${activeMetrics.best_model_display_name}.`
                        : `Held-out ${permImportance?.metric === "rmse" ? "RMSE increase" : "F1 drop"} when shuffled (${activeMetrics.best_model_display_name}).`}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {importanceView === "native" && activeMetrics.feature_importance_method ? (
                      <span className="rounded bg-[#E6F4EC] px-2 py-0.5 text-[11px] font-medium capitalize text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                        {activeMetrics.feature_importance_method}
                      </span>
                    ) : null}
                    {importanceView === "permutation" && permImportance ? (
                      <span className="rounded bg-[#E6F4EC] px-2 py-0.5 font-mono text-[11px] font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                        {permImportance.n_repeats} repeats · n=
                        {permImportance.sample_size.toLocaleString()}
                      </span>
                    ) : null}

                    <div
                      role="group"
                      aria-label="Feature importance mode"
                      className="inline-flex rounded-md border border-[#E4DFD3] bg-[#FCFBF8] p-0.5 dark:border-[#2E2E2E] dark:bg-[#141414]"
                    >
                      <button
                        type="button"
                        aria-pressed={importanceView === "native"}
                        onClick={() => setImportanceView("native")}
                        className={`rounded px-2.5 py-1 text-[11px] font-medium transition ${
                          importanceView === "native"
                            ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                            : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                        }`}
                      >
                        Model Native
                      </button>
                      <button
                        type="button"
                        aria-pressed={importanceView === "permutation"}
                        onClick={() => setImportanceView("permutation")}
                        className={`rounded px-2.5 py-1 text-[11px] font-medium transition ${
                          importanceView === "permutation"
                            ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                            : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                        }`}
                      >
                        Held-Out Permutation (Mean ± Std)
                      </button>
                    </div>
                  </div>
                </div>

                {importanceView === "native" ? (
                  hasNativeImportances ? (
                    <ul className="space-y-2.5">
                      {activeMetrics.feature_importances!.map((item) => {
                        const pct = Math.max(0, Math.min(100, item.normalized_importance * 100));
                        return (
                          <li key={item.feature} className="space-y-1">
                            <div className="flex items-center justify-between gap-2 text-xs">
                              <span className="truncate font-mono text-[#1F1E1B] dark:text-[#EDEDED]">
                                {item.feature}
                              </span>
                              <span className="font-mono text-[#5E5A50] dark:text-[#A1A1A1]">
                                {pct.toFixed(1)}%
                              </span>
                            </div>
                            <div className="h-2 w-full overflow-hidden rounded-full bg-[#E4DFD3] dark:bg-[#232323]">
                              <div
                                className="h-full rounded-full bg-[#006239] transition-all dark:bg-[#3ECF8E]"
                                style={{ width: `${Math.max(2, pct).toFixed(1)}%` }}
                              />
                            </div>
                          </li>
                        );
                      })}
                    </ul>
                  ) : (
                    <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                      Model-native feature importances are unavailable for this experiment.
                    </p>
                  )
                ) : hasPermImportances && permImportance ? (
                  <ul className="space-y-2.5">
                    {permImportance.items.map((item) => {
                      const isNoisy = item.importance_mean <= 0;
                      const barPct = isNoisy
                        ? 0
                        : Math.max(2, Math.min(100, (item.importance_mean / maxPositiveMean) * 100));
                      const signedMean = `${item.importance_mean > 0 ? "+" : ""}${item.importance_mean.toFixed(4)}`;
                      const stdText = item.importance_std.toFixed(4);
                      return (
                        <li key={item.feature} className="space-y-1">
                          <div className="flex items-center justify-between gap-2 text-xs">
                            <div className="flex min-w-0 items-center gap-2">
                              <span className="truncate font-mono text-[#1F1E1B] dark:text-[#EDEDED]">
                                {item.feature}
                              </span>
                              {isNoisy ? (
                                <span className="shrink-0 rounded border border-amber-400/50 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:border-amber-700/70 dark:bg-amber-950/60 dark:text-amber-300">
                                  Noisy (&lt;= 0)
                                </span>
                              ) : null}
                            </div>
                            <span className="shrink-0 font-mono text-[#5E5A50] dark:text-[#A1A1A1]">
                              {signedMean} ± {stdText}
                            </span>
                          </div>
                          {isNoisy ? (
                            <div className="h-2 w-full rounded-full border border-dashed border-amber-500/50 bg-amber-500/10 dark:border-amber-500/40 dark:bg-amber-500/10" />
                          ) : (
                            <div className="h-2 w-full overflow-hidden rounded-full bg-[#E4DFD3] dark:bg-[#232323]">
                              <div
                                className="h-full rounded-full bg-[#006239] transition-all dark:bg-[#3ECF8E]"
                                style={{ width: `${barPct.toFixed(1)}%` }}
                              />
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                ) : (
                  <p className="rounded-md border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 text-xs text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#171717] dark:text-[#898989]">
                    Held-out permutation importance is unavailable for experiments trained prior to
                    v1.4.0. Train a new experiment to inspect held-out feature impact (mean ± std).
                  </p>
                )}
              </div>
            );
          })()}

          {activeExperiment.task_type === "classification" &&
          bestModelEntry?.metrics.confusion_matrix ? (
            <div className="space-y-2">
              <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                Confusion Matrix ({bestModelEntry.display_name})
              </p>
              {bestModelEntry.metrics.roc_auc_note ? (
                <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                  {bestModelEntry.metrics.roc_auc_note}
                </p>
              ) : null}
              <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                <table className="min-w-full divide-y divide-[#E4DFD3] text-center text-xs dark:divide-[#2A2A2A]">
                  <thead className="bg-[#F0ECE3] dark:bg-[#1F1F1F]">
                    <tr>
                      <th className="px-3 py-1.5 text-left text-[#5E5A50] dark:text-[#898989]">
                        Actual \ Predicted
                      </th>
                      {bestModelEntry.metrics.confusion_matrix.labels.map((lbl) => (
                        <th
                          key={lbl}
                          className="px-3 py-1.5 font-medium text-[#1F1E1B] dark:text-[#EDEDED]"
                        >
                          {lbl}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E4DFD3] dark:divide-[#2A2A2A]">
                    {bestModelEntry.metrics.confusion_matrix.matrix.map((rowVals, rIdx) => (
                      <tr key={rIdx}>
                        <td className="bg-[#F0ECE3] px-3 py-1.5 text-left font-medium text-[#1F1E1B] dark:bg-[#1F1F1F] dark:text-[#EDEDED]">
                          {bestModelEntry.metrics.confusion_matrix?.labels[rIdx]}
                        </td>
                        {rowVals.map((cell, cIdx) => (
                          <td
                            key={cIdx}
                            className="px-3 py-1.5 font-mono text-[#1F1E1B] dark:text-[#EDEDED]"
                          >
                            {cell}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}

          {activeExperiment.task_type === "regression" &&
          bestModelEntry?.metrics.actual_vs_predicted &&
          bestModelEntry.metrics.residuals ? (
            <div className="grid gap-4 md:grid-cols-2">
              <div className="rounded-lg border border-[#E4DFD3] p-3 dark:border-[#2A2A2A]">
                <p className="mb-2 text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                  Actual vs Predicted ({bestModelEntry.display_name})
                </p>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} />
                      <XAxis
                        type="number"
                        dataKey="actual"
                        name="Actual"
                        stroke={chartTheme.axis}
                        tick={{ fill: chartTheme.tick, fontSize: 11 }}
                      />
                      <YAxis
                        type="number"
                        dataKey="predicted"
                        name="Predicted"
                        stroke={chartTheme.axis}
                        tick={{ fill: chartTheme.tick, fontSize: 11 }}
                      />
                      <Tooltip
                        contentStyle={tooltipContentStyle}
                        labelStyle={tooltipLabelStyle}
                        itemStyle={tooltipItemStyle}
                        cursor={{ stroke: chartTheme.cursorStroke, strokeDasharray: "3 3" }}
                      />
                      <Scatter
                        data={bestModelEntry.metrics.actual_vs_predicted}
                        fill={chartTheme.secondarySeries}
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-lg border border-[#E4DFD3] p-3 dark:border-[#2A2A2A]">
                <p className="mb-2 text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                  Residuals vs Predicted ({bestModelEntry.display_name})
                </p>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} />
                      <XAxis
                        type="number"
                        dataKey="predicted"
                        name="Predicted"
                        stroke={chartTheme.axis}
                        tick={{ fill: chartTheme.tick, fontSize: 11 }}
                      />
                      <YAxis
                        type="number"
                        dataKey="residual"
                        name="Residual"
                        stroke={chartTheme.axis}
                        tick={{ fill: chartTheme.tick, fontSize: 11 }}
                      />
                      <Tooltip
                        contentStyle={tooltipContentStyle}
                        labelStyle={tooltipLabelStyle}
                        itemStyle={tooltipItemStyle}
                        cursor={{ stroke: chartTheme.cursorStroke, strokeDasharray: "3 3" }}
                      />
                      <Scatter
                        data={bestModelEntry.metrics.residuals}
                        fill={chartTheme.primarySeries}
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          ) : null}

          {(() => {
            const isDarkTheme = resolvedTheme === "dark";
            const diagTooltipContentStyle = {
              backgroundColor: isDarkTheme ? "#171717" : "#FCFBF8",
              borderColor: isDarkTheme ? "#2E2E2E" : "#E4DFD3",
              borderRadius: "0.5rem",
              fontSize: "12px",
            };
            const diagTooltipTextStyle = {
              color: isDarkTheme ? "#F5F5F4" : "#1F1E1B",
            };
            const hasThreshold = Boolean(thresholdOptimizer);
            const calibration = activeMetrics.calibration ?? null;
            const topErrors = activeMetrics.top_errors ?? null;
            const isLegacyMissing = !hasThreshold && !calibration && topErrors === null;
            const classCount =
              bestModelEntry?.metrics.confusion_matrix?.labels.length ??
              activeMetrics.class_distribution?.length ??
              0;
            const isMulticlass =
              activeExperiment.task_type === "classification" && classCount > 2;
            const errorFeatureCols =
              topErrors && topErrors.length > 0 ? Object.keys(topErrors[0]!.features) : [];

            return (
              <div className="space-y-4 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      Deep Diagnostics &amp; Decision Intelligence
                    </p>
                    <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                      Held-out threshold optimization, probability calibration, and worst error
                      inspection.
                    </p>
                  </div>
                </div>

                {isLegacyMissing ? (
                  <p className="rounded-lg border border-dashed border-[#D6D0C2] bg-[#F5F2EB]/60 px-3.5 py-2.5 text-xs text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#121212]/60 dark:text-[#898989]">
                    Retrain an experiment to unlock deep diagnostics (binary threshold optimizer,
                    calibration curve, and top held-out errors).
                  </p>
                ) : null}

                {!isLegacyMissing && isMulticlass && !hasThreshold && !calibration ? (
                  <p className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-3.5 py-2 text-xs text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                    Binary classification only — threshold optimizer and calibration curve are
                    available for 2-class targets.
                  </p>
                ) : null}

                {thresholdOptimizer ? (
                  <div className="space-y-4 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          Binary Threshold &amp; Cost-Matrix Optimizer
                        </p>
                        <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                          Positive class:{" "}
                          <span className="font-mono font-medium">
                            {thresholdOptimizer.curve.positive_label}
                          </span>{" "}
                          · Computed client-side from held-out probabilities
                        </p>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded-full border border-[#3ECF8E]/35 bg-[#E6F4EC] px-2.5 py-0.5 text-[11px] font-semibold text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]">
                          Min-Cost Threshold:{" "}
                          {thresholdOptimizer.optimalCostPoint.threshold.toFixed(2)} (Cost{" "}
                          {thresholdOptimizer.optimalCost.toLocaleString()})
                        </span>
                        <button
                          type="button"
                          onClick={() =>
                            setSelectedThreshold(thresholdOptimizer.optimalCostPoint.threshold)
                          }
                          className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-2.5 py-1 text-[11px] font-medium text-white hover:bg-[#004F2E] dark:bg-[#006239] dark:hover:bg-[#007746]"
                        >
                          Apply Optimal
                        </button>
                      </div>
                    </div>

                    <div className="grid gap-3 md:grid-cols-3">
                      <div>
                        <div className="flex items-center justify-between text-xs text-[#5E5A50] dark:text-[#A1A1A1]">
                          <label htmlFor="diag-threshold-slider" className="font-medium">
                            Decision Threshold
                          </label>
                          <span className="font-mono font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {thresholdOptimizer.activePoint.threshold.toFixed(2)}
                          </span>
                        </div>
                        <input
                          id="diag-threshold-slider"
                          aria-label="Decision threshold"
                          type="range"
                          min={0.01}
                          max={0.99}
                          step={0.01}
                          value={thresholdOptimizer.activePoint.threshold}
                          onChange={(e) => setSelectedThreshold(Number(e.target.value))}
                          className="mt-2 w-full accent-[#006239] dark:accent-[#3ECF8E]"
                        />
                      </div>

                      <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                        False Positive Cost
                        <input
                          type="number"
                          min={0}
                          step="any"
                          value={fpCost}
                          onChange={(e) => setFpCost(Math.max(0, Number(e.target.value) || 0))}
                          className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                        />
                      </label>

                      <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                        False Negative Cost
                        <input
                          type="number"
                          min={0}
                          step="any"
                          value={fnCost}
                          onChange={(e) => setFnCost(Math.max(0, Number(e.target.value) || 0))}
                          className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                        />
                      </label>
                    </div>

                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
                      {[
                        { label: "TP", value: String(thresholdOptimizer.activePoint.tp) },
                        { label: "FP", value: String(thresholdOptimizer.activePoint.fp) },
                        { label: "TN", value: String(thresholdOptimizer.activePoint.tn) },
                        { label: "FN", value: String(thresholdOptimizer.activePoint.fn) },
                        {
                          label: "Precision",
                          value: formatMetric(thresholdOptimizer.activePoint.precision),
                        },
                        {
                          label: "Recall",
                          value: formatMetric(thresholdOptimizer.activePoint.recall),
                        },
                        { label: "F1", value: formatMetric(thresholdOptimizer.activePoint.f1) },
                        {
                          label: "Expected Cost",
                          value: thresholdOptimizer.activeCost.toLocaleString(),
                        },
                      ].map((stat) => (
                        <div
                          key={stat.label}
                          className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-2.5 py-2 dark:border-[#262626] dark:bg-[#171717]"
                        >
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            {stat.label}
                          </p>
                          <p className="mt-0.5 font-mono text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {stat.value}
                          </p>
                        </div>
                      ))}
                    </div>

                    <div className="h-56 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={thresholdOptimizer.curve.points}>
                          <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} />
                          <XAxis
                            type="number"
                            dataKey="threshold"
                            domain={[0, 1]}
                            stroke={chartTheme.axis}
                            tick={{ fill: chartTheme.tick, fontSize: 11 }}
                          />
                          <YAxis
                            type="number"
                            domain={[0, 1]}
                            stroke={chartTheme.axis}
                            tick={{ fill: chartTheme.tick, fontSize: 11 }}
                          />
                          <Tooltip
                            contentStyle={diagTooltipContentStyle}
                            itemStyle={diagTooltipTextStyle}
                            labelStyle={diagTooltipTextStyle}
                          />
                          <Legend wrapperStyle={{ fontSize: "12px" }} />
                          <ReferenceLine
                            x={thresholdOptimizer.activePoint.threshold}
                            stroke={isDarkTheme ? "#3ECF8E" : "#006239"}
                            strokeDasharray="4 4"
                          />
                          <Line
                            type="monotone"
                            dataKey="precision"
                            name="Precision"
                            stroke="#3B82F6"
                            strokeWidth={2}
                            dot={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="recall"
                            name="Recall"
                            stroke="#F59E0B"
                            strokeWidth={2}
                            dot={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="f1"
                            name="F1 Score"
                            stroke={isDarkTheme ? "#3ECF8E" : "#006239"}
                            strokeWidth={2}
                            dot={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                ) : null}

                {calibration ? (
                  <div className="space-y-3 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          Probability Calibration / Reliability Curve
                        </p>
                        <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                          Quantile bins ({calibration.n_bins}) compared against the perfectly
                          calibrated diagonal.
                        </p>
                      </div>
                      <span className="rounded-full border border-[#E4DFD3] bg-[#FCFBF8] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED]">
                        Brier Score: {formatMetric(calibration.brier_score)}
                      </span>
                    </div>

                    <div className="h-56 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={calibration.bins}>
                          <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} />
                          <XAxis
                            type="number"
                            dataKey="mean_predicted"
                            domain={[0, 1]}
                            name="Mean Predicted Probability"
                            stroke={chartTheme.axis}
                            tick={{ fill: chartTheme.tick, fontSize: 11 }}
                          />
                          <YAxis
                            type="number"
                            domain={[0, 1]}
                            stroke={chartTheme.axis}
                            tick={{ fill: chartTheme.tick, fontSize: 11 }}
                          />
                          <Tooltip
                            contentStyle={diagTooltipContentStyle}
                            itemStyle={diagTooltipTextStyle}
                            labelStyle={diagTooltipTextStyle}
                          />
                          <Legend wrapperStyle={{ fontSize: "12px" }} />
                          <ReferenceLine
                            segment={[
                              { x: 0, y: 0 },
                              { x: 1, y: 1 },
                            ]}
                            stroke={chartTheme.tick}
                            strokeDasharray="4 4"
                          />
                          <Line
                            type="monotone"
                            dataKey="fraction_positive"
                            name="Observed Positive Rate"
                            stroke={isDarkTheme ? "#3ECF8E" : "#006239"}
                            strokeWidth={2}
                            dot={{ r: 3 }}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                ) : null}

                {topErrors !== null ? (
                  <div className="space-y-2 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60">
                    <div>
                      <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                        {activeExperiment.task_type === "classification"
                          ? "Top Held-Out Misclassifications"
                          : "Largest Held-Out Residuals"}
                      </p>
                      <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                        Up to 20 worst held-out test rows alongside top feature values.
                      </p>
                    </div>

                    {topErrors.length === 0 ? (
                      <p className="text-xs text-[#006239] dark:text-[#3ECF8E]">
                        Zero held-out errors recorded for this evaluation split.
                      </p>
                    ) : (
                      <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                        <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                          <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                            <tr>
                              <th className="whitespace-nowrap px-3 py-2">Row #</th>
                              <th className="whitespace-nowrap px-3 py-2">Actual</th>
                              <th className="whitespace-nowrap px-3 py-2">Predicted</th>
                              {activeExperiment.task_type === "classification" ? (
                                <th className="whitespace-nowrap px-3 py-2">Confidence</th>
                              ) : (
                                <>
                                  <th className="whitespace-nowrap px-3 py-2">Residual</th>
                                  <th className="whitespace-nowrap px-3 py-2">|Error|</th>
                                </>
                              )}
                              {errorFeatureCols.map((col) => (
                                <th key={col} className="whitespace-nowrap px-3 py-2 font-mono">
                                  {col}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#E4DFD3] bg-[#FCFBF8] text-[#1F1E1B] dark:divide-[#2A2A2A] dark:bg-[#171717] dark:text-[#EDEDED]">
                            {topErrors.map((errRow) => (
                              <tr key={`${errRow.row_index}-${errRow.predicted}`}>
                                <td className="whitespace-nowrap px-3 py-1.5 font-mono">
                                  {errRow.row_index}
                                </td>
                                <td className="whitespace-nowrap px-3 py-1.5 font-mono">
                                  {String(errRow.actual)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-1.5 font-mono font-medium text-rose-700 dark:text-rose-300">
                                  {String(errRow.predicted)}
                                </td>
                                {activeExperiment.task_type === "classification" ? (
                                  <td className="whitespace-nowrap px-3 py-1.5 font-mono">
                                    {typeof errRow.confidence === "number"
                                      ? `${(errRow.confidence * 100).toFixed(1)}%`
                                      : "—"}
                                  </td>
                                ) : (
                                  <>
                                    <td className="whitespace-nowrap px-3 py-1.5 font-mono">
                                      {formatMetric(errRow.residual)}
                                    </td>
                                    <td className="whitespace-nowrap px-3 py-1.5 font-mono font-semibold text-rose-700 dark:text-rose-300">
                                      {formatMetric(errRow.abs_error)}
                                    </td>
                                  </>
                                )}
                                {errorFeatureCols.map((col) => (
                                  <td
                                    key={col}
                                    className="whitespace-nowrap px-3 py-1.5 font-mono text-[#5E5A50] dark:text-[#A1A1A1]"
                                  >
                                    {errRow.features[col] === null ||
                                    errRow.features[col] === undefined
                                      ? "—"
                                      : String(errRow.features[col])}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                ) : null}
              </div>
            );
          })()}

          {(() => {
            const isDarkTheme = resolvedTheme === "dark";
            const conformalMeta = activeMetrics.conformal ?? null;
            const conformalTooltipStyle = {
              backgroundColor: isDarkTheme ? "#171717" : "#FCFBF8",
              borderColor: isDarkTheme ? "#2E2E2E" : "#E4DFD3",
              borderRadius: "0.5rem",
              fontSize: "12px",
            };
            const conformalTooltipText = {
              color: isDarkTheme ? "#F5F5F4" : "#1F1E1B",
            };
            const levelItems: Array<{
              level: ConformalConfidenceLevel;
              key: ConformalLevelKey;
              label: string;
            }> = [
              { level: 0.8, key: "0.80", label: "80%" },
              { level: 0.9, key: "0.90", label: "90%" },
              { level: 0.95, key: "0.95", label: "95%" },
            ];
            const activeKey = conformalLevel.toFixed(2) as ConformalLevelKey;
            const activeLevelSummary = conformalMeta?.levels?.[activeKey] ?? null;
            const unavailableLevels = levelItems.filter(
              (item) => !conformalMeta?.levels?.[item.key]?.available,
            );
            const widthValues = levelItems
              .map((item) => conformalMeta?.levels?.[item.key]?.avg_interval_width ?? 0)
              .filter((w) => w > 0);
            const maxWidth = widthValues.length > 0 ? Math.max(...widthValues) : 1;
            const clsChartData = levelItems
              .filter((item) => conformalMeta?.levels?.[item.key]?.available)
              .map((item) => {
                const summary = conformalMeta!.levels[item.key]!;
                return {
                  level: item.label,
                  singleton_pct: Number(((summary.singleton_rate ?? 0) * 100).toFixed(1)),
                  ambiguous_pct: Number(((summary.ambiguous_rate ?? 0) * 100).toFixed(1)),
                  empty_pct: Number(((summary.empty_set_rate ?? 0) * 100).toFixed(1)),
                };
              });

            return (
              <div
                role="region"
                aria-label="Conformal prediction and uncertainty calibration"
                className="space-y-4 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      Conformal Prediction &amp; Uncertainty Calibration
                    </p>
                    <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                      Distribution-free finite-sample intervals and prediction sets calibrated strictly
                      on held-out test rows.
                    </p>
                  </div>
                  {conformalMeta?.available ? (
                    <div
                      role="group"
                      aria-label="Conformal confidence level"
                      className="inline-flex rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-1 dark:border-[#2E2E2E] dark:bg-[#141414]"
                    >
                      {levelItems.map((item) => {
                        const lvlMeta = conformalMeta.levels?.[item.key];
                        const isAvail = Boolean(lvlMeta?.available);
                        const isSelected = conformalLevel === item.level;
                        return (
                          <button
                            key={item.key}
                            type="button"
                            disabled={!isAvail}
                            aria-pressed={isSelected}
                            title={
                              isAvail
                                ? `${item.label} nominal confidence`
                                : `Requires >= ${lvlMeta?.min_samples_required ?? 19} held-out rows`
                            }
                            onClick={() => setConformalLevel(item.level)}
                            className={`rounded-md px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                              isSelected
                                ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                                : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                            }`}
                          >
                            {item.label}
                          </button>
                        );
                      })}
                    </div>
                  ) : null}
                </div>

                {!conformalMeta ? (
                  <p className="rounded-lg border border-dashed border-[#D6D0C2] bg-[#F5F2EB]/60 px-3.5 py-2.5 text-xs text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#121212]/60 dark:text-[#898989]">
                    Retrain an experiment to unlock split-conformal prediction intervals and
                    set-valued uncertainty calibration.
                  </p>
                ) : !conformalMeta.available ? (
                  <p className="rounded-lg border border-dashed border-[#D6D0C2] bg-[#F5F2EB]/60 px-3.5 py-2.5 text-xs text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#121212]/60 dark:text-[#898989]">
                    {conformalMeta.unavailable_reason ??
                      "Split-conformal calibration is unavailable for this experiment."}
                  </p>
                ) : (
                  <div className="space-y-4 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60">
                    {conformalMeta.non_exchangeable_warning ? (
                      <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
                        {conformalMeta.warning ??
                          "Chronological time-series residuals are non-exchangeable; intervals reflect tail-window errors."}
                      </div>
                    ) : null}

                    {unavailableLevels.length > 0 ? (
                      <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                        Unavailable levels:{" "}
                        {unavailableLevels
                          .map(
                            (u) =>
                              `${u.label} (requires >= ${conformalMeta.levels?.[u.key]?.min_samples_required ?? 19} held-out rows; current: ${conformalMeta.calibration_n})`,
                          )
                          .join(" · ")}
                      </p>
                    ) : null}

                    {conformalMeta.task_type === "regression" ? (
                      <>
                        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                            <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                              Half-Width (±)
                            </p>
                            <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                              {typeof activeLevelSummary?.q_hat === "number"
                                ? `±${formatMetric(activeLevelSummary.q_hat)}`
                                : "—"}
                            </p>
                          </div>
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                            <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                              Total Interval Width
                            </p>
                            <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                              {formatMetric(activeLevelSummary?.avg_interval_width)}
                              {typeof activeLevelSummary?.relative_width_pct === "number" ? (
                                <span className="ml-1.5 text-[11px] font-normal text-[#5E5A50] dark:text-[#898989]">
                                  ({activeLevelSummary.relative_width_pct.toFixed(1)}%{" "}
                                  {conformalMeta.scale_reference?.toUpperCase() ?? "IQR"})
                                </span>
                              ) : null}
                            </p>
                          </div>
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                            <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                              Calibration Samples
                            </p>
                            <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                              n={conformalMeta.calibration_n}
                            </p>
                          </div>
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                            <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                              Calibration Coverage
                            </p>
                            <p className="mt-1 font-mono text-sm font-semibold text-[#006239] dark:text-[#3ECF8E]">
                              {typeof activeLevelSummary?.calibration_coverage === "number"
                                ? `${(activeLevelSummary.calibration_coverage * 100).toFixed(1)}%`
                                : "—"}
                            </p>
                          </div>
                        </div>

                        <div className="space-y-2 rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] p-3 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[11px] font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                            Interval Width Comparison Across Confidence Levels
                          </p>
                          {levelItems.map((item) => {
                            const lvl = conformalMeta.levels?.[item.key];
                            const width = lvl?.avg_interval_width ?? null;
                            const barPct =
                              lvl?.available && width !== null && maxWidth > 0
                                ? Math.max(6, Math.min(100, (width / maxWidth) * 100))
                                : 0;
                            return (
                              <div key={item.key} className="flex items-center gap-3 text-xs">
                                <span className="w-10 shrink-0 font-mono text-[#5E5A50] dark:text-[#A1A1A1]">
                                  {item.label}
                                </span>
                                <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-[#F0ECE3] dark:bg-[#232323]">
                                  <div
                                    className={`h-full rounded-full transition-all ${
                                      conformalLevel === item.level
                                        ? "bg-[#006239] dark:bg-[#3ECF8E]"
                                        : "bg-[#8A8478] dark:bg-[#52525B]"
                                    }`}
                                    style={{ width: `${barPct.toFixed(1)}%` }}
                                  />
                                </div>
                                <span className="w-24 shrink-0 text-right font-mono text-[11px] text-[#1F1E1B] dark:text-[#EDEDED]">
                                  {lvl?.available && typeof lvl.q_hat === "number"
                                    ? `±${formatMetric(lvl.q_hat)}`
                                    : `Req n≥${lvl?.min_samples_required ?? 19}`}
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      </>
                    ) : (
                      <>
                        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                            <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                              Avg Set Size
                            </p>
                            <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                              {formatMetric(activeLevelSummary?.avg_set_size)}
                            </p>
                          </div>
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                            <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                              Certain Singletons
                            </p>
                            <p className="mt-1 font-mono text-sm font-semibold text-[#006239] dark:text-[#3ECF8E]">
                              {typeof activeLevelSummary?.singleton_rate === "number"
                                ? `${(activeLevelSummary.singleton_rate * 100).toFixed(1)}%`
                                : "—"}
                            </p>
                          </div>
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                            <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                              Flagged for Review
                            </p>
                            <p className="mt-1 font-mono text-sm font-semibold text-amber-700 dark:text-amber-300">
                              {typeof activeLevelSummary?.ambiguous_rate === "number" ||
                              typeof activeLevelSummary?.empty_set_rate === "number"
                                ? `${(((activeLevelSummary?.ambiguous_rate ?? 0) + (activeLevelSummary?.empty_set_rate ?? 0)) * 100).toFixed(1)}%`
                                : "—"}
                            </p>
                          </div>
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                            <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                              Prob Threshold
                            </p>
                            <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                              {formatMetric(activeLevelSummary?.prob_threshold)}
                            </p>
                          </div>
                        </div>

                        {clsChartData.length > 0 ? (
                          <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] p-3 dark:border-[#262626] dark:bg-[#171717]">
                            <div className="h-48 w-full">
                              <ResponsiveContainer width="100%" height="100%">
                                <BarChart data={clsChartData}>
                                  <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} />
                                  <XAxis
                                    dataKey="level"
                                    stroke={chartTheme.axis}
                                    tick={{ fill: chartTheme.tick, fontSize: 11 }}
                                  />
                                  <YAxis
                                    domain={[0, 100]}
                                    unit="%"
                                    stroke={chartTheme.axis}
                                    tick={{ fill: chartTheme.tick, fontSize: 11 }}
                                  />
                                  <Tooltip
                                    contentStyle={conformalTooltipStyle}
                                    itemStyle={conformalTooltipText}
                                    labelStyle={conformalTooltipText}
                                  />
                                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                                  <Bar
                                    dataKey="singleton_pct"
                                    stackId="set"
                                    name="Singletons (%)"
                                    fill={isDarkTheme ? "#3ECF8E" : "#006239"}
                                  />
                                  <Bar
                                    dataKey="ambiguous_pct"
                                    stackId="set"
                                    name="Ambiguous >1 (%)"
                                    fill={isDarkTheme ? "#FBBF24" : "#D97706"}
                                  />
                                  <Bar
                                    dataKey="empty_pct"
                                    stackId="set"
                                    name="Empty Set (%)"
                                    fill={isDarkTheme ? "#FB7185" : "#E11D48"}
                                  />
                                </BarChart>
                              </ResponsiveContainer>
                            </div>
                          </div>
                        ) : null}
                      </>
                    )}
                  </div>
                )}
              </div>
            );
          })()}

          {(() => {
            const isDarkTheme = resolvedTheme === "dark";
            const fairnessTooltipStyle = {
              backgroundColor: isDarkTheme ? "#171717" : "#FCFBF8",
              borderColor: isDarkTheme ? "#2E2E2E" : "#E4DFD3",
              borderRadius: "0.5rem",
              fontSize: "12px",
            };
            const fairnessTooltipText = {
              color: isDarkTheme ? "#F5F5F4" : "#1F1E1B",
            };
            const diRatio = fairnessResult?.summary.disparate_impact_ratio ?? null;
            const diBadge =
              diRatio === null
                ? {
                    label: "N/A",
                    className:
                      "border-[#E4DFD3] bg-[#F0ECE3] text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#A1A1A1]",
                  }
                : diRatio >= 0.8
                  ? {
                      label: "Pass (4/5 Rule)",
                      className:
                        "border-[#3ECF8E]/35 bg-[#E6F4EC] text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]",
                    }
                  : diRatio >= 0.65
                    ? {
                        label: "Caution",
                        className:
                          "border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200",
                      }
                    : {
                        label: "Disparity",
                        className:
                          "border-rose-300 bg-rose-50 text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200",
                      };

            return (
              <div
                role="region"
                aria-label="Fairness and subgroup slicing audit"
                className="space-y-4 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      Subgroup Slicing, Fairness &amp; Bias Audit
                    </p>
                    <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                      Inspect subgroup performance and disparate impact across any non-target
                      dataset column—including sensitive attributes dropped from training.
                    </p>
                  </div>
                </div>

                <div className="grid gap-3 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-3.5 dark:border-[#262626] dark:bg-[#121212]/60 md:grid-cols-2 lg:grid-cols-5">
                  <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                    Slice Column
                    <select
                      aria-label="Fairness slice column"
                      value={fairnessSliceColumn}
                      onChange={(e) => {
                        setFairnessSliceColumn(e.target.value);
                        setFairnessReferenceGroup("");
                      }}
                      className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                    >
                      {fairnessSliceOptions.length === 0 ? (
                        <option value="">No slice columns</option>
                      ) : null}
                      {fairnessSliceOptions.map((col) => (
                        <option key={col.name} value={col.name}>
                          {col.name} ({col.effective_type})
                        </option>
                      ))}
                    </select>
                  </label>

                  {activeExperiment.task_type === "classification" ? (
                    <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                      Positive Class
                      <select
                        aria-label="Fairness positive class"
                        value={fairnessPositiveLabel}
                        onChange={(e) => setFairnessPositiveLabel(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                      >
                        <option value="">Auto</option>
                        {fairnessClassOptions.map((lbl) => (
                          <option key={lbl} value={lbl}>
                            {lbl}
                          </option>
                        ))}
                      </select>
                    </label>
                  ) : null}

                  <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                    Reference Group
                    <select
                      aria-label="Fairness reference group"
                      value={fairnessReferenceGroup}
                      onChange={(e) => setFairnessReferenceGroup(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                    >
                      <option value="">Auto (Largest Subgroup)</option>
                      {(fairnessResult?.slice_column === fairnessSliceColumn
                        ? fairnessResult.subgroups
                        : []
                      ).map((sg) => (
                        <option key={sg.group} value={sg.group}>
                          {sg.group} (n={sg.count})
                        </option>
                      ))}
                    </select>
                  </label>

                  {selectedFairnessColumnMeta?.effective_type === "numeric" ? (
                    <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                      Quantile Bins
                      <select
                        aria-label="Fairness quantile bins"
                        value={fairnessNumBins}
                        onChange={(e) => setFairnessNumBins(Number(e.target.value))}
                        className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                      >
                        {[2, 3, 4, 5, 6].map((bins) => (
                          <option key={bins} value={bins}>
                            {bins} bins
                          </option>
                        ))}
                      </select>
                    </label>
                  ) : null}

                  <div className="flex items-end">
                    <button
                      type="button"
                      disabled={
                        runningFairness ||
                        !fairnessSliceColumn ||
                        !activeExperiment.artifact_path
                      }
                      onClick={() => void handleRunFairnessAudit()}
                      className="w-full rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:bg-[#006239] dark:hover:bg-[#007746]"
                    >
                      {runningFairness ? "Auditing…" : "Run Fairness Audit"}
                    </button>
                  </div>
                </div>

                {fairnessError ? (
                  <p
                    role="alert"
                    className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
                  >
                    {fairnessError}
                  </p>
                ) : null}

                {fairnessResult ? (
                  <div className="space-y-4 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-xs text-[#5E5A50] dark:text-[#A1A1A1]">
                        {fairnessResult.scope_disclosure}
                      </p>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded-full border border-[#E4DFD3] bg-[#FCFBF8] px-2.5 py-0.5 text-[11px] font-medium text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#171717] dark:text-[#EDEDED]">
                          {fairnessResult.evaluated_on === "held_out"
                            ? "Held-out test split"
                            : "Full dataset"}{" "}
                          · {fairnessResult.evaluated_rows} rows
                        </span>
                        {fairnessResult.positive_label ? (
                          <span className="rounded-full border border-[#E4DFD3] bg-[#FCFBF8] px-2.5 py-0.5 font-mono text-[11px] text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#171717] dark:text-[#A1A1A1]">
                            Positive: {fairnessResult.positive_label}
                          </span>
                        ) : null}
                      </div>
                    </div>

                    {fairnessResult.warnings.length > 0 ? (
                      <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
                        {fairnessResult.warnings.map((w, idx) => (
                          <p key={idx}>{w}</p>
                        ))}
                      </div>
                    ) : null}

                    {fairnessResult.task_type === "classification" ? (
                      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                        <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            Disparate Impact Ratio
                          </p>
                          <div className="mt-1 flex flex-wrap items-center gap-2">
                            <span className="font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                              {typeof diRatio === "number" ? diRatio.toFixed(2) : "N/A"}
                            </span>
                            <span
                              className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${diBadge.className}`}
                            >
                              {diBadge.label}
                            </span>
                          </div>
                        </div>
                        <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            Demographic Parity Gap
                          </p>
                          <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {formatMetric(fairnessResult.summary.demographic_parity_diff)}
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            Equal Opportunity Gap
                          </p>
                          <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {formatMetric(fairnessResult.summary.equal_opportunity_gap)}
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            Equalized Odds Gap
                          </p>
                          <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {formatMetric(fairnessResult.summary.equalized_odds_gap)}
                          </p>
                        </div>
                      </div>
                    ) : (
                      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                        <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            Worst/Best RMSE Ratio
                          </p>
                          <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {typeof fairnessResult.summary.worst_group_rmse_ratio === "number"
                              ? `${fairnessResult.summary.worst_group_rmse_ratio.toFixed(2)}x`
                              : "N/A"}
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            Worst Group RMSE
                          </p>
                          <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {formatMetric(fairnessResult.summary.worst_group_rmse)}
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            Best Group RMSE
                          </p>
                          <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {formatMetric(fairnessResult.summary.best_group_rmse)}
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 dark:border-[#262626] dark:bg-[#171717]">
                          <p className="text-[10px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                            Max |Mean Residual|
                          </p>
                          <p className="mt-1 font-mono text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {formatMetric(fairnessResult.summary.max_abs_mean_residual)}
                          </p>
                        </div>
                      </div>
                    )}

                    <div className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] p-3 dark:border-[#262626] dark:bg-[#171717]">
                      <div className="h-56 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={fairnessResult.subgroups}>
                            <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} />
                            <XAxis
                              dataKey="group"
                              stroke={chartTheme.axis}
                              tick={{ fill: chartTheme.tick, fontSize: 11 }}
                            />
                            <YAxis
                              stroke={chartTheme.axis}
                              tick={{ fill: chartTheme.tick, fontSize: 11 }}
                            />
                            <Tooltip
                              contentStyle={fairnessTooltipStyle}
                              itemStyle={fairnessTooltipText}
                              labelStyle={fairnessTooltipText}
                            />
                            <Legend wrapperStyle={{ fontSize: "12px" }} />
                            {fairnessResult.task_type === "regression" ? (
                              <ReferenceLine y={0} stroke={chartTheme.tick} strokeDasharray="3 3" />
                            ) : null}
                            {fairnessResult.task_type === "classification" ? (
                              <>
                                <Bar
                                  dataKey="positive_rate"
                                  name="Selection Rate"
                                  fill={isDarkTheme ? "#3ECF8E" : "#006239"}
                                  radius={[4, 4, 0, 0]}
                                />
                                <Bar
                                  dataKey="recall"
                                  name="TPR (Recall)"
                                  fill={isDarkTheme ? "#60A5FA" : "#2563EB"}
                                  radius={[4, 4, 0, 0]}
                                />
                              </>
                            ) : (
                              <>
                                <Bar
                                  dataKey="rmse"
                                  name="RMSE"
                                  fill={isDarkTheme ? "#3ECF8E" : "#006239"}
                                  radius={[4, 4, 0, 0]}
                                />
                                <Bar
                                  dataKey="mean_residual"
                                  name="Mean Residual"
                                  fill={isDarkTheme ? "#FBBF24" : "#D97706"}
                                  radius={[4, 4, 0, 0]}
                                />
                              </>
                            )}
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                      {fairnessResult.task_type === "classification" ? (
                        <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                          <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                            <tr>
                              <th className="whitespace-nowrap px-3 py-2">Subgroup</th>
                              <th className="whitespace-nowrap px-3 py-2">Count</th>
                              <th className="whitespace-nowrap px-3 py-2">Selection Rate</th>
                              <th className="whitespace-nowrap px-3 py-2">Actual Pos Rate</th>
                              <th className="whitespace-nowrap px-3 py-2">Accuracy</th>
                              <th className="whitespace-nowrap px-3 py-2">Precision</th>
                              <th className="whitespace-nowrap px-3 py-2">TPR (Recall)</th>
                              <th className="whitespace-nowrap px-3 py-2">FPR</th>
                              <th className="whitespace-nowrap px-3 py-2">F1</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#E4DFD3] bg-[#FCFBF8] text-[#1F1E1B] dark:divide-[#2A2A2A] dark:bg-[#171717] dark:text-[#EDEDED]">
                            {fairnessResult.subgroups.map((sg) => (
                              <tr key={sg.group}>
                                <td className="whitespace-nowrap px-3 py-2 font-medium">
                                  <span>{sg.group}</span>
                                  {sg.group === fairnessResult.reference_group ? (
                                    <span className="ml-1.5 rounded bg-[#E6F4EC] px-1.5 py-0.5 text-[10px] font-semibold text-[#006239] dark:bg-[#006239]/20 dark:text-[#3ECF8E]">
                                      Reference
                                    </span>
                                  ) : null}
                                  {sg.low_sample ? (
                                    <span className="ml-1.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900 dark:bg-amber-950/70 dark:text-amber-200">
                                      Low n (&lt;10)
                                    </span>
                                  ) : null}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">{sg.count}</td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.positive_rate)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.actual_positive_rate)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.accuracy)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.precision)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.recall)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.fpr)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.f1)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      ) : (
                        <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                          <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                            <tr>
                              <th className="whitespace-nowrap px-3 py-2">Subgroup</th>
                              <th className="whitespace-nowrap px-3 py-2">Count</th>
                              <th className="whitespace-nowrap px-3 py-2">Mean Actual</th>
                              <th className="whitespace-nowrap px-3 py-2">Mean Predicted</th>
                              <th className="whitespace-nowrap px-3 py-2">RMSE</th>
                              <th className="whitespace-nowrap px-3 py-2">MAE</th>
                              <th className="whitespace-nowrap px-3 py-2">Mean Residual</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#E4DFD3] bg-[#FCFBF8] text-[#1F1E1B] dark:divide-[#2A2A2A] dark:bg-[#171717] dark:text-[#EDEDED]">
                            {fairnessResult.subgroups.map((sg) => (
                              <tr key={sg.group}>
                                <td className="whitespace-nowrap px-3 py-2 font-medium">
                                  <span>{sg.group}</span>
                                  {sg.group === fairnessResult.reference_group ? (
                                    <span className="ml-1.5 rounded bg-[#E6F4EC] px-1.5 py-0.5 text-[10px] font-semibold text-[#006239] dark:bg-[#006239]/20 dark:text-[#3ECF8E]">
                                      Reference
                                    </span>
                                  ) : null}
                                  {sg.low_sample ? (
                                    <span className="ml-1.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900 dark:bg-amber-950/70 dark:text-amber-200">
                                      Low n (&lt;10)
                                    </span>
                                  ) : null}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">{sg.count}</td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.mean_actual)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.mean_predicted)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.rmse)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.mae)}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono">
                                  {formatMetric(sg.mean_residual)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                    </div>
                  </div>
                ) : null}
              </div>
            );
          })()}

          <div className="flex flex-wrap items-center gap-2 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]">
            <button
              type="button"
              onClick={() => {
                void exportExperimentMetrics(accessToken, activeExperiment.id, "csv")
                  .then((blob) => triggerBlobDownload(blob, `${activeExperiment.name}_metrics.csv`))
                  .catch((err) =>
                    setErrorMessage(err instanceof Error ? err.message : "Failed to export CSV."),
                  );
              }}
              className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
            >
              Export Metrics CSV
            </button>
            <button
              type="button"
              onClick={() => {
                void exportExperimentMetrics(accessToken, activeExperiment.id, "json")
                  .then((blob) =>
                    triggerBlobDownload(blob, `${activeExperiment.name}_metrics.json`),
                  )
                  .catch((err) =>
                    setErrorMessage(err instanceof Error ? err.message : "Failed to export JSON."),
                  );
              }}
              className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
            >
              Export Metrics JSON
            </button>
            {activeExperiment.status === "succeeded" && activeExperiment.artifact_path ? (
              <Link
                href={`/playground?experimentId=${activeExperiment.id}`}
                className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
              >
                Try in Playground
              </Link>
            ) : null}
          </div>

          {activeExperiment.artifact_path ? (
            <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-950 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
              <p className="font-semibold">Model Artifact Export (.joblib)</p>
              <p className="mt-1">
                Security warning: Serialized Python models (.joblib) should only be loaded from
                trusted sources and compatible Python/scikit-learn environments.
              </p>
              <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                <label className="inline-flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={ackModelWarning}
                    onChange={(e) => setAckModelWarning(e.target.checked)}
                    className="accent-[#006239] dark:accent-[#3ECF8E]"
                  />
                  <span>
                    I understand serialized Python models should only be loaded from trusted sources
                    and compatible environments.
                  </span>
                </label>
                <button
                  type="button"
                  disabled={!ackModelWarning || exportingModel}
                  onClick={() => {
                    setExportingModel(true);
                    void exportExperimentModel(accessToken, activeExperiment.id, true)
                      .then((blob) =>
                        triggerBlobDownload(blob, `${activeExperiment.name}_model.joblib`),
                      )
                      .catch((err) =>
                        setErrorMessage(
                          err instanceof Error ? err.message : "Failed to download model.",
                        ),
                      )
                      .finally(() => setExportingModel(false));
                  }}
                  className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                >
                  {exportingModel ? "Downloading…" : "Download Model (.joblib)"}
                </button>
              </div>
            </div>
          ) : null}

          <AiExplanationCard
            accessToken={accessToken}
            datasetId={datasetId}
            scope="experiment"
            experimentId={activeExperiment.id}
            title="AI Experiment Interpretation"
          />
            </div>
          ) : activeExperiment.status === "running" || activeExperiment.status === "queued" ? (
            <div className="space-y-3 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                    Experiment in progress: {activeExperiment.name}
                  </h3>
                  <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
                    {activeExperiment.task_type} · target: {activeExperiment.target_column} ·
                    status: <span className="uppercase">{activeExperiment.status}</span>
                  </p>
                </div>
                <button
                  type="button"
                  disabled={refreshingActive}
                  onClick={() => void handleRefreshActiveExperiment()}
                  className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                >
                  {refreshingActive ? "Refreshing..." : "Refresh Status"}
                </button>
              </div>
              <p className="rounded bg-[#F0ECE3] px-3 py-2 text-xs text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                Training is still running in the background worker. Click Refresh Status to check
                for completion or updated metrics.
              </p>
            </div>
          ) : (
            <div className="space-y-3 rounded-xl border border-rose-200 bg-[#FCFBF8] p-5 shadow-sm dark:border-rose-800/80 dark:bg-[#171717]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                    Experiment failed: {activeExperiment.name}
                  </h3>
                  <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
                    {activeExperiment.task_type} · target: {activeExperiment.target_column}
                  </p>
                </div>
                <span className="rounded bg-rose-100 px-2 py-0.5 text-[11px] font-medium uppercase text-rose-800 dark:bg-rose-950/70 dark:text-rose-200">
                  {activeExperiment.status}
                </span>
              </div>
              <p
                role="alert"
                className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
              >
                {activeExperiment.error_message_safe ??
                  "This experiment did not complete successfully. Please check your configuration and run it again."}
              </p>
            </div>
          )}
        </div>
      ) : null}

      <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
            Experiment History &amp; Comparison
          </h3>
          <button
            type="button"
            disabled={comparing || compareIds.length < 2}
            onClick={() => void handleCompareSelected()}
            className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1 text-xs font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
          >
            {comparing ? "Comparing..." : `Compare Selected (${compareIds.length})`}
          </button>
        </div>

        {loadingList ? (
          <p className="mt-2 text-xs text-[#5E5A50] dark:text-[#898989]">
            Loading experiment history...
          </p>
        ) : experiments.length === 0 ? (
          <p className="mt-2 text-xs text-[#5E5A50] dark:text-[#898989]">
            No training experiments yet. Configure a target and click Start Training above.
          </p>
        ) : (
          <ul className="mt-3 space-y-2">
            {experiments.map((exp) => {
              const isSelected = activeExperiment?.id === exp.id;
              return (
                <li
                  key={exp.id}
                  className={`flex flex-wrap items-center justify-between gap-3 rounded-lg border px-3 py-2.5 ${
                    isSelected
                      ? "border-[#3ECF8E]/50 bg-emerald-50/40 dark:border-[#3ECF8E]/40 dark:bg-[#006239]/10"
                      : "border-transparent hover:border-slate-200 dark:hover:border-[#2A2A2A]"
                  }`}
                >
                  <label className="flex items-center gap-2.5 text-sm text-[#1F1E1B] dark:text-[#EDEDED]">
                    <input
                      type="checkbox"
                      checked={compareIds.includes(exp.id)}
                      onChange={() =>
                        setCompareIds((prev) =>
                          prev.includes(exp.id)
                            ? prev.filter((id) => id !== exp.id)
                            : [...prev, exp.id],
                        )
                      }
                      className="accent-[#006239] dark:accent-[#3ECF8E]"
                    />
                    <div>
                      <div className="font-medium">
                        {exp.name}{" "}
                        <span className="ml-1 rounded bg-[#F0ECE3] px-1.5 py-0.5 text-[10px] uppercase text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                          {exp.status}
                        </span>
                      </div>
                      <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                        {exp.task_type} · target: {exp.target_column}
                        {exp.best_model_name ? ` · best: ${exp.best_model_name}` : ""}
                      </p>
                    </div>
                  </label>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => handleSelectExperiment(exp)}
                      className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                    >
                      View
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setDeleteError(null);
                        setExperimentToDelete(exp);
                      }}
                      className="rounded-md border border-rose-200 bg-[#FCFBF8] px-2.5 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 dark:border-rose-800/80 dark:bg-[#171717] dark:text-rose-300 dark:hover:bg-rose-950/60"
                    >
                      Delete
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}

        {comparison ? (
          <div className="mt-4 overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
            <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
              <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                <tr>
                  <th className="px-3 py-2">Experiment</th>
                  <th className="px-3 py-2">Target</th>
                  <th className="px-3 py-2">Best Model</th>
                  <th className="px-3 py-2">
                    {comparison.task_type === "classification" ? "Best F1 (W)" : "Best RMSE"}
                  </th>
                  <th className="px-3 py-2">
                    {comparison.task_type === "classification" ? "Baseline F1 (W)" : "Baseline RMSE"}
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E4DFD3] text-[#5E5A50] dark:divide-[#2A2A2A] dark:text-[#A1A1A1]">
                {comparison.items.map((item) => (
                  <tr key={item.experiment_id}>
                    <td className="px-3 py-2 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                      {item.name}
                    </td>
                    <td className="px-3 py-2">{item.target_column}</td>
                    <td className="px-3 py-2">{item.best_model_name ?? "—"}</td>
                    <td className="px-3 py-2 font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      {comparison.task_type === "classification"
                        ? formatMetric(item.best_metrics.f1_weighted)
                        : formatMetric(item.best_metrics.rmse)}
                    </td>
                    <td className="px-3 py-2">
                      {comparison.task_type === "classification"
                        ? formatMetric(item.baseline_metrics.f1_weighted)
                        : formatMetric(item.baseline_metrics.rmse)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </div>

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
        loading={deletingExperiment}
        errorMessage={deleteError}
        onConfirm={() => void handleConfirmDeleteExperiment()}
        onCancel={() => {
          if (!deletingExperiment) {
            setExperimentToDelete(null);
            setDeleteError(null);
          }
        }}
      />
    </section>
  );
}
