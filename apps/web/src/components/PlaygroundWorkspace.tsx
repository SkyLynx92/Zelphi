"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  Fragment,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
} from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { useAuth } from "@/components/AuthProvider";
import { useTheme } from "@/components/ThemeProvider";
import {
  analyzeBatchDrift,
  formatModelName,
  getExperimentInferenceSchema,
  listExperiments,
  predictBatchWithExperiment,
  predictWithExperiment,
  type ConformalConfidenceLevel,
  type ConformalLevelKey,
  type DriftBinItem,
  type DriftReportResponse,
  type DriftStatus,
  type ExperimentRecord,
  type FeatureDriftItem,
  type InferenceFeatureSchema,
  type InferenceSchemaResponse,
  type PredictResponse,
} from "@/lib/api";
import { getChartTheme } from "@/lib/theme";

const MAX_BATCH_FILE_BYTES = 5 * 1024 * 1024;

function escapeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "";
  const text = String(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replaceAll('"', '""')}"`;
  }
  return text;
}

function buildSampleInputCsv(features: InferenceFeatureSchema[]): string {
  const header = features.map((feat) => escapeCsvCell(feat.name)).join(",");
  const row = features.map((feat) => escapeCsvCell(feat.default_value)).join(",");
  return `${header}\n${row}\n`;
}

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

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function readBlobText(blob: Blob): Promise<string> {
  if (typeof blob.text === "function") {
    return await blob.text();
  }
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(reader.error ?? new Error("Failed to read CSV blob."));
    reader.readAsText(blob);
  });
}

type BatchPredictionResult = {
  blob: Blob;
  filename: string;
  totalRows: number;
  headers: string[];
  previewRows: string[][];
};

function parseCsvPreview(
  csvText: string,
  maxPreviewRows = 20,
): { headers: string[]; previewRows: string[][]; totalRows: number } {
  const normalized = csvText.replace(/^\uFEFF/, "");
  if (!normalized.trim()) {
    return { headers: [], previewRows: [], totalRows: 0 };
  }

  let headers: string[] = [];
  const previewRows: string[][] = [];
  let totalRows = 0;

  let currentRow: string[] = [];
  let currentField = "";
  let inQuotes = false;
  let hasRowContent = false;
  let parsedHeader = false;
  let collectingFields = true;

  const finalizeRow = () => {
    if (!hasRowContent && currentRow.length === 0 && currentField === "") {
      return;
    }
    if (collectingFields) {
      currentRow.push(currentField);
      if (!parsedHeader) {
        headers = currentRow;
        parsedHeader = true;
      } else {
        previewRows.push(currentRow);
        totalRows += 1;
        if (previewRows.length >= maxPreviewRows) {
          collectingFields = false;
        }
      }
    } else {
      totalRows += 1;
    }
    currentRow = [];
    currentField = "";
    hasRowContent = false;
  };

  for (let i = 0; i < normalized.length; i += 1) {
    const ch = normalized[i]!;
    if (inQuotes) {
      if (ch === '"') {
        if (normalized[i + 1] === '"') {
          if (collectingFields) currentField += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else if (collectingFields) {
        currentField += ch;
      }
      hasRowContent = true;
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
      hasRowContent = true;
      continue;
    }
    if (ch === ",") {
      if (collectingFields) {
        currentRow.push(currentField);
        currentField = "";
      }
      hasRowContent = true;
      continue;
    }
    if (ch === "\r") {
      if (normalized[i + 1] === "\n") {
        i += 1;
      }
      finalizeRow();
      continue;
    }
    if (ch === "\n") {
      finalizeRow();
      continue;
    }
    if (collectingFields) {
      currentField += ch;
    }
    if (ch.trim() !== "") {
      hasRowContent = true;
    }
  }

  if (hasRowContent || currentRow.length > 0 || currentField !== "") {
    finalizeRow();
  }

  return { headers, previewRows, totalRows };
}

function buildDefaultFormValues(features: InferenceFeatureSchema[]): Record<string, string> {
  const values: Record<string, string> = {};
  for (const feat of features) {
    values[feat.name] =
      feat.default_value !== null && feat.default_value !== undefined
        ? String(feat.default_value)
        : "";
  }
  return values;
}

function formatDriftStatusLabel(status: DriftStatus): string {
  if (status === "significant") return "Significant Drift";
  if (status === "moderate") return "Moderate Drift";
  return "Stable";
}

function driftStatusBadgeClass(status: DriftStatus): string {
  if (status === "significant") {
    return "border-rose-200 bg-rose-50 text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200";
  }
  if (status === "moderate") {
    return "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200";
  }
  return "border-[#3ECF8E]/35 bg-[#E6F4EC] text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]";
}

function formatDriftMetric(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

function formatSignedDeltaPct(delta: number): string {
  const pct = delta * 100;
  const sign = pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(1)}%`;
}

function DriftComparisonChart({
  bins,
  isDark,
}: {
  bins: DriftBinItem[];
  isDark: boolean;
}) {
  const chartTheme = getChartTheme(isDark ? "dark" : "light");
  const tooltipContentStyle = {
    backgroundColor: isDark ? "#171717" : "#FCFBF8",
    borderColor: isDark ? "#2E2E2E" : "#E4DFD3",
    borderRadius: "0.5rem",
    fontSize: "12px",
  };
  const tooltipTextStyle = {
    color: isDark ? "#F5F5F4" : "#1F1E1B",
  };

  if (bins.length === 0) {
    return (
      <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
        Distribution chart unavailable for this column.
      </p>
    );
  }

  return (
    <div className="h-52 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={bins} margin={{ top: 8, right: 12, bottom: 8, left: -12 }}>
          <CartesianGrid stroke={chartTheme.grid} strokeDasharray="3 3" />
          <XAxis
            dataKey="label"
            tick={{ fill: chartTheme.tick, fontSize: 11 }}
            stroke={chartTheme.axis}
            interval={0}
            angle={bins.length > 6 ? -20 : 0}
            textAnchor={bins.length > 6 ? "end" : "middle"}
            height={bins.length > 6 ? 48 : 28}
          />
          <YAxis
            tick={{ fill: chartTheme.tick, fontSize: 11 }}
            stroke={chartTheme.axis}
            unit="%"
          />
          <Tooltip
            contentStyle={tooltipContentStyle}
            itemStyle={tooltipTextStyle}
            labelStyle={tooltipTextStyle}
            cursor={{ fill: chartTheme.cursorFill }}
          />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <Bar
            dataKey="baseline_pct"
            name="Baseline (%)"
            fill={isDark ? "#52525B" : "#9CA3AF"}
            radius={[3, 3, 0, 0]}
          />
          <Bar
            dataKey="batch_pct"
            name="Batch (%)"
            fill={isDark ? "#3ECF8E" : "#006239"}
            radius={[3, 3, 0, 0]}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function PlaygroundWorkspace() {
  const { user, accessToken, loading: authLoading } = useAuth();
  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme === "dark";
  const searchParams = useSearchParams();
  const requestedExperimentId = searchParams.get("experimentId") ?? "";

  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [selectedExperimentId, setSelectedExperimentId] = useState<string>("");
  const [schema, setSchema] = useState<InferenceSchemaResponse | null>(null);
  const [formValues, setFormValues] = useState<Record<string, string>>({});
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);

  const [loadingList, setLoadingList] = useState(false);
  const [loadingSchema, setLoadingSchema] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [mode, setMode] = useState<"single" | "batch">("single");
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchRunning, setBatchRunning] = useState(false);
  const [batchStatus, setBatchStatus] = useState<string | null>(null);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResult | null>(null);
  const [driftLoading, setDriftLoading] = useState(false);
  const [driftReport, setDriftReport] = useState<DriftReportResponse | null>(null);
  const [driftError, setDriftError] = useState<string | null>(null);
  const [expandedDriftFeature, setExpandedDriftFeature] = useState<string | null>(null);
  const driftAbortRef = useRef<AbortController | null>(null);
  const batchRunSeqRef = useRef(0);
  const [singleConformalLevel, setSingleConformalLevel] = useState<ConformalConfidenceLevel>(0.9);
  const [includeBatchConformal, setIncludeBatchConformal] = useState(false);
  const [batchConformalLevel, setBatchConformalLevel] = useState<ConformalConfidenceLevel>(0.9);

  const resetDriftState = useCallback(() => {
    batchRunSeqRef.current += 1;
    driftAbortRef.current?.abort();
    driftAbortRef.current = null;
    setDriftLoading(false);
    setDriftReport(null);
    setDriftError(null);
    setExpandedDriftFeature(null);
  }, []);

  useEffect(() => {
    return () => {
      driftAbortRef.current?.abort();
    };
  }, []);

  const loadSucceededExperiments = useCallback(
    async (signal?: AbortSignal) => {
      if (!accessToken) {
        setExperiments([]);
        return;
      }
      setLoadingList(true);
      setErrorMessage(null);
      try {
        const result = await listExperiments(accessToken, {
          status: "succeeded",
          limit: 100,
          signal,
        });
        const usable = result.items.filter((exp) => Boolean(exp.artifact_path));
        setExperiments(usable);
        setSelectedExperimentId((prev) => {
          if (requestedExperimentId && usable.some((e) => e.id === requestedExperimentId)) {
            return requestedExperimentId;
          }
          if (prev && usable.some((e) => e.id === prev)) {
            return prev;
          }
          return usable[0]?.id ?? "";
        });
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorMessage(
          error instanceof Error ? error.message : "Failed to load trained models.",
        );
      } finally {
        setLoadingList(false);
      }
    },
    [accessToken, requestedExperimentId],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadSucceededExperiments(controller.signal);
    return () => controller.abort();
  }, [loadSucceededExperiments]);

  useEffect(() => {
    if (!accessToken || !selectedExperimentId) {
      setSchema(null);
      setFormValues({});
      setPrediction(null);
      return;
    }

    const controller = new AbortController();
    setLoadingSchema(true);
    setErrorMessage(null);
    setPrediction(null);
    setBatchStatus(null);
    setBatchError(null);
    setBatchResult(null);
    setIncludeBatchConformal(false);
    resetDriftState();

    void getExperimentInferenceSchema(accessToken, selectedExperimentId, controller.signal)
      .then((loaded) => {
        setSchema(loaded);
        setFormValues(buildDefaultFormValues(loaded.features));
        const levels = loaded.conformal?.levels;
        if (levels?.["0.90"]?.available) {
          setSingleConformalLevel(0.9);
          setBatchConformalLevel(0.9);
        } else if (levels?.["0.80"]?.available) {
          setSingleConformalLevel(0.8);
          setBatchConformalLevel(0.8);
        } else if (levels?.["0.95"]?.available) {
          setSingleConformalLevel(0.95);
          setBatchConformalLevel(0.95);
        } else {
          setSingleConformalLevel(0.9);
          setBatchConformalLevel(0.9);
        }
      })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setSchema(null);
        setFormValues({});
        setErrorMessage(
          error instanceof Error ? error.message : "Failed to load model input schema.",
        );
      })
      .finally(() => {
        setLoadingSchema(false);
      });

    return () => {
      controller.abort();
      driftAbortRef.current?.abort();
    };
  }, [accessToken, selectedExperimentId, resetDriftState]);

  const selectedExperiment = useMemo(
    () => experiments.find((exp) => exp.id === selectedExperimentId) ?? null,
    [experiments, selectedExperimentId],
  );
  const isChronologicalForecast =
    selectedExperiment?.config_json?.split_strategy === "chronological";
  const forecastMeta = selectedExperiment?.metrics_json?.forecast ?? null;

  function handleResetDefaults() {
    if (!schema) return;
    setFormValues(buildDefaultFormValues(schema.features));
    setPrediction(null);
    setErrorMessage(null);
  }

  async function handleRunPrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!accessToken || !selectedExperimentId || !schema) return;

    setPredicting(true);
    setErrorMessage(null);
    try {
      const payload: Record<string, string | number | null> = {};
      for (const feat of schema.features) {
        const raw = (formValues[feat.name] ?? "").trim();
        if (!raw) {
          payload[feat.name] = null;
        } else if (feat.kind === "numeric") {
          const parsed = Number(raw);
          payload[feat.name] = Number.isNaN(parsed) ? raw : parsed;
        } else {
          payload[feat.name] = raw;
        }
      }
      const result = await predictWithExperiment(
        accessToken,
        selectedExperimentId,
        payload,
        schema.conformal?.available ? singleConformalLevel : undefined,
      );
      setPrediction(result);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to run prediction.");
    } finally {
      setPredicting(false);
    }
  }

  function handleDownloadSampleInputCsv() {
    if (!schema || schema.features.length === 0) return;
    const csvContent = buildSampleInputCsv(schema.features);
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8" });
    const safeTarget = schema.target_column.replaceAll(/[^A-Za-z0-9._-]+/g, "_") || "model";
    triggerBlobDownload(blob, `${safeTarget}_sample_input.csv`);
    setBatchStatus(`Downloaded sample template "${safeTarget}_sample_input.csv".`);
    setBatchError(null);
  }

  function handleBatchFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null;
    event.target.value = "";
    setBatchStatus(null);
    setBatchError(null);
    setBatchResult(null);
    resetDriftState();
    if (!selected) {
      setBatchFile(null);
      return;
    }
    if (!selected.name.toLowerCase().endsWith(".csv")) {
      setBatchFile(null);
      setBatchError("Only .csv files are supported for batch predictions.");
      return;
    }
    if (selected.size === 0) {
      setBatchFile(null);
      setBatchError("Selected CSV file is empty.");
      return;
    }
    if (selected.size > MAX_BATCH_FILE_BYTES) {
      setBatchFile(null);
      setBatchError("Batch CSV exceeds the 5 MB upload limit.");
      return;
    }
    setBatchFile(selected);
  }

  const runSequentialDriftCheck = useCallback(
    async (experimentId: string, file: File, expectedSeq: number) => {
      if (!accessToken) return;
      driftAbortRef.current?.abort();
      const controller = new AbortController();
      driftAbortRef.current = controller;

      setDriftLoading(true);
      setDriftError(null);
      setDriftReport(null);
      setExpandedDriftFeature(null);
      try {
        const report = await analyzeBatchDrift(accessToken, experimentId, file, controller.signal);
        if (batchRunSeqRef.current !== expectedSeq || controller.signal.aborted) {
          return;
        }
        setDriftReport(report);
        if (report.features.length > 0) {
          setExpandedDriftFeature(report.features[0]!.feature);
        }
      } catch (error) {
        if (
          (error instanceof DOMException && error.name === "AbortError") ||
          batchRunSeqRef.current !== expectedSeq
        ) {
          return;
        }
        setDriftError(
          error instanceof Error ? error.message : "Failed to analyze batch data drift.",
        );
      } finally {
        if (batchRunSeqRef.current === expectedSeq) {
          setDriftLoading(false);
        }
      }
    },
    [accessToken],
  );

  async function handleRunBatchPredictions() {
    if (!accessToken || !selectedExperimentId || !batchFile) return;
    resetDriftState();
    const currentSeq = batchRunSeqRef.current;
    const experimentIdForRun = selectedExperimentId;
    const fileForRun = batchFile;

    setBatchRunning(true);
    setBatchError(null);
    setBatchStatus(null);
    setBatchResult(null);
    let scoredSuccessfully = false;
    try {
      const { blob, filename } = await predictBatchWithExperiment(
        accessToken,
        experimentIdForRun,
        fileForRun,
        includeBatchConformal
          ? { includeConformal: true, confidenceLevel: batchConformalLevel }
          : undefined,
      );
      const csvText = await readBlobText(blob);
      const { headers, previewRows, totalRows } = parseCsvPreview(csvText, 20);
      setBatchResult({
        blob,
        filename,
        totalRows,
        headers,
        previewRows,
      });
      setBatchStatus(
        `Scored ${totalRows.toLocaleString()} row${totalRows === 1 ? "" : "s"}. Preview ready below.`,
      );
      scoredSuccessfully = true;
    } catch (error) {
      setBatchError(
        error instanceof Error ? error.message : "Failed to score batch CSV predictions.",
      );
    } finally {
      setBatchRunning(false);
    }

    if (scoredSuccessfully && batchRunSeqRef.current === currentSeq) {
      await runSequentialDriftCheck(experimentIdForRun, fileForRun, currentSeq);
    }
  }

  function handleDownloadBatchResult() {
    if (!batchResult) return;
    triggerBlobDownload(batchResult.blob, batchResult.filename);
    setBatchStatus(`Downloaded "${batchResult.filename}".`);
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
          Interactive Inference Playground
        </h1>
        <p className="mt-2 text-sm text-[#5E5A50] dark:text-[#898989]">
          Sign in to test your trained Zelphi models interactively with live feature inputs.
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
            Live Model Inference
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
            Interactive Inference Playground
          </h1>
          <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
            Select any trained model and enter feature values to preview real-time predictions
            through its fitted preprocessing pipeline.
          </p>
        </div>

        <Link
          href="/experiments"
          className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-4 py-2 text-xs font-medium text-[#1F1E1B] transition-colors hover:bg-[#F0ECE3] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED] dark:hover:bg-[#2A2A2A]"
        >
          Back to Experiments
        </Link>
      </header>

      {errorMessage ? (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
        >
          {errorMessage}
        </div>
      ) : null}

      {loadingList ? (
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
          Loading trained models…
        </div>
      ) : experiments.length === 0 ? (
        <section className="rounded-xl border border-dashed border-[#D6D0C2] bg-[#FCFBF8] p-8 text-center shadow-sm dark:border-[#2E2E2E] dark:bg-[#171717]">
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
              <polygon points="6.25 4.25 16 10 6.25 15.75 6.25 4.25" />
            </svg>
          </div>
          <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
            No trained models ready for inference yet
          </h2>
          <p className="mx-auto mt-1 max-w-lg text-sm text-[#5E5A50] dark:text-[#898989]">
            Train a classification or regression model inside any dataset&apos;s Model Lab to test
            live predictions here.
          </p>
          <div className="mt-4 flex flex-wrap justify-center gap-3">
            <Link
              href="/projects"
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
            >
              Open Projects
            </Link>
            <Link
              href="/datasets"
              className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-4 py-2 text-xs font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED] dark:hover:bg-[#2A2A2A]"
            >
              Browse Datasets
            </Link>
          </div>
        </section>
      ) : (
        <>
          <section
            aria-label="Model selection"
            className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
          >
            <div className="grid gap-4 lg:grid-cols-4 lg:items-end">
              <div className="lg:col-span-2">
                <label
                  htmlFor="playground-model-select"
                  className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
                >
                  Trained Experiment
                </label>
                <select
                  id="playground-model-select"
                  value={selectedExperimentId}
                  onChange={(e) => setSelectedExperimentId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] focus:border-[#006239] focus:outline-none dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED] dark:focus:border-[#3ECF8E]"
                >
                  {experiments.map((exp) => (
                    <option key={exp.id} value={exp.id}>
                      {exp.name} ({exp.task_type} · {exp.target_column})
                    </option>
                  ))}
                </select>
              </div>

              <div className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-3 py-2 dark:border-[#262626] dark:bg-[#222222]">
                <p className="text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                  Task &amp; Target
                </p>
                <p className="mt-0.5 text-sm font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                  <span className="capitalize">
                    {schema?.task_type ?? selectedExperiment?.task_type ?? "—"}
                  </span>{" "}
                  ·{" "}
                  <span className="font-mono text-xs">
                    {schema?.target_column ?? selectedExperiment?.target_column ?? "—"}
                  </span>
                </p>
              </div>

              <div className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-3 py-2 dark:border-[#262626] dark:bg-[#222222]">
                <p className="text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                  Best Model
                </p>
                <p className="mt-0.5 text-sm font-medium text-[#006239] dark:text-[#3ECF8E]">
                  {formatModelName(
                    schema?.best_model_name ?? selectedExperiment?.best_model_name ?? null,
                  )}
                </p>
              </div>
            </div>
          </section>

          {isChronologicalForecast && selectedExperiment ? (
            <div
              role="note"
              className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#3ECF8E]/35 bg-[#E6F4EC]/70 px-4 py-3 text-xs text-[#1F1E1B] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#EDEDED]"
            >
              <div>
                <p className="font-semibold text-[#006239] dark:text-[#3ECF8E]">
                  Chronological Forecast Mode
                </p>
                <p className="mt-0.5 text-[#5E5A50] dark:text-[#A1A1A1]">
                  Single-Row defaults are pre-populated for the next period (t+1
                  {forecastMeta?.forecast_start_timestamp
                    ? `: ${forecastMeta.forecast_start_timestamp}`
                    : ""}
                  ). Batch CSV and Drift automatically derive calendar features from{" "}
                  <span className="font-mono">{forecastMeta?.time_column ?? selectedExperiment.config_json?.time_column ?? "time_column"}</span>.
                </p>
              </div>
              <Link
                href={`/datasets/${selectedExperiment.dataset_id}`}
                className="shrink-0 rounded-lg border border-[#3ECF8E]/40 bg-[#FCFBF8] px-3 py-1.5 font-medium text-[#006239] hover:bg-[#F0ECE3] dark:bg-[#171717] dark:text-[#3ECF8E] dark:hover:bg-[#232323]"
              >
                Open Model Lab Chart
              </Link>
            </div>
          ) : null}

          {schema && (schema.derived_features?.length ?? 0) > 0 ? (
            <div
              role="note"
              aria-label="Auto-engineered derived features"
              className="flex flex-wrap items-center gap-2 rounded-xl border border-[#E4DFD3] bg-[#F0ECE3]/80 px-4 py-2.5 text-xs text-[#5E5A50] dark:border-[#262626] dark:bg-[#171717] dark:text-[#A1A1A1]"
            >
              <span className="rounded-full border border-[#3ECF8E]/35 bg-[#E6F4EC] px-2 py-0.5 text-[11px] font-medium text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]">
                Auto-Engineered ({schema.derived_features!.length})
              </span>
              <span className="font-mono text-[#1F1E1B] dark:text-[#EDEDED]">
                {schema.derived_features!.map((d) => d.name).join(", ")}
              </span>
              <span>
                · Computed automatically from raw inputs during Single-Row &amp; Batch CSV
                inference.
              </span>
            </div>
          ) : null}

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div
              role="group"
              aria-label="Prediction mode"
              className="inline-flex rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-1 dark:border-[#2A2A2A] dark:bg-[#222222]"
            >
              <button
                type="button"
                aria-pressed={mode === "single"}
                onClick={() => {
                  setMode("single");
                  setBatchResult(null);
                  resetDriftState();
                }}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  mode === "single"
                    ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                    : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Single Row
              </button>
              <button
                type="button"
                aria-pressed={mode === "batch"}
                onClick={() => {
                  setMode("batch");
                  setBatchResult(null);
                  resetDriftState();
                }}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  mode === "batch"
                    ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                    : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Batch CSV
              </button>
            </div>
          </div>

          {mode === "batch" ? (
            <>
            <section
              aria-label="Batch CSV predictions"
              className="space-y-5 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
            >
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E4DFD3] pb-4 dark:border-[#2A2A2A]">
                <div>
                  <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                    Batch CSV Predictions
                  </h2>
                  <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
                    Upload up to 5,000 rows (.csv, max 5 MB). Original columns are preserved with
                    predicted_{schema?.target_column ?? selectedExperiment?.target_column ?? "target"}{" "}
                    appended.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={!schema || schema.features.length === 0}
                  onClick={handleDownloadSampleInputCsv}
                  className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                >
                  Download Sample Input CSV
                </button>
              </div>

              {schema ? (
                <div className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-4 py-3 text-xs text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                  <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                    Expected features ({schema.features.length}):
                  </span>{" "}
                  <span className="font-mono">
                    {schema.features.map((f) => f.name).join(", ")}
                  </span>
                </div>
              ) : null}

              {batchError ? (
                <p
                  role="alert"
                  className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
                >
                  {batchError}
                </p>
              ) : null}

              {batchStatus ? (
                <p
                  role="status"
                  className="rounded-lg border border-emerald-200 bg-[#E6F4EC] px-3 py-2 text-sm text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
                >
                  {batchStatus}
                </p>
              ) : null}

              <div className="rounded-xl border border-dashed border-[#D6D0C2] bg-[#F0ECE3]/50 p-5 dark:border-[#333333] dark:bg-[#1F1F1F]/60">
                <div className="flex flex-wrap items-center gap-3">
                  <label
                    htmlFor="batch-csv-input"
                    className="inline-flex cursor-pointer items-center rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                  >
                    {batchFile ? "Change CSV File" : "Choose CSV File"}
                    <input
                      id="batch-csv-input"
                      type="file"
                      accept=".csv,text/csv"
                      aria-label="Upload CSV file for batch predictions"
                      onChange={handleBatchFileChange}
                      className="sr-only"
                    />
                  </label>

                  {batchFile ? (
                    <div className="flex flex-wrap items-center gap-2 text-xs text-[#5E5A50] dark:text-[#A1A1A1]">
                      <span>
                        Selected:{" "}
                        <span className="font-mono font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                          {batchFile.name}
                        </span>{" "}
                        ({formatBytes(batchFile.size)})
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          setBatchFile(null);
                          setBatchError(null);
                          setBatchStatus(null);
                          setBatchResult(null);
                          resetDriftState();
                        }}
                        className="rounded px-1.5 py-0.5 text-[11px] font-medium text-[#5E5A50] hover:bg-[#E4DFD3] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:bg-[#2C2C2C] dark:hover:text-white"
                      >
                        Clear
                      </button>
                    </div>
                  ) : (
                    <span className="text-xs text-[#5E5A50] dark:text-[#898989]">
                      No CSV file selected.
                    </span>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]">
                {schema?.conformal?.available ? (
                  <div className="flex flex-wrap items-center gap-3 text-xs">
                    <label className="inline-flex cursor-pointer items-center gap-2 text-[#1F1E1B] dark:text-[#EDEDED]">
                      <input
                        type="checkbox"
                        checked={includeBatchConformal}
                        onChange={(e) => setIncludeBatchConformal(e.target.checked)}
                        className="accent-[#006239] dark:accent-[#3ECF8E]"
                      />
                      <span>Include Conformal Uncertainty Columns</span>
                    </label>
                    <select
                      aria-label="Batch conformal confidence"
                      disabled={!includeBatchConformal}
                      value={batchConformalLevel}
                      onChange={(e) =>
                        setBatchConformalLevel(Number(e.target.value) as ConformalConfidenceLevel)
                      }
                      className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1 text-xs text-[#1F1E1B] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                    >
                      {(
                        [
                          { val: 0.8, key: "0.80", label: "80% confidence" },
                          { val: 0.9, key: "0.90", label: "90% confidence" },
                          { val: 0.95, key: "0.95", label: "95% confidence" },
                        ] as Array<{
                          val: ConformalConfidenceLevel;
                          key: ConformalLevelKey;
                          label: string;
                        }>
                      ).map((opt) => {
                        const lvl = schema.conformal?.levels?.[opt.key];
                        const avail = Boolean(lvl?.available);
                        return (
                          <option key={opt.key} value={opt.val} disabled={!avail}>
                            {opt.label}
                            {!avail ? ` (req n≥${lvl?.min_samples_required ?? 19})` : ""}
                          </option>
                        );
                      })}
                    </select>
                  </div>
                ) : (
                  <span />
                )}
                <button
                  type="button"
                  disabled={!batchFile || batchRunning || loadingSchema}
                  onClick={() => void handleRunBatchPredictions()}
                  className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-5 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                >
                  {batchRunning ? "Scoring CSV…" : "Run Batch Predictions"}
                </button>
              </div>
            </section>

            {batchResult ? (
              <>
              <section
                aria-label="Batch prediction results"
                className="space-y-4 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
              >
                <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E4DFD3] pb-4 dark:border-[#2A2A2A]">
                  <div>
                    <h3 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      Batch Prediction Results
                    </h3>
                    <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
                      <span className="font-mono">{batchResult.filename}</span> ·{" "}
                      {batchResult.totalRows.toLocaleString()} row
                      {batchResult.totalRows === 1 ? "" : "s"} scored
                      {batchResult.totalRows > batchResult.previewRows.length
                        ? ` · Showing first ${batchResult.previewRows.length} rows`
                        : ""}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {(() => {
                      const reviewColIdx = batchResult.headers.indexOf("needs_review");
                      if (reviewColIdx >= 0 && batchResult.previewRows.length > 0) {
                        const reviewCount = batchResult.previewRows.filter(
                          (row) => (row[reviewColIdx] ?? "").trim().toLowerCase() === "true",
                        ).length;
                        return (
                          <span className="rounded-full border border-amber-300 bg-amber-50 px-2.5 py-1 text-[11px] font-medium text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
                            Flagged for Review: {reviewCount} / {batchResult.previewRows.length}{" "}
                            previewed
                          </span>
                        );
                      }
                      const lowerIdx = batchResult.headers.indexOf("conformal_lower");
                      const upperIdx = batchResult.headers.indexOf("conformal_upper");
                      if (lowerIdx >= 0 && upperIdx >= 0 && batchResult.previewRows.length > 0) {
                        const firstRow = batchResult.previewRows[0]!;
                        const lo = Number(firstRow[lowerIdx]);
                        const hi = Number(firstRow[upperIdx]);
                        if (Number.isFinite(lo) && Number.isFinite(hi)) {
                          const halfW = Math.abs(hi - lo) / 2;
                          return (
                            <span className="rounded-full border border-[#3ECF8E]/35 bg-[#E6F4EC] px-2.5 py-1 font-mono text-[11px] font-medium text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]">
                              Conformal Half-Width: ±{halfW.toFixed(2)}
                            </span>
                          );
                        }
                      }
                      return null;
                    })()}
                    <button
                      type="button"
                      onClick={handleDownloadBatchResult}
                      className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                    >
                      Download Predictions CSV
                    </button>
                  </div>
                </div>

                <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                  <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                    <thead className="sticky top-0 bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                      <tr>
                        {batchResult.headers.map((header) => {
                          const isPredictionCol =
                            header.startsWith("predicted_") ||
                            header === "prediction_confidence" ||
                            header.startsWith("conformal_") ||
                            header === "needs_review";
                          return (
                            <th
                              key={header}
                              className={`whitespace-nowrap px-3 py-2 font-mono text-[11px] font-semibold ${
                                isPredictionCol
                                  ? "bg-[#E6F4EC] text-[#006239] dark:bg-[#006239]/25 dark:text-[#3ECF8E]"
                                  : ""
                              }`}
                            >
                              {header}
                            </th>
                          );
                        })}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E4DFD3] text-[#1F1E1B] dark:divide-[#2A2A2A] dark:text-[#EDEDED]">
                      {batchResult.previewRows.map((row, rowIdx) => (
                        <tr
                          key={rowIdx}
                          className="hover:bg-[#F0ECE3]/60 dark:hover:bg-[#1F1F1F]"
                        >
                          {batchResult.headers.map((header, colIdx) => {
                            const isPredictionCol =
                              header.startsWith("predicted_") ||
                              header === "prediction_confidence" ||
                              header.startsWith("conformal_") ||
                              header === "needs_review";
                            return (
                              <td
                                key={`${rowIdx}-${header}`}
                                className={`whitespace-nowrap px-3 py-2 ${
                                  isPredictionCol
                                    ? "bg-[#E6F4EC]/50 font-mono font-medium text-[#006239] dark:bg-[#006239]/10 dark:text-[#3ECF8E]"
                                    : ""
                                }`}
                              >
                                {row[colIdx] ?? ""}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section
                aria-label="Batch drift analysis"
                className="space-y-5 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
              >
                <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#E4DFD3] pb-4 dark:border-[#2A2A2A]">
                  <div>
                    <h3 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      Data Drift &amp; Batch Observability
                    </h3>
                    <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
                      Compares incoming batch feature and prediction distributions against the
                      source training baseline.
                    </p>
                  </div>
                  {driftReport ? (
                    <span
                      className={`inline-flex items-center rounded-full border px-3 py-1 text-xs font-semibold ${driftStatusBadgeClass(
                        driftReport.overall_status,
                      )}`}
                    >
                      {formatDriftStatusLabel(driftReport.overall_status)}
                    </span>
                  ) : null}
                </div>

                {driftLoading ? (
                  <p
                    role="status"
                    className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-4 py-3 text-xs font-medium text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#222222] dark:text-[#A1A1A1]"
                  >
                    Analyzing feature &amp; prediction drift...
                  </p>
                ) : driftError ? (
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-950 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
                    <div>
                      <p className="font-semibold">Drift check unavailable (scoring succeeded)</p>
                      <p className="mt-0.5">{driftError}</p>
                    </div>
                    {batchFile ? (
                      <button
                        type="button"
                        onClick={() => {
                          batchRunSeqRef.current += 1;
                          void runSequentialDriftCheck(
                            selectedExperimentId,
                            batchFile,
                            batchRunSeqRef.current,
                          );
                        }}
                        className="rounded-lg border border-amber-300 bg-[#FCFBF8] px-3 py-1.5 font-medium text-amber-900 hover:bg-amber-100/70 dark:border-amber-700 dark:bg-[#171717] dark:text-amber-200 dark:hover:bg-amber-950"
                      >
                        Retry Drift Check
                      </button>
                    ) : null}
                  </div>
                ) : driftReport ? (
                  <div className="space-y-5">
                    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                      <div className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-3.5 py-2.5 dark:border-[#262626] dark:bg-[#222222]">
                        <p className="text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                          Drifted Features
                        </p>
                        <p className="mt-1 font-mono text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          {driftReport.drifted_features_count}{" "}
                          <span className="text-xs font-normal text-[#5E5A50] dark:text-[#898989]">
                            / {driftReport.features_evaluated} drifted features
                          </span>
                        </p>
                      </div>

                      <div className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-3.5 py-2.5 dark:border-[#262626] dark:bg-[#222222]">
                        <p className="text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                          Unseen Categories
                        </p>
                        <p className="mt-1 font-mono text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          {driftReport.unseen_category_features_count}{" "}
                          <span className="text-xs font-normal text-[#5E5A50] dark:text-[#898989]">
                            features
                          </span>
                        </p>
                      </div>

                      <div className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-3.5 py-2.5 dark:border-[#262626] dark:bg-[#222222]">
                        <p className="text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                          Missing Spikes
                        </p>
                        <p className="mt-1 font-mono text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          {driftReport.missing_spike_features_count}{" "}
                          <span className="text-xs font-normal text-[#5E5A50] dark:text-[#898989]">
                            features
                          </span>
                        </p>
                      </div>

                      <div className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] px-3.5 py-2.5 dark:border-[#262626] dark:bg-[#222222]">
                        <p className="text-[11px] font-medium uppercase tracking-wide text-[#5E5A50] dark:text-[#898989]">
                          Prediction Drift
                        </p>
                        <p className="mt-1 text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                          {driftReport.prediction_drift
                            ? `${formatDriftStatusLabel(driftReport.prediction_drift.status)} (PSI ${formatDriftMetric(
                                driftReport.prediction_drift.psi,
                              )})`
                            : "Unavailable"}
                        </p>
                      </div>
                    </div>

                    {driftReport.warnings.length > 0 ? (
                      <div className="space-y-1 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-950 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
                        {driftReport.warnings.map((warning) => (
                          <p key={warning}>{warning}</p>
                        ))}
                      </div>
                    ) : null}

                    {driftReport.prediction_drift ? (
                      <article className="space-y-3 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <h4 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                              Prediction Drift: Baseline Target vs. Batch Predictions
                            </h4>
                            <p className="mt-0.5 text-xs text-[#5E5A50] dark:text-[#898989]">
                              Target{" "}
                              <span className="font-mono">
                                {driftReport.prediction_drift.target_column}
                              </span>{" "}
                              · Baseline {driftReport.baseline_row_count.toLocaleString()} rows vs.
                              Batch {driftReport.batch_row_count.toLocaleString()} rows
                              {driftReport.prediction_drift.baseline_mean !== null &&
                              driftReport.prediction_drift.batch_mean !== null
                                ? ` · Mean ${formatDriftMetric(
                                    driftReport.prediction_drift.baseline_mean,
                                    2,
                                  )} → ${formatDriftMetric(
                                    driftReport.prediction_drift.batch_mean,
                                    2,
                                  )}`
                                : ""}
                            </p>
                          </div>
                          <span
                            className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${driftStatusBadgeClass(
                              driftReport.prediction_drift.status,
                            )}`}
                          >
                            {formatDriftStatusLabel(driftReport.prediction_drift.status)}
                          </span>
                        </div>
                        <DriftComparisonChart
                          bins={driftReport.prediction_drift.bins}
                          isDark={isDark}
                        />
                      </article>
                    ) : null}

                    <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
                      <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                        <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                          <tr>
                            <th className="px-3 py-2 font-semibold">Feature</th>
                            <th className="px-3 py-2 font-semibold">Type</th>
                            <th className="px-3 py-2 font-semibold">PSI</th>
                            <th className="px-3 py-2 font-semibold">KS / Unseen</th>
                            <th className="px-3 py-2 font-semibold">Missing Δ</th>
                            <th className="px-3 py-2 font-semibold">Status</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#E4DFD3] text-[#1F1E1B] dark:divide-[#2A2A2A] dark:text-[#EDEDED]">
                          {driftReport.features.map((feat: FeatureDriftItem) => {
                            const isExpanded = expandedDriftFeature === feat.feature;
                            return (
                              <Fragment key={feat.feature}>
                                <tr className="hover:bg-[#F0ECE3]/60 dark:hover:bg-[#1F1F1F]">
                                  <td className="px-3 py-2 font-mono font-medium">
                                    <button
                                      type="button"
                                      aria-expanded={isExpanded}
                                      onClick={() =>
                                        setExpandedDriftFeature((prev) =>
                                          prev === feat.feature ? null : feat.feature,
                                        )
                                      }
                                      className="inline-flex items-center gap-1.5 text-left hover:text-[#006239] dark:hover:text-[#3ECF8E]"
                                    >
                                      <span>{isExpanded ? "▾" : "▸"}</span>
                                      <span>{feat.feature}</span>
                                    </button>
                                  </td>
                                  <td className="px-3 py-2 capitalize text-[#5E5A50] dark:text-[#A1A1A1]">
                                    {feat.kind}
                                  </td>
                                  <td className="px-3 py-2 font-mono">
                                    {formatDriftMetric(feat.psi)}
                                  </td>
                                  <td className="px-3 py-2 font-mono text-[#5E5A50] dark:text-[#A1A1A1]">
                                    {feat.kind === "numeric"
                                      ? feat.ks_stat !== null
                                        ? `KS ${formatDriftMetric(feat.ks_stat, 2)} (p=${formatDriftMetric(
                                            feat.ks_pvalue,
                                            3,
                                          )})`
                                        : "—"
                                      : feat.unseen_count > 0
                                        ? `${feat.unseen_count} unseen (${feat.unseen_row_pct.toFixed(1)}%)`
                                        : "0 unseen"}
                                  </td>
                                  <td className="px-3 py-2 font-mono">
                                    {formatSignedDeltaPct(feat.missing_rate_delta)}
                                  </td>
                                  <td className="px-3 py-2">
                                    <span
                                      className={`inline-block rounded-full border px-2 py-0.5 text-[11px] font-semibold ${driftStatusBadgeClass(
                                        feat.status,
                                      )}`}
                                    >
                                      {formatDriftStatusLabel(feat.status)}
                                    </span>
                                  </td>
                                </tr>
                                {isExpanded ? (
                                  <tr className="bg-[#F5F2EB]/60 dark:bg-[#121212]/60">
                                    <td colSpan={6} className="p-4">
                                      <div className="space-y-3">
                                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#5E5A50] dark:text-[#A1A1A1]">
                                          <span>
                                            Baseline vs. Batch distribution for{" "}
                                            <span className="font-mono font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                                              {feat.feature}
                                            </span>
                                          </span>
                                          {feat.kind === "numeric" &&
                                          feat.baseline_mean !== null &&
                                          feat.batch_mean !== null ? (
                                            <span className="font-mono">
                                              Mean: {formatDriftMetric(feat.baseline_mean, 2)} →{" "}
                                              {formatDriftMetric(feat.batch_mean, 2)} | Std:{" "}
                                              {formatDriftMetric(feat.baseline_std, 2)} →{" "}
                                              {formatDriftMetric(feat.batch_std, 2)}
                                            </span>
                                          ) : null}
                                        </div>

                                        {feat.unseen_values.length > 0 ? (
                                          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                                            <span className="font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                                              Unseen batch categories:
                                            </span>
                                            {feat.unseen_values.map((val) => (
                                              <span
                                                key={val}
                                                className="rounded border border-amber-300 bg-amber-50 px-2 py-0.5 font-mono text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200"
                                              >
                                                {val}
                                              </span>
                                            ))}
                                          </div>
                                        ) : null}

                                        <DriftComparisonChart bins={feat.bins} isDark={isDark} />
                                      </div>
                                    </td>
                                  </tr>
                                ) : null}
                              </Fragment>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : null}
              </section>
              </>
            ) : null}
            </>
          ) : (
          <div className="grid gap-6 lg:grid-cols-12">
            <section
              aria-label="Feature inputs"
              className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#262626] dark:bg-[#171717] lg:col-span-7"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E4DFD3] pb-4 dark:border-[#262626]">
                <div>
                  <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                    Feature Inputs
                  </h2>
                  <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                    Pre-filled with training imputer defaults. Leave blank to test missing-value
                    imputation.
                  </p>
                </div>
                {schema ? (
                  <button
                    type="button"
                    onClick={handleResetDefaults}
                    className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                  >
                    Reset to Defaults
                  </button>
                ) : null}
              </div>

              {loadingSchema ? (
                <p className="mt-4 text-sm text-[#5E5A50] dark:text-[#898989]">
                  Loading feature schema…
                </p>
              ) : schema ? (
                <form onSubmit={(e) => void handleRunPrediction(e)} className="mt-5 space-y-5">
                  <div className="grid gap-4 sm:grid-cols-2">
                    {schema.features.map((feat) => {
                      const inputId = `feat-${feat.name}`;
                      const value = formValues[feat.name] ?? "";
                      return (
                        <div key={feat.name}>
                          <label
                            htmlFor={inputId}
                            className="flex items-center justify-between gap-2 text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
                          >
                            <span className="truncate font-mono">{feat.name}</span>
                            <span className="rounded bg-[#F0ECE3] px-1.5 py-0.5 text-[10px] uppercase text-[#5E5A50] dark:bg-[#232323] dark:text-[#898989]">
                              {feat.kind}
                            </span>
                          </label>

                          {feat.kind === "categorical" && feat.options && feat.options.length > 0 ? (
                            <select
                              id={inputId}
                              value={value}
                              onChange={(e) =>
                                setFormValues((prev) => ({
                                  ...prev,
                                  [feat.name]: e.target.value,
                                }))
                              }
                              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] focus:border-[#006239] focus:outline-none dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:focus:border-[#3ECF8E]"
                            >
                              <option value="">— Missing / Impute —</option>
                              {feat.options.map((opt) => (
                                <option key={opt} value={opt}>
                                  {opt}
                                </option>
                              ))}
                            </select>
                          ) : (
                            <input
                              id={inputId}
                              type={feat.kind === "numeric" ? "number" : "text"}
                              step={feat.kind === "numeric" ? "any" : undefined}
                              value={value}
                              placeholder={feat.kind === "numeric" ? "Enter number…" : "Enter value…"}
                              onChange={(e) =>
                                setFormValues((prev) => ({
                                  ...prev,
                                  [feat.name]: e.target.value,
                                }))
                              }
                              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989] dark:focus:border-[#3ECF8E]"
                            />
                          )}
                        </div>
                      );
                    })}
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]">
                    {schema.conformal?.available ? (
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
                          Confidence:
                        </span>
                        <div
                          role="group"
                          aria-label="Single-row conformal confidence"
                          className="inline-flex rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-0.5 dark:border-[#2E2E2E] dark:bg-[#141414]"
                        >
                          {(
                            [
                              { val: 0.8, key: "0.80", label: "80%" },
                              { val: 0.9, key: "0.90", label: "90%" },
                              { val: 0.95, key: "0.95", label: "95%" },
                            ] as Array<{
                              val: ConformalConfidenceLevel;
                              key: ConformalLevelKey;
                              label: string;
                            }>
                          ).map((opt) => {
                            const lvl = schema.conformal?.levels?.[opt.key];
                            const isAvail = Boolean(lvl?.available);
                            const isSelected = singleConformalLevel === opt.val;
                            return (
                              <button
                                key={opt.key}
                                type="button"
                                disabled={!isAvail}
                                aria-pressed={isSelected}
                                title={
                                  isAvail
                                    ? `${opt.label} conformal confidence`
                                    : `Requires >= ${lvl?.min_samples_required ?? 19} held-out rows`
                                }
                                onClick={() => setSingleConformalLevel(opt.val)}
                                className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                                  isSelected
                                    ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                                    : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                                }`}
                              >
                                {opt.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    ) : (
                      <span />
                    )}
                    <button
                      type="submit"
                      disabled={predicting || loadingSchema}
                      className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-5 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                    >
                      {predicting ? "Running Prediction…" : "Run Prediction"}
                    </button>
                  </div>
                </form>
              ) : (
                <p className="mt-4 text-sm text-[#5E5A50] dark:text-[#898989]">
                  Select a trained model to inspect its input schema.
                </p>
              )}
            </section>

            <section
              aria-label="Prediction result"
              className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#262626] dark:bg-[#171717] lg:col-span-5"
            >
              <h2 className="border-b border-[#E4DFD3] pb-4 text-base font-semibold text-[#1F1E1B] dark:border-[#262626] dark:text-[#EDEDED]">
                Prediction Result
              </h2>

              {!prediction ? (
                <div className="mt-6 rounded-lg border border-dashed border-[#E4DFD3] bg-[#F0ECE3] p-6 text-center text-sm text-[#5E5A50] dark:border-[#333333] dark:bg-[#232323]/60 dark:text-[#898989]">
                  Adjust feature values on the left and click{" "}
                  <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                    Run Prediction
                  </span>{" "}
                  to inspect the model output.
                </div>
              ) : (
                <div className="mt-5 space-y-5">
                  <div className="rounded-xl border border-emerald-200 bg-[#E6F4EC] p-4 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15">
                    <p className="text-xs font-medium uppercase tracking-wide text-[#006239] dark:text-[#3ECF8E]">
                      Predicted {prediction.target_column}
                    </p>
                    <p className="mt-2 text-2xl font-bold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
                      {typeof prediction.predicted_value === "number"
                        ? prediction.predicted_value.toLocaleString(undefined, {
                            maximumFractionDigits: 4,
                          })
                        : String(prediction.predicted_value)}
                    </p>
                  </div>

                  {prediction.conformal ? (
                    <div
                      aria-label="Conformal prediction uncertainty"
                      className="space-y-2.5 rounded-xl border border-[#E4DFD3] bg-[#F5F2EB]/60 p-3.5 text-xs dark:border-[#262626] dark:bg-[#121212]/60"
                    >
                      {prediction.conformal.available ? (
                        prediction.task_type === "regression" ? (
                          <>
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                                Calibrated Prediction Interval (
                                {Math.round(prediction.conformal.confidence_level * 100)}%)
                              </span>
                              <span className="font-mono text-[11px] text-[#5E5A50] dark:text-[#898989]">
                                n={prediction.conformal.calibration_n}
                              </span>
                            </div>
                            <div className="flex flex-wrap items-baseline justify-between gap-2">
                              <span className="font-mono text-sm font-semibold text-[#006239] dark:text-[#3ECF8E]">
                                [
                                {typeof prediction.conformal.lower === "number"
                                  ? prediction.conformal.lower.toLocaleString(undefined, {
                                      maximumFractionDigits: 4,
                                    })
                                  : "—"}
                                ,{" "}
                                {typeof prediction.conformal.upper === "number"
                                  ? prediction.conformal.upper.toLocaleString(undefined, {
                                      maximumFractionDigits: 4,
                                    })
                                  : "—"}
                                ]
                              </span>
                              <span className="font-mono text-[11px] text-[#5E5A50] dark:text-[#A1A1A1]">
                                ±{" "}
                                {typeof prediction.conformal.half_width === "number"
                                  ? prediction.conformal.half_width.toLocaleString(undefined, {
                                      maximumFractionDigits: 4,
                                    })
                                  : "—"}
                              </span>
                            </div>
                          </>
                        ) : (
                          <>
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                                Conformal Prediction Set (
                                {Math.round(prediction.conformal.confidence_level * 100)}%)
                              </span>
                              {prediction.conformal.is_singleton ? (
                                <span className="rounded-full border border-[#3ECF8E]/35 bg-[#E6F4EC] px-2 py-0.5 text-[10px] font-semibold text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]">
                                  High Certainty (Singleton)
                                </span>
                              ) : prediction.conformal.set_size === 0 ? (
                                <span className="rounded-full border border-rose-300 bg-rose-50 px-2 py-0.5 text-[10px] font-semibold text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200">
                                  Review Recommended (Empty Set)
                                </span>
                              ) : (
                                <span className="rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
                                  Review Recommended (Ambiguous Set)
                                </span>
                              )}
                            </div>
                            <div className="flex flex-wrap gap-1.5">
                              {(prediction.conformal.prediction_set ?? []).length > 0 ? (
                                (prediction.conformal.prediction_set ?? []).map((lbl) => (
                                  <span
                                    key={lbl}
                                    className="rounded-md border border-[#E4DFD3] bg-[#FCFBF8] px-2 py-0.5 font-mono text-[11px] font-medium text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#171717] dark:text-[#EDEDED]"
                                  >
                                    {lbl}
                                  </span>
                                ))
                              ) : (
                                <span className="rounded-md border border-rose-200 bg-rose-50 px-2 py-0.5 font-mono text-[11px] text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200">
                                  ∅ Empty Set
                                </span>
                              )}
                            </div>
                          </>
                        )
                      ) : null}
                      {prediction.conformal.warning ? (
                        <p className="text-[11px] text-amber-800 dark:text-amber-300">
                          {prediction.conformal.warning}
                        </p>
                      ) : null}
                    </div>
                  ) : null}

                  {prediction.probabilities && prediction.probabilities.length > 0 ? (
                    <div className="space-y-3">
                      <p className="text-xs font-semibold uppercase tracking-wide text-[#5E5A50] dark:text-[#A1A1A1]">
                        Class Probabilities
                      </p>
                      <ul className="space-y-2.5">
                        {prediction.probabilities.map((entry) => {
                          const pct = Math.max(0, Math.min(100, entry.probability * 100));
                          return (
                            <li key={entry.label} className="space-y-1">
                              <div className="flex items-center justify-between text-xs">
                                <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                                  {entry.label}
                                </span>
                                <span className="font-mono text-[#5E5A50] dark:text-[#A1A1A1]">
                                  {pct.toFixed(1)}%
                                </span>
                              </div>
                              <div className="h-2 w-full overflow-hidden rounded-full bg-[#E4DFD3] dark:bg-[#232323]">
                                <div
                                  className="h-full rounded-full bg-[#006239] transition-all dark:bg-[#3ECF8E]"
                                  style={{ width: `${pct.toFixed(1)}%` }}
                                />
                              </div>
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  ) : null}

                  {prediction.contributions && prediction.contributions.length > 0 ? (
                    <div className="space-y-3 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]">
                      <div>
                        <p className="text-xs font-semibold uppercase tracking-wide text-[#5E5A50] dark:text-[#A1A1A1]">
                          Top Prediction Drivers
                        </p>
                        <p className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                          Why this prediction? Impact vs. training baseline default.
                        </p>
                      </div>
                      {(() => {
                        const maxAbs = Math.max(
                          ...prediction.contributions.map((c) => Math.abs(c.impact)),
                          1e-6,
                        );
                        return (
                          <ul className="space-y-2.5">
                            {prediction.contributions.map((driver) => {
                              const isPositive = driver.impact >= 0;
                              const pctWidth = Math.max(
                                4,
                                Math.min(100, (Math.abs(driver.impact) / maxAbs) * 100),
                              );
                              const formattedImpact =
                                prediction.task_type === "classification"
                                  ? `${isPositive ? "+" : ""}${(driver.impact * 100).toFixed(1)}%`
                                  : `${isPositive ? "+" : ""}${driver.impact.toFixed(2)}`;
                              const inputVal =
                                driver.value === null ? "Missing" : String(driver.value);
                              const baselineVal =
                                driver.baseline_value === null
                                  ? "Missing"
                                  : String(driver.baseline_value);

                              return (
                                <li key={driver.feature} className="space-y-1">
                                  <div className="flex items-center justify-between gap-2 text-xs">
                                    <div className="min-w-0 truncate">
                                      <span className="font-mono font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                                        {driver.feature}
                                      </span>
                                      <span className="ml-1.5 text-[11px] text-[#5E5A50] dark:text-[#898989]">
                                        {inputVal} vs. {baselineVal}
                                      </span>
                                    </div>
                                    <span
                                      className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                                        isPositive
                                          ? "bg-[#E6F4EC] text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
                                          : "bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-400"
                                      }`}
                                    >
                                      {formattedImpact}
                                    </span>
                                  </div>
                                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#E4DFD3] dark:bg-[#232323]">
                                    <div
                                      className={`h-full rounded-full transition-all ${
                                        isPositive
                                          ? "bg-[#006239] dark:bg-[#3ECF8E]"
                                          : "bg-rose-600 dark:bg-rose-400"
                                      }`}
                                      style={{ width: `${pctWidth.toFixed(1)}%` }}
                                    />
                                  </div>
                                </li>
                              );
                            })}
                          </ul>
                        );
                      })()}
                    </div>
                  ) : null}

                  {prediction.warnings.length > 0 ? (
                    <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-950 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
                      {prediction.warnings.map((w) => (
                        <p key={w}>{w}</p>
                      ))}
                    </div>
                  ) : null}
                </div>
              )}
            </section>
          </div>
          )}
        </>
      )}
    </div>
  );
}
