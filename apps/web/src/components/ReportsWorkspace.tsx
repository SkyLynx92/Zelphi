"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";

import { useAuth } from "@/components/AuthProvider";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import {
  createProjectReport,
  deleteReport,
  downloadReportPdf,
  listDatasetExperiments,
  listProjectDatasets,
  listProjectReports,
  listProjects,
  listReports,
  previewReportPdf,
  type Dataset,
  type ExperimentRecord,
  type Project,
  type ReportRecord,
  type ReportStyle,
  type ReportType,
} from "@/lib/api";

const MAX_CUSTOM_PROMPT_LENGTH = 500;

const REPORT_STYLE_OPTIONS: Array<{ value: ReportStyle; label: string }> = [
  { value: "executive", label: "Executive" },
  { value: "technical", label: "Technical" },
  { value: "concise", label: "Concise" },
  { value: "stakeholder", label: "Stakeholder" },
];

const REPORT_STYLE_LABELS: Record<ReportStyle, string> = {
  executive: "Executive",
  technical: "Technical",
  concise: "Concise",
  stakeholder: "Stakeholder",
};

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

export function ReportsWorkspace({
  initialProjectId,
  initialDatasetId,
}: {
  initialProjectId?: string;
  initialDatasetId?: string;
}) {
  const { user, accessToken, loading: authLoading } = useAuth();

  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState(initialProjectId ?? "");
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState(initialDatasetId ?? "");
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [selectedExperimentId, setSelectedExperimentId] = useState("");

  const [title, setTitle] = useState("");
  const [reportType, setReportType] = useState<ReportType>("full");
  const [includeProfile, setIncludeProfile] = useState(true);
  const [includeEda, setIncludeEda] = useState(true);
  const [includeExperiment, setIncludeExperiment] = useState(true);
  const [includeAiSummary, setIncludeAiSummary] = useState(true);
  const [reportStyle, setReportStyle] = useState<ReportStyle>("executive");
  const [customPrompt, setCustomPrompt] = useState("");

  const [reports, setReports] = useState<ReportRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [previewReport, setPreviewReport] = useState<ReportRecord | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const previewAbortRef = useRef<AbortController | null>(null);
  const previewUrlRef = useRef<string | null>(null);

  const [reportToDelete, setReportToDelete] = useState<ReportRecord | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const deletingRef = useRef(false);

  const revokePreviewUrl = useCallback(() => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
  }, []);

  const closePreview = useCallback(() => {
    previewAbortRef.current?.abort();
    previewAbortRef.current = null;
    revokePreviewUrl();
    setPreviewReport(null);
    setPreviewUrl(null);
    setPreviewLoading(false);
    setPreviewError(null);
  }, [revokePreviewUrl]);

  useEffect(() => {
    return () => {
      previewAbortRef.current?.abort();
      revokePreviewUrl();
    };
  }, [revokePreviewUrl]);

  useEffect(() => {
    if (!previewReport) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        closePreview();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [previewReport, closePreview]);

  const loadInitialData = useCallback(
    async (signal?: AbortSignal) => {
      if (!accessToken) return;
      setLoading(true);
      setErrorMessage(null);
      try {
        const [projRes, reportsRes] = await Promise.all([
          listProjects(accessToken, { signal }),
          initialProjectId
            ? listProjectReports(accessToken, initialProjectId, signal)
            : listReports(accessToken, signal),
        ]);
        setProjects(projRes.items);
        setReports(reportsRes.items);
        if (projRes.items.length > 0) {
          setSelectedProjectId((prev) => prev || projRes.items[0].id);
        }
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setErrorMessage(error instanceof Error ? error.message : "Failed to load reports.");
      } finally {
        setLoading(false);
      }
    },
    [accessToken, initialProjectId],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadInitialData(controller.signal);
    return () => controller.abort();
  }, [loadInitialData]);

  useEffect(() => {
    if (!accessToken || !selectedProjectId) {
      setDatasets([]);
      return;
    }
    const controller = new AbortController();
    void listProjectDatasets(accessToken, selectedProjectId, { signal: controller.signal })
      .then((res) => {
        setDatasets(res.items);
        if (initialDatasetId && res.items.some((ds) => ds.id === initialDatasetId)) {
          setSelectedDatasetId(initialDatasetId);
        } else if (res.items.length > 0) {
          setSelectedDatasetId((prev) =>
            res.items.some((ds) => ds.id === prev) ? prev : res.items[0].id,
          );
        } else {
          setSelectedDatasetId("");
        }
      })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setErrorMessage(error instanceof Error ? error.message : "Failed to load datasets.");
      });
    return () => controller.abort();
  }, [accessToken, selectedProjectId, initialDatasetId]);

  useEffect(() => {
    if (!accessToken || !selectedDatasetId) {
      setExperiments([]);
      setSelectedExperimentId("");
      return;
    }
    const controller = new AbortController();
    void listDatasetExperiments(accessToken, selectedDatasetId, controller.signal)
      .then((res) => {
        const succeeded = res.items.filter((exp) => exp.status === "succeeded");
        setExperiments(succeeded);
        setSelectedExperimentId(succeeded[0]?.id ?? "");
      })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setErrorMessage(error instanceof Error ? error.message : "Failed to load experiments.");
      });
    return () => controller.abort();
  }, [accessToken, selectedDatasetId]);

  async function handleGenerateReport(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!accessToken || !selectedProjectId || !selectedDatasetId) {
      setErrorMessage("Select a project and dataset before generating a report.");
      return;
    }
    setGenerating(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const created = await createProjectReport(accessToken, selectedProjectId, {
        dataset_id: selectedDatasetId,
        experiment_id: selectedExperimentId || null,
        title: title.trim() || null,
        report_type: reportType,
        include_profile: includeProfile,
        include_eda: includeEda,
        include_experiment: includeExperiment && Boolean(selectedExperimentId),
        include_ai_summary: includeAiSummary,
        report_style: reportStyle,
        custom_prompt: includeAiSummary ? customPrompt.trim() || null : null,
      });
      setReports((prev) => [created, ...prev]);
      setTitle("");
      setCustomPrompt("");
      setStatusMessage(`Generated PDF report "${created.title}".`);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to generate report.");
    } finally {
      setGenerating(false);
    }
  }

  async function handlePreview(report: ReportRecord) {
    if (!accessToken) return;
    previewAbortRef.current?.abort();
    revokePreviewUrl();
    setPreviewReport(report);
    setPreviewUrl(null);
    setPreviewError(null);
    setPreviewLoading(true);

    const controller = new AbortController();
    previewAbortRef.current = controller;

    try {
      const blob = await previewReportPdf(accessToken, report.id, controller.signal);
      if (controller.signal.aborted) {
        return;
      }
      const objectUrl = URL.createObjectURL(blob);
      if (controller.signal.aborted) {
        URL.revokeObjectURL(objectUrl);
        return;
      }
      previewUrlRef.current = objectUrl;
      setPreviewUrl(objectUrl);
    } catch (error) {
      if (
        controller.signal.aborted ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        return;
      }
      setPreviewError(error instanceof Error ? error.message : "Unable to display PDF preview.");
    } finally {
      if (!controller.signal.aborted) {
        setPreviewLoading(false);
      }
    }
  }

  async function handleDownload(report: ReportRecord) {
    if (!accessToken) return;
    setDownloadingId(report.id);
    setErrorMessage(null);
    try {
      const blob = await downloadReportPdf(accessToken, report.id);
      const safeName = report.title.replace(/[^A-Za-z0-9._-]+/g, "_") || "zelphi_report";
      triggerBlobDownload(blob, `${safeName}.pdf`);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to download PDF.");
    } finally {
      setDownloadingId(null);
    }
  }

  function requestDelete(report: ReportRecord) {
    setReportToDelete(report);
    setDeleteError(null);
  }

  const handleCancelDelete = useCallback(() => {
    if (deletingRef.current || deleting) return;
    setReportToDelete(null);
    setDeleteError(null);
  }, [deleting]);

  async function handleConfirmDelete() {
    if (!accessToken || !reportToDelete || deletingRef.current) return;
    const targetId = reportToDelete.id;
    deletingRef.current = true;
    setDeleting(true);
    setDeleteError(null);
    setErrorMessage(null);
    try {
      await deleteReport(accessToken, targetId);
      setReports((prev) => prev.filter((item) => item.id !== targetId));
      if (previewReport?.id === targetId) {
        closePreview();
      }
      setStatusMessage("Report deleted.");
      setReportToDelete(null);
    } catch (error) {
      setDeleteError(error instanceof Error ? error.message : "Failed to delete report.");
    } finally {
      deletingRef.current = false;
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
          Reports &amp; Exports
        </h1>
        <p className="mt-2 text-sm text-[#5E5A50] dark:text-[#898989]">
          Sign in to build deterministic PDF reports and manage exported summaries.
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
      {!initialDatasetId ? (
        <header className="border-b border-[#E4DFD3] pb-5 dark:border-[#262626]">
          <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
            Reporting
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
            Reports &amp; Exports
          </h1>
          <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
            Compile deterministic profiling, EDA, and experiment results into reproducible PDF
            reports with optional grounded AI-assisted executive summaries.
          </p>
        </header>
      ) : null}

      {errorMessage ? (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
        >
          {errorMessage}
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

      <form
        onSubmit={(e) => void handleGenerateReport(e)}
        className="space-y-4 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
      >
        <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
          Report Builder
        </h2>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {!initialProjectId ? (
            <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
              Project
              <select
                value={selectedProjectId}
                onChange={(e) => setSelectedProjectId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              >
                {projects.length === 0 ? (
                  <option value="">No projects found</option>
                ) : (
                  projects.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))
                )}
              </select>
            </label>
          ) : null}

          {!initialDatasetId ? (
            <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
              Dataset
              <select
                value={selectedDatasetId}
                onChange={(e) => setSelectedDatasetId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              >
                {datasets.length === 0 ? (
                  <option value="">No datasets in project</option>
                ) : (
                  datasets.map((ds) => (
                    <option key={ds.id} value={ds.id}>
                      {ds.name}
                    </option>
                  ))
                )}
              </select>
            </label>
          ) : null}

          <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
            Experiment (optional)
            <select
              value={selectedExperimentId}
              onChange={(e) => setSelectedExperimentId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="">None</option>
              {experiments.map((exp) => (
                <option key={exp.id} value={exp.id}>
                  {exp.name} ({exp.task_type})
                </option>
              ))}
            </select>
          </label>

          <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
            Report Type
            <select
              value={reportType}
              onChange={(e) => setReportType(e.target.value as ReportType)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="full">Full Analysis &amp; ML Report</option>
              <option value="profile_eda">Profiling &amp; EDA Only</option>
              <option value="experiment">Experiment Evaluation Only</option>
            </select>
          </label>

          <label className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1] sm:col-span-2">
            Report Title (optional)
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. Q4 Churn Baseline Evaluation Report"
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989]"
            />
          </label>
        </div>

        <div className="flex flex-wrap gap-4 text-xs text-[#5E5A50] dark:text-[#A1A1A1]">
          <label className="inline-flex items-center gap-2">
            <input
              type="checkbox"
              checked={includeProfile}
              onChange={(e) => setIncludeProfile(e.target.checked)}
              className="accent-[#006239] dark:accent-[#3ECF8E]"
            />
            Include Profiling Summary
          </label>
          <label className="inline-flex items-center gap-2">
            <input
              type="checkbox"
              checked={includeEda}
              onChange={(e) => setIncludeEda(e.target.checked)}
              className="accent-[#006239] dark:accent-[#3ECF8E]"
            />
            Include EDA Highlights
          </label>
          <label className="inline-flex items-center gap-2">
            <input
              type="checkbox"
              checked={includeExperiment}
              onChange={(e) => setIncludeExperiment(e.target.checked)}
              className="accent-[#006239] dark:accent-[#3ECF8E]"
            />
            Include Selected Experiment Metrics
          </label>
          <label className="inline-flex items-center gap-2 font-medium text-emerald-900 dark:text-[#3ECF8E]">
            <input
              type="checkbox"
              checked={includeAiSummary}
              onChange={(e) => setIncludeAiSummary(e.target.checked)}
              className="accent-[#006239] dark:accent-[#3ECF8E]"
            />
            Include Grounded AI-Assisted Executive Summary (falls back safely if unavailable)
          </label>
        </div>

        <div className="space-y-3 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-3.5 dark:border-[#262626] dark:bg-[#121212]/60">
          <div>
            <span className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
              Summary Style
            </span>
            <div
              role="group"
              aria-label="Report style preset"
              className="mt-1.5 flex flex-wrap gap-2"
            >
              {REPORT_STYLE_OPTIONS.map((option) => {
                const isActive = reportStyle === option.value;
                return (
                  <button
                    key={option.value}
                    type="button"
                    aria-pressed={isActive}
                    disabled={!includeAiSummary}
                    onClick={() => setReportStyle(option.value)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                      isActive
                        ? "border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                        : "border-[#E4DFD3] bg-[#F0ECE3] text-[#5E5A50] hover:border-[#D6D0C2] hover:text-[#1F1E1B] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#A1A1A1] dark:hover:border-[#3A3A3A] dark:hover:text-[#EDEDED]"
                    }`}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="report-custom-prompt"
                className="text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                Custom Instructions (optional)
              </label>
              <span className="font-mono text-[11px] tabular-nums text-[#5E5A50] dark:text-[#898989]">
                {customPrompt.length} / {MAX_CUSTOM_PROMPT_LENGTH}
              </span>
            </div>
            <textarea
              id="report-custom-prompt"
              rows={2}
              maxLength={MAX_CUSTOM_PROMPT_LENGTH}
              value={customPrompt}
              disabled={!includeAiSummary}
              onChange={(e) => setCustomPrompt(e.target.value)}
              placeholder="Optional: e.g. Focus on churn risk drivers for non-technical stakeholders; keep bullets brief."
              className="mt-1.5 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989]"
            />
          </div>

          {!includeAiSummary ? (
            <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
              Enable Grounded AI-Assisted Executive Summary above to apply custom style or prompt
              instructions.
            </p>
          ) : null}
        </div>

        <button
          type="submit"
          disabled={generating || !selectedProjectId || !selectedDatasetId}
          className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
        >
          {generating ? "Building PDF Report…" : "Generate PDF Report"}
        </button>
      </form>

      <section className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
        <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
          Generated Reports
        </h2>

        {loading ? (
          <p className="mt-3 text-sm text-[#5E5A50] dark:text-[#898989]">Loading reports…</p>
        ) : reports.length === 0 ? (
          <div className="mt-4 rounded-xl border border-dashed border-[#D6D0C2] bg-[#F5F2EB]/60 p-8 text-center dark:border-[#2E2E2E] dark:bg-[#121212]/60">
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
                <path d="M5.5 2.75h6.25L15.75 6.75v10a1.5 1.5 0 0 1-1.5 1.5h-8.75a1.5 1.5 0 0 1-1.5-1.5v-12.5a1.5 1.5 0 0 1 1.5-1.5Z" />
                <path d="M11.75 2.75v4h4M7.25 10.5h5.5M7.25 13.75h4" />
              </svg>
            </div>
            <p className="text-sm text-[#5E5A50] dark:text-[#898989]">
              No generated reports yet. Use the Report Builder above to compile a PDF report.
            </p>
          </div>
        ) : (
          <ul className="mt-4 divide-y divide-[#E4DFD3] dark:divide-[#262626]">
            {reports.map((report) => (
              <li
                key={report.id}
                className="-mx-2 flex flex-wrap items-center justify-between gap-3 rounded-lg px-2 py-3 transition-colors hover:bg-[#F0ECE3]/50 dark:hover:bg-[#222222]/50"
              >
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      {report.title}
                    </span>
                    <span className="rounded bg-[#F0ECE3] px-2 py-0.5 font-mono text-[11px] font-medium text-[#5E5A50] dark:bg-[#222222] dark:text-[#A1A1A1]">
                      {report.report_type}
                    </span>
                    {report.include_ai_summary ? (
                      <span
                        className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                          report.sections_json.ai_assisted_used
                            ? "bg-emerald-100 text-emerald-900 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
                            : "bg-amber-100 text-amber-900 dark:bg-amber-950/70 dark:text-amber-200"
                        }`}
                      >
                        {report.sections_json.ai_assisted_used
                          ? "AI-Assisted"
                          : "Deterministic Fallback"}
                      </span>
                    ) : null}
                    {report.sections_json.report_style &&
                    report.sections_json.report_style in REPORT_STYLE_LABELS ? (
                      <span className="rounded border border-[#E4DFD3] bg-[#F0ECE3] px-2 py-0.5 text-[11px] font-medium text-[#5E5A50] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#A1A1A1]">
                        {REPORT_STYLE_LABELS[report.sections_json.report_style]}
                      </span>
                    ) : null}
                    {report.sections_json.has_custom_prompt ? (
                      <span className="rounded border border-[#3ECF8E]/30 bg-[#E6F4EC] px-2 py-0.5 text-[11px] font-medium text-[#006239] dark:border-[#3ECF8E]/25 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                        Custom Prompt
                      </span>
                    ) : null}
                  </div>
                  <p className="mt-1 font-mono text-[11px] text-[#5E5A50] dark:text-[#898989]">
                    Size: {formatBytes(report.file_size_bytes)} · Created:{" "}
                    {new Date(report.created_at).toLocaleString()}
                  </p>
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => void handlePreview(report)}
                    className="rounded-lg border border-[#3ECF8E]/35 bg-[#E6F4EC] px-3 py-1.5 text-xs font-medium text-[#006239] transition-colors hover:bg-[#D5ECDF] dark:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#006239]/25"
                  >
                    View PDF
                  </button>
                  <button
                    type="button"
                    disabled={downloadingId === report.id}
                    onClick={() => void handleDownload(report)}
                    className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                  >
                    {downloadingId === report.id ? "Downloading…" : "Download PDF"}
                  </button>
                  <button
                    type="button"
                    onClick={() => requestDelete(report)}
                    className="rounded-lg border border-rose-200 bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50 dark:border-rose-800/80 dark:bg-[#171717] dark:text-rose-300 dark:hover:bg-rose-950/60"
                  >
                    Delete
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      {previewReport ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          onClick={closePreview}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="pdf-preview-title"
            className="flex h-[85vh] w-full max-w-5xl flex-col overflow-hidden rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-2xl dark:border-[#2A2A2A] dark:bg-[#171717]"
            onClick={(event) => event.stopPropagation()}
          >
            <header className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E4DFD3] px-5 py-3.5 dark:border-[#2A2A2A]">
              <div className="min-w-0">
                <h3
                  id="pdf-preview-title"
                  className="truncate text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
                >
                  {previewReport.title}
                </h3>
                <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                  {previewReport.report_type} · {formatBytes(previewReport.file_size_bytes)}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={downloadingId === previewReport.id}
                  onClick={() => void handleDownload(previewReport)}
                  className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                >
                  {downloadingId === previewReport.id ? "Downloading…" : "Download PDF"}
                </button>
                <button
                  type="button"
                  aria-label="Close PDF preview"
                  onClick={closePreview}
                  className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                >
                  Close
                </button>
              </div>
            </header>

            <div className="min-h-0 flex-1 overflow-auto bg-[#F0ECE3] dark:bg-[#232323]">
              {previewLoading ? (
                <div
                  role="status"
                  className="flex h-full items-center justify-center p-6 text-sm text-[#5E5A50] dark:text-[#898989]"
                >
                  Loading PDF preview…
                </div>
              ) : previewError ? (
                <div className="flex h-full items-center justify-center p-6">
                  <div
                    role="alert"
                    className="max-w-md rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
                  >
                    <p className="font-semibold">Unable to display PDF preview</p>
                    <p className="mt-1 text-xs">{previewError}</p>
                    <div className="mt-4 flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={() => void handlePreview(previewReport)}
                        className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                      >
                        Retry
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDownload(previewReport)}
                        className="rounded-lg border border-rose-300 bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100/70 dark:border-rose-700 dark:bg-[#171717] dark:text-rose-200 dark:hover:bg-rose-950"
                      >
                        Download PDF
                      </button>
                    </div>
                  </div>
                </div>
              ) : previewUrl ? (
                <iframe
                  key={previewReport.id}
                  src={previewUrl}
                  title={`PDF preview: ${previewReport.title}`}
                  className="h-full w-full border-0"
                />
              ) : null}
            </div>
          </div>
        </div>
      ) : null}

      <ConfirmDialog
        open={Boolean(reportToDelete)}
        title="Delete this report?"
        message={
          reportToDelete
            ? `Are you sure you want to permanently delete ${reportToDelete.title}?`
            : ""
        }
        supportingText="This action cannot be undone. The generated PDF report will be deleted."
        confirmLabel="Delete Report"
        loadingLabel="Deleting..."
        cancelLabel="Cancel"
        destructive
        loading={deleting}
        errorMessage={deleteError}
        onCancel={handleCancelDelete}
        onConfirm={() => void handleConfirmDelete()}
      />
    </div>
  );
}
