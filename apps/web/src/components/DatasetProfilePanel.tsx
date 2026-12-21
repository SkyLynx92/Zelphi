"use client";

import { useCallback, useEffect, useState } from "react";

import { AiExplanationCard } from "@/components/AiExplanationCard";
import {
  ApiError,
  exportDatasetAnalysis,
  getAnalysisJob,
  getDatasetProfile,
  startDatasetProfile,
  type AnalysisJob,
  type DatasetProfileResult,
} from "@/lib/api";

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

function formatNumber(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined) return "—";
  return val.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function formatPiiTypeLabel(piiType: string): string {
  return piiType.replaceAll("_", " ");
}

export function DatasetProfilePanel({
  datasetId,
  accessToken,
  onConfigurePii,
}: {
  datasetId: string;
  accessToken: string;
  onConfigurePii?: () => void;
}) {
  const [result, setResult] = useState<DatasetProfileResult | null>(null);
  const [activeJob, setActiveJob] = useState<AnalysisJob | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const loadLatestProfile = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setErrorMessage(null);
      try {
        const res = await getDatasetProfile(accessToken, datasetId, signal);
        setResult(res);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        if (error instanceof ApiError && error.status === 404) {
          setResult(null);
          return;
        }
        setErrorMessage(error instanceof Error ? error.message : "Failed to load profile.");
      } finally {
        setLoading(false);
      }
    },
    [accessToken, datasetId],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadLatestProfile(controller.signal);
    return () => controller.abort();
  }, [loadLatestProfile]);

  useEffect(() => {
    if (!activeJob || (activeJob.status !== "queued" && activeJob.status !== "running")) {
      return;
    }
    const timer = window.setTimeout(() => {
      void getAnalysisJob(accessToken, activeJob.id)
        .then((updated) => {
          setActiveJob(updated);
          if (updated.status === "succeeded") {
            void loadLatestProfile();
          } else if (updated.status === "failed") {
            setErrorMessage(updated.error_message_safe ?? "Profiling job failed.");
          }
        })
        .catch((err) => {
          setErrorMessage(err instanceof Error ? err.message : "Failed to poll job status.");
        });
    }, 300);
    return () => window.clearTimeout(timer);
  }, [accessToken, activeJob, loadLatestProfile]);

  async function handleRunProfile() {
    setErrorMessage(null);
    try {
      const job = await startDatasetProfile(accessToken, datasetId);
      setActiveJob(job);
      if (job.status === "succeeded") {
        await loadLatestProfile();
      } else if (job.status === "failed") {
        setErrorMessage(job.error_message_safe ?? "Profiling job failed.");
      }
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to start profiling.");
    }
  }

  const isRunning = activeJob?.status === "queued" || activeJob?.status === "running";

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
        <div>
          <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
            Data Quality &amp; Profile
          </h2>
          <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
            Computed deterministically in Python (missingness, duplicates, quantiles, IQR outliers,
            and cardinality).
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {result ? (
            <>
              <button
                type="button"
                onClick={() => {
                  void exportDatasetAnalysis(accessToken, datasetId, "csv", "profile")
                    .then((blob) => triggerBlobDownload(blob, "profile_analysis.csv"))
                    .catch((err) =>
                      setErrorMessage(err instanceof Error ? err.message : "Export failed."),
                    );
                }}
                className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
              >
                Export Profile CSV
              </button>
              <button
                type="button"
                onClick={() => {
                  void exportDatasetAnalysis(accessToken, datasetId, "json", "profile")
                    .then((blob) => triggerBlobDownload(blob, "profile_analysis.json"))
                    .catch((err) =>
                      setErrorMessage(err instanceof Error ? err.message : "Export failed."),
                    );
                }}
                className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
              >
                Export Profile JSON
              </button>
            </>
          ) : null}
          <button
            type="button"
            disabled={isRunning}
            onClick={() => void handleRunProfile()}
            className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
          >
            {isRunning ? "Profiling…" : result ? "Rerun profile" : "Run profile"}
          </button>
        </div>
      </div>

      {isRunning && activeJob ? (
        <div
          role="status"
          className="rounded-xl border border-emerald-200 bg-[#E6F4EC] p-4 text-sm dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15"
        >
          <div className="flex items-center justify-between font-medium text-emerald-950 dark:text-[#3ECF8E]">
            <span>Profiling job ({activeJob.status})</span>
            <span>{activeJob.progress}%</span>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-emerald-200 dark:bg-[#006239]/25">
            <div
              className="h-full bg-[#006239] transition-all dark:bg-[#3ECF8E]"
              style={{ width: `${activeJob.progress}%` }}
            />
          </div>
        </div>
      ) : null}

      {errorMessage ? (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
        >
          {errorMessage}
        </div>
      ) : null}

      {loading && !result ? (
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
          Loading profiling summary…
        </div>
      ) : !result ? (
        <div className="rounded-xl border border-dashed border-[#D6D0C2] bg-[#FCFBF8] p-8 text-center text-sm text-[#5E5A50] dark:border-[#333333] dark:bg-[#171717] dark:text-[#898989]">
          No profile computed yet. Click <strong>Run profile</strong> above to analyze missing
          values, duplicates, distributions, and quality flags.
        </div>
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Duplicate Rows</dt>
              <dd className="mt-1 text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {result.profile.summary.duplicate_row_count.toLocaleString()} (
                {result.profile.summary.duplicate_row_pct}%)
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Missing Cells</dt>
              <dd className="mt-1 text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {result.profile.summary.total_missing_cells.toLocaleString()} (
                {result.profile.summary.total_missing_pct}%)
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Constant Columns</dt>
              <dd className="mt-1 text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {result.profile.summary.constant_columns.length}
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Potential ID Columns</dt>
              <dd className="mt-1 text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {result.profile.summary.potential_id_columns.length}
              </dd>
            </div>
          </dl>

          {(result.profile.summary.pii_findings ?? []).length > 0 ? (() => {
            const piiFindings = result.profile.summary.pii_findings ?? [];
            const hasElevatedPii = piiFindings.some(
              (f) => f.confidence === "high" || f.confidence === "medium",
            );
            return (
              <div
                role="region"
                aria-label="Privacy and PII scan"
                className={`space-y-3 rounded-xl border p-4 text-xs ${
                  hasElevatedPii
                    ? "border-rose-200 bg-rose-50/70 text-rose-950 dark:border-rose-800/80 dark:bg-rose-950/40 dark:text-rose-200"
                    : "border-amber-200 bg-amber-50/80 text-amber-950 dark:border-amber-800/80 dark:bg-amber-950/40 dark:text-amber-200"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <p className="font-semibold">
                      Privacy &amp; PII Scan ({piiFindings.length} flagged column
                      {piiFindings.length === 1 ? "" : "s"})
                    </p>
                    <p className="mt-0.5 text-[11px] opacity-85">
                      Sample-based detection (raw matched PII values are masked or omitted). Choose
                      Drop, Mask, or Hash before training or exporting CSVs.
                    </p>
                  </div>
                  {onConfigurePii ? (
                    <button
                      type="button"
                      onClick={onConfigurePii}
                      className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] dark:bg-[#006239] dark:hover:bg-[#007746]"
                    >
                      Configure PII Guardrails →
                    </button>
                  ) : null}
                </div>

                <div className="grid gap-2 sm:grid-cols-2">
                  {piiFindings.map((finding) => (
                    <div
                      key={finding.column}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 text-[#1F1E1B] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#EDEDED]"
                    >
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-mono font-semibold">{finding.column}</span>
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                            finding.confidence === "high"
                              ? "bg-rose-100 text-rose-800 dark:bg-rose-950/70 dark:text-rose-200"
                              : finding.confidence === "medium"
                                ? "bg-amber-100 text-amber-900 dark:bg-amber-950/70 dark:text-amber-200"
                                : "bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]"
                          }`}
                        >
                          {formatPiiTypeLabel(finding.pii_type)} · {finding.confidence}
                        </span>
                      </div>
                      <span className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                        {finding.pii_type === "name_hint"
                          ? "column-name hint"
                          : `${Math.round(finding.match_ratio * 100)}% match`}{" "}
                        · rec: <strong className="uppercase">{finding.recommended_action}</strong>
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            );
          })() : null}

          {result.profile.summary.constant_columns.length > 0 ||
          result.profile.summary.potential_id_columns.length > 0 ||
          result.profile.summary.high_missing_columns.length > 0 ? (
            <div className="space-y-1 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-950 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
              <p className="font-semibold">Quality flags</p>
              {result.profile.summary.constant_columns.length > 0 ? (
                <p>Constant columns: {result.profile.summary.constant_columns.join(", ")}</p>
              ) : null}
              {result.profile.summary.potential_id_columns.length > 0 ? (
                <p>Potential ID columns: {result.profile.summary.potential_id_columns.join(", ")}</p>
              ) : null}
              {result.profile.summary.high_missing_columns.length > 0 ? (
                <p>
                  High missingness (&ge;50%):{" "}
                  {result.profile.summary.high_missing_columns.join(", ")}
                </p>
              ) : null}
            </div>
          ) : null}

          <div className="overflow-x-auto rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
            <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
              <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                <tr>
                  <th className="px-4 py-3">Column</th>
                  <th className="px-4 py-3">Type</th>
                  <th className="px-4 py-3">Missing</th>
                  <th className="px-4 py-3">Unique</th>
                  <th className="px-4 py-3">Summary Metrics</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E4DFD3] dark:divide-[#2A2A2A]">
                {result.profile.columns.map((col) => (
                  <tr key={col.name} className="hover:bg-[#F0ECE3] dark:hover:bg-[#1F1F1F]">
                    <td className="px-4 py-3 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                      <div>{col.name}</div>
                      {col.pii_finding ? (
                        <span className="mr-1 mt-1 inline-block rounded bg-rose-100 px-1.5 py-0.5 text-[10px] font-medium text-rose-800 dark:bg-rose-950/70 dark:text-rose-200">
                          PII: {formatPiiTypeLabel(col.pii_finding.pii_type)}
                        </span>
                      ) : null}
                      {col.is_constant ? (
                        <span className="mt-1 inline-block rounded bg-amber-100 px-1.5 py-0.5 text-[10px] text-amber-900 dark:bg-amber-950/70 dark:text-amber-200">
                          constant
                        </span>
                      ) : null}
                      {col.is_potential_id ? (
                        <span className="mt-1 inline-block rounded bg-[#F0ECE3] px-1.5 py-0.5 text-[10px] text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                          potential ID
                        </span>
                      ) : null}
                    </td>
                    <td className="px-4 py-3">
                      <span className="rounded bg-[#E6F4EC] px-2 py-0.5 font-medium text-emerald-800 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                        {col.effective_type}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-[#5E5A50] dark:text-[#A1A1A1]">
                      {col.missing_count} ({col.missing_pct}%)
                    </td>
                    <td className="px-4 py-3 text-[#5E5A50] dark:text-[#A1A1A1]">
                      {col.unique_count} ({Math.round(col.cardinality_ratio * 100)}%)
                    </td>
                    <td className="px-4 py-3 text-[#5E5A50] dark:text-[#A1A1A1]">
                      {col.numeric_stats ? (
                        <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 sm:grid-cols-3">
                          <span>Mean: {formatNumber(col.numeric_stats.mean)}</span>
                          <span>Median: {formatNumber(col.numeric_stats.median)}</span>
                          <span>Std: {formatNumber(col.numeric_stats.std)}</span>
                          <span>
                            Range: {formatNumber(col.numeric_stats.min)} –{" "}
                            {formatNumber(col.numeric_stats.max)}
                          </span>
                          <span>
                            Q25/Q75: {formatNumber(col.numeric_stats.q25)} /{" "}
                            {formatNumber(col.numeric_stats.q75)}
                          </span>
                          <span>
                            IQR Outliers: {col.numeric_stats.outlier_count} (
                            {col.numeric_stats.outlier_pct}%)
                          </span>
                        </div>
                      ) : col.datetime_stats ? (
                        <span>
                          {col.datetime_stats.min_date ?? "—"} to{" "}
                          {col.datetime_stats.max_date ?? "—"} (
                          {formatNumber(col.datetime_stats.span_days)} days)
                        </span>
                      ) : col.categorical_stats && col.categorical_stats.top_values.length > 0 ? (
                        <div className="flex flex-wrap gap-1.5">
                          {col.categorical_stats.top_values.slice(0, 4).map((item) => (
                            <span
                              key={item.value}
                              className="rounded bg-[#F0ECE3] px-2 py-0.5 text-[11px] dark:bg-[#232323] dark:text-[#EDEDED]"
                            >
                              {item.value}: {item.count} ({item.pct}%)
                            </span>
                          ))}
                        </div>
                      ) : (
                        "—"
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <AiExplanationCard
            accessToken={accessToken}
            datasetId={datasetId}
            scope="profile"
            title="AI Profile Insights"
          />
        </>
      )}
    </section>
  );
}
