"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { useAuth } from "@/components/AuthProvider";
import { DatasetAnomalyPanel } from "@/components/DatasetAnomalyPanel";
import { DatasetClusteringPanel } from "@/components/DatasetClusteringPanel";
import { DatasetEdaPanel } from "@/components/DatasetEdaPanel";
import { DatasetModelLabPanel } from "@/components/DatasetModelLabPanel";
import { DatasetPreprocessingPanel } from "@/components/DatasetPreprocessingPanel";
import { DatasetProfilePanel } from "@/components/DatasetProfilePanel";
import { ReportsWorkspace } from "@/components/ReportsWorkspace";
import {
  getDataset,
  getDatasetPreview,
  updateDatasetSchema,
  type Dataset,
  type DatasetPreviewResponse,
  type SemanticDataType,
} from "@/lib/api";

const PREVIEW_PAGE_SIZE = 100;
const SEMANTIC_TYPES: SemanticDataType[] = [
  "numeric",
  "categorical",
  "boolean",
  "datetime",
  "text",
];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DatasetDetailWorkspace({ datasetId }: { datasetId: string }) {
  const { user, accessToken, loading: authLoading } = useAuth();

  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [offset, setOffset] = useState(0);
  const [activeTab, setActiveTab] = useState<
    | "preview"
    | "schema"
    | "profile"
    | "eda"
    | "preprocessing"
    | "unsupervised"
    | "model_lab"
    | "reports"
  >("preview");
  const [unsupervisedMode, setUnsupervisedMode] = useState<"clustering" | "anomaly">(
    "clustering",
  );
  const [loading, setLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [savingCol, setSavingCol] = useState<string | null>(null);
  const [schemaMessage, setSchemaMessage] = useState<string | null>(null);

  const loadDatasetAndPreview = useCallback(
    async (pageOffset: number, signal?: AbortSignal) => {
      if (!accessToken) return;
      setLoading(true);
      setErrorMessage(null);
      try {
        const [ds, prev] = await Promise.all([
          getDataset(accessToken, datasetId, signal),
          getDatasetPreview(accessToken, datasetId, {
            offset: pageOffset,
            limit: PREVIEW_PAGE_SIZE,
            signal,
          }),
        ]);
        setDataset(ds);
        setPreview(prev);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorMessage(error instanceof Error ? error.message : "Failed to load dataset.");
      } finally {
        setLoading(false);
      }
    },
    [accessToken, datasetId],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadDatasetAndPreview(offset, controller.signal);
    return () => controller.abort();
  }, [loadDatasetAndPreview, offset]);

  async function handleTypeChange(columnName: string, selectedValue: string) {
    if (!accessToken) return;
    const overrideValue: SemanticDataType | null =
      selectedValue === "auto" ? null : (selectedValue as SemanticDataType);
    setSavingCol(columnName);
    setSchemaMessage(null);
    setErrorMessage(null);
    try {
      const updated = await updateDatasetSchema(accessToken, datasetId, {
        [columnName]: overrideValue,
      });
      setDataset(updated);
      setSchemaMessage(`Updated column "${columnName}" type.`);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to update column type.");
    } finally {
      setSavingCol(null);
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
          Dataset Inspection
        </h1>
        <p className="mt-2 text-sm text-[#5E5A50] dark:text-[#898989]">
          Sign in to inspect dataset rows and column schemas.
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

  const columns = dataset?.schema_json?.columns ?? preview?.columns ?? [];
  const totalRows = dataset?.row_count ?? 0;
  const hasPrev = offset > 0;
  const hasNext = offset + PREVIEW_PAGE_SIZE < totalRows;

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-2 text-xs text-[#5E5A50] dark:text-[#898989]">
        <Link href="/datasets" className="hover:text-[#1F1E1B] dark:hover:text-white">
          Datasets
        </Link>
        <span>/</span>
        <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
          {dataset?.name ?? "Inspection"}
        </span>
      </div>

      {errorMessage ? (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
        >
          {errorMessage}
        </div>
      ) : null}

      {loading && !dataset ? (
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
          Loading dataset preview and schema…
        </div>
      ) : dataset ? (
        <>
          <header className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E4DFD3] pb-5 dark:border-[#262626]">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
                Dataset Inspection
              </p>
              <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
                {dataset.name}
              </h1>
              <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
                Original file stored privately and immutably ({dataset.storage_path})
              </p>
            </div>
            <Link
              href={`/projects/${dataset.project_id}`}
              className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#1F1E1B] transition-colors hover:bg-[#F0ECE3] dark:border-[#2E2E2E] dark:bg-[#222222] dark:text-[#EDEDED] dark:hover:bg-[#2A2A2A]"
            >
              Back to project
            </Link>
          </header>

          <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
                Rows
              </dt>
              <dd className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                {dataset.row_count?.toLocaleString() ?? "—"}
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
                Columns
              </dt>
              <dd className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                {dataset.column_count ?? "—"}
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
                File Size
              </dt>
              <dd className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                {formatBytes(dataset.file_size_bytes)}
              </dd>
            </div>
            <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-4 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
                Memory Estimate
              </dt>
              <dd className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                {dataset.schema_json
                  ? formatBytes(dataset.schema_json.memory_estimate_bytes)
                  : "—"}
              </dd>
            </div>
          </dl>

          <div className="zelphi-tab-scroll overflow-x-auto pb-2">
            <div
              className="flex min-w-max items-center gap-1 border-b border-[#E4DFD3] dark:border-[#2A2A2A]"
              role="tablist"
              aria-label="Dataset views"
            >
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "preview"}
                onClick={() => setActiveTab("preview")}
                className={`shrink-0 whitespace-nowrap -mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors sm:text-sm ${
                  activeTab === "preview"
                    ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                    : "border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Data Preview
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "schema"}
                onClick={() => setActiveTab("schema")}
                className={`shrink-0 whitespace-nowrap -mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors sm:text-sm ${
                  activeTab === "schema"
                    ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                    : "border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Schema &amp; Types ({columns.length})
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "profile"}
                onClick={() => setActiveTab("profile")}
                className={`shrink-0 whitespace-nowrap -mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors sm:text-sm ${
                  activeTab === "profile"
                    ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                    : "border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Data Profile
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "eda"}
                onClick={() => setActiveTab("eda")}
                className={`shrink-0 whitespace-nowrap -mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors sm:text-sm ${
                  activeTab === "eda"
                    ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                    : "border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                EDA Workspace
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "preprocessing"}
                onClick={() => setActiveTab("preprocessing")}
                className={`shrink-0 whitespace-nowrap -mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors sm:text-sm ${
                  activeTab === "preprocessing"
                    ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                    : "border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Cleaning &amp; Preprocessing
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "unsupervised"}
                onClick={() => setActiveTab("unsupervised")}
                className={`shrink-0 whitespace-nowrap -mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors sm:text-sm ${
                  activeTab === "unsupervised"
                    ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                    : "border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Unsupervised
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "model_lab"}
                onClick={() => setActiveTab("model_lab")}
                className={`shrink-0 whitespace-nowrap -mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors sm:text-sm ${
                  activeTab === "model_lab"
                    ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                    : "border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Model Lab
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "reports"}
                onClick={() => setActiveTab("reports")}
                className={`shrink-0 whitespace-nowrap -mb-px border-b-2 px-3 py-2 text-xs font-medium transition-colors sm:text-sm ${
                  activeTab === "reports"
                    ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                    : "border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                }`}
              >
                Reports
              </button>
            </div>
          </div>

          {activeTab === "preview" ? (
            <section className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#5E5A50] dark:text-[#898989]">
                <span>
                  Showing rows {totalRows === 0 ? 0 : offset + 1}–
                  {Math.min(offset + (preview?.rows.length ?? 0), totalRows)} of{" "}
                  {totalRows.toLocaleString()}
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={!hasPrev || loading}
                    onClick={() => setOffset((prev) => Math.max(0, prev - PREVIEW_PAGE_SIZE))}
                    className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1 font-medium text-[#5E5A50] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={!hasNext || loading}
                    onClick={() => setOffset((prev) => prev + PREVIEW_PAGE_SIZE)}
                    className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1 font-medium text-[#5E5A50] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                  >
                    Next
                  </button>
                </div>
              </div>

              <div className="overflow-x-auto rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
                <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                  <thead className="bg-[#F0ECE3] dark:bg-[#1F1F1F]">
                    <tr>
                      {columns.map((col) => (
                        <th
                          key={col.name}
                          className="whitespace-nowrap px-4 py-3 font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
                        >
                          <div>{col.name}</div>
                          <span className="mt-0.5 inline-block rounded bg-[#E4DFD3] px-1.5 py-0.5 text-[10px] font-medium text-[#5E5A50] dark:bg-[#2C2C2C] dark:text-[#EDEDED]">
                            {col.effective_type}
                          </span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E4DFD3] dark:divide-[#2A2A2A]">
                    {(preview?.rows ?? []).map((row, rowIdx) => (
                      <tr key={rowIdx} className="hover:bg-[#F0ECE3] dark:hover:bg-[#1F1F1F]">
                        {columns.map((col) => {
                          const cell = row[col.name];
                          return (
                            <td
                              key={col.name}
                              className="max-w-xs truncate whitespace-nowrap px-4 py-2 text-[#5E5A50] dark:text-[#A1A1A1]"
                            >
                              {cell === null || cell === undefined ? (
                                <span className="rounded bg-amber-50 px-1.5 py-0.5 font-mono text-[10px] text-amber-800 dark:bg-amber-950/70 dark:text-amber-200">
                                  null
                                </span>
                              ) : (
                                String(cell)
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ) : activeTab === "schema" ? (
            <section className="space-y-4">
              {schemaMessage ? (
                <p
                  role="status"
                  className="rounded-lg border border-emerald-200 bg-[#E6F4EC] px-3 py-2 text-sm text-emerald-900 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
                >
                  {schemaMessage}
                </p>
              ) : null}

              <div className="overflow-x-auto rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
                <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-sm dark:divide-[#2A2A2A]">
                  <thead className="bg-[#F0ECE3] text-xs uppercase text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                    <tr>
                      <th className="px-4 py-3">Column</th>
                      <th className="px-4 py-3">Safe ID</th>
                      <th className="px-4 py-3">Nulls</th>
                      <th className="px-4 py-3">Inferred</th>
                      <th className="px-4 py-3">Effective Type</th>
                      <th className="px-4 py-3">Override</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E4DFD3] text-xs dark:divide-[#2A2A2A]">
                    {columns.map((col) => (
                      <tr key={col.name} className="hover:bg-[#F0ECE3] dark:hover:bg-[#1F1F1F]">
                        <td className="px-4 py-3 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                          {col.name}
                        </td>
                        <td className="px-4 py-3 font-mono text-[#5E5A50] dark:text-[#898989]">
                          {col.safe_name}
                        </td>
                        <td className="px-4 py-3 text-[#5E5A50] dark:text-[#A1A1A1]">
                          {col.null_count}
                        </td>
                        <td className="px-4 py-3 text-[#5E5A50] dark:text-[#A1A1A1]">
                          {col.inferred_type}
                        </td>
                        <td className="px-4 py-3">
                          <span className="rounded bg-[#E6F4EC] px-2 py-0.5 font-medium text-emerald-800 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                            {col.effective_type}
                          </span>
                        </td>
                        <td className="px-4 py-3">
                          <label htmlFor={`override-${col.safe_name}`} className="sr-only">
                            Override type for {col.name}
                          </label>
                          <select
                            id={`override-${col.safe_name}`}
                            aria-label={`Override type for ${col.name}`}
                            disabled={savingCol === col.name}
                            value={col.override_type ?? "auto"}
                            onChange={(e) => void handleTypeChange(col.name, e.target.value)}
                            className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2 py-1 text-xs text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                          >
                            <option value="auto">Auto ({col.inferred_type})</option>
                            {SEMANTIC_TYPES.map((typeOption) => (
                              <option key={typeOption} value={typeOption}>
                                {typeOption}
                              </option>
                            ))}
                          </select>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ) : activeTab === "profile" ? (
            <DatasetProfilePanel
              datasetId={datasetId}
              accessToken={accessToken}
              onConfigurePii={() => setActiveTab("preprocessing")}
            />
          ) : activeTab === "eda" ? (
            <DatasetEdaPanel datasetId={datasetId} accessToken={accessToken} />
          ) : activeTab === "preprocessing" ? (
            <DatasetPreprocessingPanel
              datasetId={datasetId}
              accessToken={accessToken}
              columns={columns}
            />
          ) : activeTab === "unsupervised" ? (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div
                  role="group"
                  aria-label="Unsupervised analysis mode"
                  className="inline-flex rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-1 dark:border-[#262626] dark:bg-[#222222]"
                >
                  <button
                    type="button"
                    aria-pressed={unsupervisedMode === "clustering"}
                    onClick={() => setUnsupervisedMode("clustering")}
                    className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors ${
                      unsupervisedMode === "clustering"
                        ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                        : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-[#EDEDED]"
                    }`}
                  >
                    Clustering
                  </button>
                  <button
                    type="button"
                    aria-pressed={unsupervisedMode === "anomaly"}
                    onClick={() => setUnsupervisedMode("anomaly")}
                    className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors ${
                      unsupervisedMode === "anomaly"
                        ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                        : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-[#EDEDED]"
                    }`}
                  >
                    Anomaly Detection
                  </button>
                </div>
              </div>

              {unsupervisedMode === "clustering" ? (
                <DatasetClusteringPanel
                  datasetId={datasetId}
                  accessToken={accessToken}
                  columns={columns}
                />
              ) : (
                <DatasetAnomalyPanel
                  datasetId={datasetId}
                  accessToken={accessToken}
                  columns={columns}
                />
              )}
            </div>
          ) : activeTab === "model_lab" ? (
            <DatasetModelLabPanel
              datasetId={datasetId}
              accessToken={accessToken}
              columns={columns}
            />
          ) : (
            <ReportsWorkspace
              initialProjectId={dataset.project_id}
              initialDatasetId={dataset.id}
            />
          )}
        </>
      ) : null}
    </div>
  );
}
