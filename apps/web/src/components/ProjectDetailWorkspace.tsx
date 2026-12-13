"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState, type ChangeEvent, type FormEvent } from "react";

import { useAuth } from "@/components/AuthProvider";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import {
  deleteProject,
  getProject,
  listProjectDatasets,
  uploadDataset,
  type Dataset,
  type Project,
} from "@/lib/api";

export const DEFAULT_MAX_UPLOAD_MB = 10;

export function getMaxClientUploadMb(): number {
  const parsed = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_MAX_UPLOAD_MB;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function ProjectDetailWorkspace({ projectId }: { projectId: string }) {
  const router = useRouter();
  const { user, accessToken, loading: authLoading } = useAuth();
  const maxUploadMb = getMaxClientUploadMb();
  const maxUploadBytes = maxUploadMb * 1024 * 1024;

  const [project, setProject] = useState<Project | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [loading, setLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false);
  const [deletingProject, setDeletingProject] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const loadWorkspace = useCallback(
    async (signal?: AbortSignal) => {
      if (!accessToken) return;
      setLoading(true);
      setErrorMessage(null);
      try {
        const [proj, dsList] = await Promise.all([
          getProject(accessToken, projectId, signal),
          listProjectDatasets(accessToken, projectId, { signal }),
        ]);
        setProject(proj);
        setDatasets(dsList.items);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorMessage(error instanceof Error ? error.message : "Failed to load project.");
      } finally {
        setLoading(false);
      }
    },
    [accessToken, projectId],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadWorkspace(controller.signal);
    return () => controller.abort();
  }, [loadWorkspace]);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    setUploadSuccess(null);
    const file = event.target.files?.[0] ?? null;
    setSelectedFile(file);
    if (file && file.size > maxUploadBytes) {
      setUploadError(`Uploaded file exceeds the ${maxUploadMb} MB limit.`);
      return;
    }
    setUploadError(null);
  }

  async function handleUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!accessToken) return;
    setUploadError(null);
    setUploadSuccess(null);

    if (!selectedFile) {
      setUploadError("Select a .csv or .xlsx file to upload.");
      return;
    }

    const lowerName = selectedFile.name.toLowerCase();
    if (!lowerName.endsWith(".csv") && !lowerName.endsWith(".xlsx")) {
      setUploadError("Unsupported file format. Only .csv and .xlsx files are allowed.");
      return;
    }

    if (selectedFile.size === 0) {
      setUploadError("Uploaded file is empty.");
      return;
    }

    if (selectedFile.size > maxUploadBytes) {
      setUploadError(`Uploaded file exceeds the ${maxUploadMb} MB limit.`);
      return;
    }

    setUploading(true);
    try {
      const created = await uploadDataset(accessToken, projectId, selectedFile);
      setDatasets((prev) => [created, ...prev]);
      setSelectedFile(null);
      setUploadSuccess(`Uploaded ${created.name} (${created.row_count ?? 0} rows).`);
      const input = document.getElementById("dataset-file-input") as HTMLInputElement | null;
      if (input) {
        input.value = "";
      }
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleConfirmDeleteProject() {
    if (!accessToken || !project) return;
    setDeletingProject(true);
    setDeleteError(null);
    try {
      await deleteProject(accessToken, project.id);
      setConfirmDeleteOpen(false);
      router.push("/projects");
    } catch (error) {
      setDeleteError(error instanceof Error ? error.message : "Failed to delete project.");
    } finally {
      setDeletingProject(false);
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
          Project Workspace
        </h1>
        <p className="mt-2 text-sm text-[#5E5A50] dark:text-[#898989]">
          Sign in to inspect this project and upload datasets.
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
      <div className="flex items-center gap-2 text-xs text-[#5E5A50] dark:text-[#898989]">
        <Link href="/projects" className="hover:text-[#1F1E1B] dark:hover:text-white">
          Projects
        </Link>
        <span>/</span>
        <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
          {project?.name ?? "Workspace"}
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

      {loading && !project ? (
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
          Loading project workspace…
        </div>
      ) : project ? (
        <>
          <header className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E4DFD3] pb-5 dark:border-[#2A2A2A]">
            <div>
              <h1 className="text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
                {project.name}
              </h1>
              <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
                {project.description ?? "No description provided."}
              </p>
            </div>
            <button
              type="button"
              disabled={deletingProject}
              onClick={() => {
                setDeleteError(null);
                setConfirmDeleteOpen(true);
              }}
              className="rounded-lg border border-rose-200 bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50 dark:border-rose-900/60 dark:bg-[#171717] dark:text-rose-300 dark:hover:bg-rose-950/50"
            >
              Delete project
            </button>
          </header>

          <section
            aria-labelledby="upload-dataset-heading"
            className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
          >
            <h2
              id="upload-dataset-heading"
              className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
            >
              Upload dataset
            </h2>
            <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
              Upload a CSV or XLSX file (up to 5,000 rows, max {maxUploadMb} MB). Original files
              are stored privately and never modified in place.
            </p>

            <form onSubmit={(e) => void handleUpload(e)} className="mt-4 space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <label htmlFor="dataset-file-input" className="sr-only">
                  Dataset file (.csv or .xlsx)
                </label>
                <input
                  id="dataset-file-input"
                  type="file"
                  accept=".csv,.xlsx"
                  onChange={handleFileChange}
                  className="block w-full max-w-md text-sm text-[#5E5A50] file:mr-3 file:rounded-lg file:border file:border-slate-300 file:bg-slate-50 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-slate-700 hover:file:bg-slate-100 dark:text-[#A1A1A1] dark:file:border-[#333333] dark:file:bg-[#232323] dark:file:text-[#EDEDED] dark:hover:file:bg-[#2C2C2C]"
                />
                <button
                  type="submit"
                  disabled={uploading}
                  className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                >
                  {uploading ? "Uploading…" : "Upload dataset"}
                </button>
              </div>

              {uploadError ? (
                <p
                  role="alert"
                  className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
                >
                  {uploadError}
                </p>
              ) : null}

              {uploadSuccess ? (
                <p
                  role="status"
                  className="rounded-lg border border-emerald-200 bg-[#E6F4EC] px-3 py-2 text-sm text-emerald-900 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
                >
                  {uploadSuccess}
                </p>
              ) : null}
            </form>
          </section>

          <section aria-labelledby="project-datasets-heading" className="space-y-3">
            <h2
              id="project-datasets-heading"
              className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
            >
              Datasets in this project
            </h2>

            {datasets.length === 0 ? (
              <div className="rounded-xl border border-dashed border-[#D6D0C2] bg-[#FCFBF8] p-8 text-center text-sm text-[#5E5A50] dark:border-[#333333] dark:bg-[#171717] dark:text-[#898989]">
                No datasets uploaded yet. Upload a CSV or XLSX file above.
              </div>
            ) : (
              <ul className="grid gap-4 md:grid-cols-2">
                {datasets.map((dataset) => (
                  <li
                    key={dataset.id}
                    className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <h3 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                        {dataset.name}
                      </h3>
                      <span className="rounded bg-[#F0ECE3] px-2 py-0.5 text-xs font-medium uppercase text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                        {dataset.file_type}
                      </span>
                    </div>
                    <dl className="mt-3 grid grid-cols-3 gap-2 text-xs text-[#5E5A50] dark:text-[#898989]">
                      <div>
                        <dt className="text-[#5E5A50] dark:text-[#898989]">Rows</dt>
                        <dd className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                          {dataset.row_count?.toLocaleString() ?? "—"}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-[#5E5A50] dark:text-[#898989]">Columns</dt>
                        <dd className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                          {dataset.column_count ?? "—"}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-[#5E5A50] dark:text-[#898989]">Size</dt>
                        <dd className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                          {formatBytes(dataset.file_size_bytes)}
                        </dd>
                      </div>
                    </dl>
                    <div className="mt-4 border-t border-[#E4DFD3] pt-3 dark:border-[#2A2A2A]">
                      <Link
                        href={`/datasets/${dataset.id}`}
                        className="inline-block rounded-md border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                      >
                        Inspect preview &amp; schema
                      </Link>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </>
      ) : null}

      <ConfirmDialog
        open={confirmDeleteOpen && Boolean(project)}
        title="Delete this project?"
        message={
          project ? `Are you sure you want to permanently delete ${project.name}?` : ""
        }
        supportingText="This action cannot be undone. All datasets, experiments, and reports in this project will be permanently deleted."
        confirmLabel="Delete project"
        loadingLabel="Deleting..."
        destructive
        loading={deletingProject}
        errorMessage={deleteError}
        onConfirm={() => void handleConfirmDeleteProject()}
        onCancel={() => {
          if (!deletingProject) {
            setConfirmDeleteOpen(false);
            setDeleteError(null);
          }
        }}
      />
    </div>
  );
}
