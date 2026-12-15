"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { useAuth } from "@/components/AuthProvider";
import { listDatasets, listProjects, type Dataset, type Project } from "@/lib/api";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DatasetsListWorkspace() {
  const { user, accessToken, loading: authLoading } = useAuth();

  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [projectsById, setProjectsById] = useState<Record<string, Project>>({});
  const [loading, setLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const loadData = useCallback(
    async (signal?: AbortSignal) => {
      if (!accessToken) {
        setDatasets([]);
        return;
      }
      setLoading(true);
      setErrorMessage(null);
      try {
        const [dsResp, projResp] = await Promise.all([
          listDatasets(accessToken, { signal }),
          listProjects(accessToken, { includeArchived: true, signal }),
        ]);
        const projectMap: Record<string, Project> = {};
        for (const project of projResp.items) {
          projectMap[project.id] = project;
        }
        setProjectsById(projectMap);
        setDatasets(dsResp.items);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorMessage(error instanceof Error ? error.message : "Failed to load datasets.");
      } finally {
        setLoading(false);
      }
    },
    [accessToken],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadData(controller.signal);
    return () => controller.abort();
  }, [loadData]);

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
        <h1 className="text-xl font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">Datasets</h1>
        <p className="mt-2 text-sm text-[#5E5A50] dark:text-[#898989]">
          Sign in to inspect uploaded datasets and schemas.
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
            Workspace
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
            Datasets
          </h1>
          <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
            Browse uploaded CSV and XLSX datasets across your projects. Open any project to upload
            a new dataset.
          </p>
        </div>
        <Link
          href="/projects"
          className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white shadow-sm transition-colors hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
        >
          Open projects to upload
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

      {loading ? (
        <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
          Loading datasets…
        </div>
      ) : datasets.length === 0 ? (
        <div className="rounded-xl border border-dashed border-[#D6D0C2] bg-[#FCFBF8] p-8 text-center dark:border-[#2E2E2E] dark:bg-[#171717]">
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
              <ellipse cx="10" cy="5.25" rx="6.25" ry="2.25" />
              <path d="M3.75 5.25v9.5C3.75 16 6.55 17 10 17s6.25-1 6.25-2.25v-9.5" />
              <path d="M3.75 10C3.75 11.24 6.55 12.25 10 12.25s6.25-1 6.25-2.25" />
            </svg>
          </div>
          <p className="text-sm text-[#5E5A50] dark:text-[#898989]">
            No datasets uploaded yet. Open a project from{" "}
            <Link
              href="/projects"
              className="font-medium text-[#006239] underline dark:text-[#3ECF8E]"
            >
              Projects
            </Link>{" "}
            to upload a CSV or XLSX file.
          </p>
        </div>
      ) : (
        <ul className="grid gap-4 md:grid-cols-2">
          {datasets.map((dataset) => {
            const parentProject = projectsById[dataset.project_id];
            return (
              <li
                key={dataset.id}
                className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm transition-colors hover:border-[#006239]/45 dark:border-[#262626] dark:bg-[#171717] dark:hover:border-[#3ECF8E]/40"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      {dataset.name}
                    </h2>
                    <p className="mt-0.5 text-xs text-[#5E5A50] dark:text-[#898989]">
                      Project:{" "}
                      {parentProject ? (
                        <Link
                          href={`/projects/${parentProject.id}`}
                          className="font-medium text-[#5E5A50] hover:underline dark:text-[#A1A1A1]"
                        >
                          {parentProject.name}
                        </Link>
                      ) : (
                        dataset.project_id
                      )}
                    </p>
                  </div>
                  <span className="rounded-md bg-[#F0ECE3] px-2 py-0.5 font-mono text-[11px] font-medium uppercase text-[#5E5A50] dark:bg-[#222222] dark:text-[#A1A1A1]">
                    {dataset.file_type}
                  </span>
                </div>

                <dl className="mt-3.5 grid grid-cols-3 gap-2 rounded-lg border border-[#E4DFD3]/80 bg-[#F0ECE3]/60 px-3 py-2 text-xs dark:border-[#262626] dark:bg-[#222222]/60">
                  <div>
                    <dt className="text-[11px] text-[#5E5A50] dark:text-[#898989]">Rows</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                      {dataset.row_count?.toLocaleString() ?? "—"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[11px] text-[#5E5A50] dark:text-[#898989]">Columns</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                      {dataset.column_count ?? "—"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[11px] text-[#5E5A50] dark:text-[#898989]">Size</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#1F1E1B] dark:text-[#EDEDED]">
                      {formatBytes(dataset.file_size_bytes)}
                    </dd>
                  </div>
                </dl>

                <div className="mt-4 border-t border-[#E4DFD3] pt-3 dark:border-[#262626]">
                  <Link
                    href={`/datasets/${dataset.id}`}
                    className="inline-block rounded-md border border-[#3ECF8E]/35 bg-[#E6F4EC] px-3 py-1.5 text-xs font-medium text-[#006239] transition-colors hover:bg-[#D5ECDF] dark:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#006239]/25"
                  >
                    Inspect preview &amp; schema
                  </Link>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
