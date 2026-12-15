"use client";

import Link from "next/link";
import { useCallback, useEffect, useState, type FormEvent } from "react";

import { useAuth } from "@/components/AuthProvider";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import { createProject, deleteProject, listProjects, updateProject, type Project } from "@/lib/api";

export function ProjectsWorkspace() {
  const { user, accessToken, loading: authLoading } = useAuth();

  const [projects, setProjects] = useState<Project[]>([]);
  const [includeArchived, setIncludeArchived] = useState(false);
  const [loading, setLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [newName, setNewName] = useState("");
  const [newDescription, setNewDescription] = useState("");
  const [creating, setCreating] = useState(false);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editDescription, setEditDescription] = useState("");
  const [savingId, setSavingId] = useState<string | null>(null);
  const [projectToDelete, setProjectToDelete] = useState<Project | null>(null);
  const [deletingProject, setDeletingProject] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const loadProjects = useCallback(
    async (signal?: AbortSignal) => {
      if (!accessToken) {
        setProjects([]);
        return;
      }
      setLoading(true);
      setErrorMessage(null);
      try {
        const result = await listProjects(accessToken, { includeArchived, signal });
        setProjects(result.items);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorMessage(error instanceof Error ? error.message : "Failed to load projects.");
      } finally {
        setLoading(false);
      }
    },
    [accessToken, includeArchived],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadProjects(controller.signal);
    return () => controller.abort();
  }, [loadProjects]);

  async function handleCreate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!accessToken) return;
    const trimmed = newName.trim();
    if (!trimmed) {
      setErrorMessage("Project name must not be blank.");
      return;
    }

    setCreating(true);
    setErrorMessage(null);
    try {
      const created = await createProject(accessToken, {
        name: trimmed,
        description: newDescription.trim() || null,
      });
      setProjects((prev) => [created, ...prev]);
      setNewName("");
      setNewDescription("");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to create project.");
    } finally {
      setCreating(false);
    }
  }

  function startEditing(project: Project) {
    setEditingId(project.id);
    setEditName(project.name);
    setEditDescription(project.description ?? "");
    setErrorMessage(null);
  }

  async function handleSaveEdit(event: FormEvent<HTMLFormElement>, projectId: string) {
    event.preventDefault();
    if (!accessToken) return;
    const trimmed = editName.trim();
    if (!trimmed) {
      setErrorMessage("Project name must not be blank.");
      return;
    }

    setSavingId(projectId);
    setErrorMessage(null);
    try {
      const updated = await updateProject(accessToken, projectId, {
        name: trimmed,
        description: editDescription.trim() || null,
      });
      setProjects((prev) => prev.map((item) => (item.id === projectId ? updated : item)));
      setEditingId(null);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to update project.");
    } finally {
      setSavingId(null);
    }
  }

  async function handleToggleArchive(project: Project) {
    if (!accessToken) return;
    setSavingId(project.id);
    setErrorMessage(null);
    const shouldArchive = project.archived_at === null;
    try {
      const updated = await updateProject(accessToken, project.id, {
        archived: shouldArchive,
      });
      setProjects((prev) => {
        const next = prev.map((item) => (item.id === project.id ? updated : item));
        return includeArchived ? next : next.filter((item) => item.archived_at === null);
      });
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to update archive state.");
    } finally {
      setSavingId(null);
    }
  }

  async function handleConfirmDelete() {
    if (!accessToken || !projectToDelete) return;
    const targetId = projectToDelete.id;
    setDeletingProject(true);
    setDeleteError(null);
    try {
      await deleteProject(accessToken, targetId);
      setProjects((prev) => prev.filter((item) => item.id !== targetId));
      if (editingId === targetId) {
        setEditingId(null);
      }
      setProjectToDelete(null);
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
        <h1 className="text-xl font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">Projects</h1>
        <p className="mt-2 text-sm text-[#5E5A50] dark:text-[#898989]">
          Sign in to create and manage your Zelphi analysis projects.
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
            Projects
          </h1>
          <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
            Organize uploaded datasets and modeling experiments by project.
          </p>
        </div>

        <label className="inline-flex items-center gap-2 rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] dark:border-[#262626] dark:bg-[#171717] dark:text-[#A1A1A1]">
          <input
            type="checkbox"
            checked={includeArchived}
            onChange={(e) => setIncludeArchived(e.target.checked)}
            className="h-3.5 w-3.5 rounded border-[#D6D0C2] text-[#006239] accent-[#006239] focus:ring-[#006239] dark:border-[#333333] dark:bg-[#222222] dark:accent-[#3ECF8E]"
          />
          <span>Show archived</span>
        </label>
      </header>

      <section
        aria-labelledby="create-project-heading"
        className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
      >
        <h2
          id="create-project-heading"
          className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
        >
          Create a project
        </h2>
        <form onSubmit={(e) => void handleCreate(e)} className="mt-4 grid gap-4 md:grid-cols-3">
          <div>
            <label
              htmlFor="project-name"
              className="block text-sm font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Project name
            </label>
            <input
              id="project-name"
              name="name"
              type="text"
              required
              maxLength={120}
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="Customer Churn Baseline"
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none focus:ring-1 focus:ring-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989] dark:focus:border-[#3ECF8E] dark:focus:ring-[#3ECF8E]"
            />
          </div>

          <div className="md:col-span-2">
            <label
              htmlFor="project-description"
              className="block text-sm font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Description (optional)
            </label>
            <div className="mt-1 flex gap-3">
              <input
                id="project-description"
                name="description"
                type="text"
                maxLength={2000}
                value={newDescription}
                onChange={(e) => setNewDescription(e.target.value)}
                placeholder="Quarterly retention dataset and baseline classifiers"
                className="flex-1 rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none focus:ring-1 focus:ring-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989] dark:focus:border-[#3ECF8E] dark:focus:ring-[#3ECF8E]"
              />
              <button
                type="submit"
                disabled={creating}
                className="shrink-0 rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
              >
                {creating ? "Creating…" : "Create project"}
              </button>
            </div>
          </div>
        </form>
      </section>

      {errorMessage ? (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
        >
          {errorMessage}
        </div>
      ) : null}

      <section aria-labelledby="project-list-heading" className="space-y-3">
        <h2
          id="project-list-heading"
          className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
        >
          Your projects
        </h2>

        {loading ? (
          <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
            Loading projects…
          </div>
        ) : projects.length === 0 ? (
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
                <path d="M2.75 5.5A1.75 1.75 0 0 1 4.5 3.75h3.1l1.5 1.75h6.4a1.75 1.75 0 0 1 1.75 1.75v7.5a1.75 1.75 0 0 1-1.75 1.75H4.5a1.75 1.75 0 0 1-1.75-1.75V5.5Z" />
              </svg>
            </div>
            <p className="text-sm text-[#5E5A50] dark:text-[#898989]">
              No projects yet. Create your first project above to get started.
            </p>
          </div>
        ) : (
          <ul className="grid gap-4 md:grid-cols-2">
            {projects.map((project) => {
              const isEditing = editingId === project.id;
              const isSaving = savingId === project.id;
              const isArchived = project.archived_at !== null;

              return (
                <li
                  key={project.id}
                  className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm transition-colors hover:border-[#006239]/45 dark:border-[#262626] dark:bg-[#171717] dark:hover:border-[#3ECF8E]/40"
                >
                  {isEditing ? (
                    <form
                      onSubmit={(e) => void handleSaveEdit(e, project.id)}
                      className="space-y-3"
                    >
                      <div>
                        <label
                          htmlFor={`edit-name-${project.id}`}
                          className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
                        >
                          Name
                        </label>
                        <input
                          id={`edit-name-${project.id}`}
                          type="text"
                          required
                          maxLength={120}
                          value={editName}
                          onChange={(e) => setEditName(e.target.value)}
                          className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                        />
                      </div>
                      <div>
                        <label
                          htmlFor={`edit-desc-${project.id}`}
                          className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
                        >
                          Description
                        </label>
                        <input
                          id={`edit-desc-${project.id}`}
                          type="text"
                          maxLength={2000}
                          value={editDescription}
                          onChange={(e) => setEditDescription(e.target.value)}
                          className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                        />
                      </div>
                      <div className="flex gap-2">
                        <button
                          type="submit"
                          disabled={isSaving}
                          className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
                        >
                          {isSaving ? "Saving…" : "Save"}
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingId(null)}
                          className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                        >
                          Cancel
                        </button>
                      </div>
                    </form>
                  ) : (
                    <div className="flex h-full flex-col justify-between gap-4">
                      <div>
                        <div className="flex items-start justify-between gap-2">
                          <h3 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                            {project.name}
                          </h3>
                          {isArchived ? (
                            <span className="rounded bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-900 dark:bg-amber-950/70 dark:text-amber-200">
                              Archived
                            </span>
                          ) : null}
                        </div>
                        <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
                          {project.description ?? "No description"}
                        </p>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#E4DFD3] pt-3 text-xs text-[#5E5A50] dark:border-[#262626] dark:text-[#898989]">
                        <span className="font-mono text-[11px]">
                          Updated {new Date(project.updated_at).toLocaleDateString()}
                        </span>
                        <div className="flex gap-2">
                          <Link
                            href={`/projects/${project.id}`}
                            className="rounded-md border border-[#3ECF8E]/35 bg-[#E6F4EC] px-2.5 py-1 font-medium text-[#006239] transition-colors hover:bg-[#D5ECDF] dark:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#006239]/25"
                          >
                            Open project
                          </Link>
                          <button
                            type="button"
                            onClick={() => startEditing(project)}
                            className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1 font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                          >
                            Edit
                          </button>
                          <button
                            type="button"
                            disabled={isSaving}
                            onClick={() => void handleToggleArchive(project)}
                            className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1 font-medium text-[#5E5A50] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                          >
                            {isArchived ? "Restore" : "Archive"}
                          </button>
                          <button
                            type="button"
                            disabled={isSaving || deletingProject}
                            onClick={() => {
                              setDeleteError(null);
                              setProjectToDelete(project);
                            }}
                            className="rounded-md border border-rose-200 bg-[#FCFBF8] px-2.5 py-1 font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50 dark:border-rose-900/60 dark:bg-[#171717] dark:text-rose-300 dark:hover:bg-rose-950/50"
                          >
                            Delete
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <ConfirmDialog
        open={Boolean(projectToDelete)}
        title="Delete this project?"
        message={
          projectToDelete
            ? `Are you sure you want to permanently delete ${projectToDelete.name}?`
            : ""
        }
        supportingText="This action cannot be undone. All datasets, experiments, and reports in this project will be permanently deleted."
        confirmLabel="Delete project"
        loadingLabel="Deleting..."
        destructive
        loading={deletingProject}
        errorMessage={deleteError}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => {
          if (!deletingProject) {
            setProjectToDelete(null);
            setDeleteError(null);
          }
        }}
      />
    </div>
  );
}
