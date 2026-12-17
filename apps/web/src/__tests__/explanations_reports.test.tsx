import type { User } from "@supabase/supabase-js";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AiExplanationCard } from "@/components/AiExplanationCard";
import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";
import { DatasetModelLabPanel } from "@/components/DatasetModelLabPanel";
import { ReportsWorkspace } from "@/components/ReportsWorkspace";
import type { ColumnSchemaItem } from "@/lib/api";

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

const COLUMNS: ColumnSchemaItem[] = [
  {
    name: "age",
    safe_name: "age",
    index: 0,
    inferred_type: "numeric",
    override_type: null,
    effective_type: "numeric",
    null_count: 0,
  },
  {
    name: "churn",
    safe_name: "churn",
    index: 1,
    inferred_type: "categorical",
    override_type: null,
    effective_type: "categorical",
    null_count: 0,
  },
];

function renderWithAuth(ui: React.ReactElement, overrides: Partial<AuthContextValue> = {}) {
  const value: AuthContextValue = {
    user: MOCK_USER,
    accessToken: "jwt-alice",
    loading: false,
    configured: true,
    signIn: vi.fn(),
    signUp: vi.fn(),
    signOut: vi.fn(),
    ...overrides,
  };
  return render(<AuthContext.Provider value={value}>{ui}</AuthContext.Provider>);
}

describe("Milestone 6 explanations, reports, and model export security", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders grounded AI-Assisted explanation with model, prompt version, and caveats", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          dataset_id: "ds-1",
          scope: "profile",
          experiment_id: null,
          is_ai_assisted: true,
          label: "AI-Assisted Explanation (Grounded in Computed Results)",
          model_name: "openai/gpt-oss-20b",
          prompt_version: "v1.0.0",
          narrative: "Dataset has 200 rows and 0.5% missingness.",
          key_points: ["No constant columns detected."],
          caveats: ["Correlation does not imply causation."],
          fallback_used: false,
          fallback_reason: null,
          grounded_summary: { raw_rows_included: false, dataset: { id: "ds-1" } },
          generated_at: "2026-12-05T10:00:00Z",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    renderWithAuth(
      <AiExplanationCard
        accessToken="jwt-alice"
        datasetId="ds-1"
        scope="profile"
        title="AI Profile Insights"
      />,
    );

    fireEvent.change(screen.getByPlaceholderText(/Optional question/i), {
      target: { value: "Are there quality issues?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Generate AI Explanation" }));

    await waitFor(() => {
      expect(screen.getByText("AI-Assisted")).toBeInTheDocument();
    });
    expect(screen.queryByText(/model:/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/prompt:/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Dataset has 200 rows and 0.5% missingness/i)).toBeInTheDocument();
    expect(screen.getByText(/No constant columns detected/i)).toBeInTheDocument();
    expect(screen.getByText(/"raw_rows_included": false/i)).toBeInTheDocument();
  });

  it("renders deterministic fallback cleanly when Groq AI is unavailable", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          dataset_id: "ds-1",
          scope: "eda",
          experiment_id: null,
          is_ai_assisted: false,
          label: "Deterministic Summary (AI Unavailable Fallback)",
          model_name: null,
          prompt_version: "v1.0.0",
          narrative: "Deterministic summary for churn.csv (200 rows, 4 columns).",
          key_points: ["Strongest linear correlation: age vs spend (r=0.61)."],
          caveats: ["Correlations do not establish causal relationships."],
          fallback_used: true,
          fallback_reason: "Groq API key is not configured on the server.",
          grounded_summary: { raw_rows_included: false },
          generated_at: "2026-12-05T10:00:00Z",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    renderWithAuth(
      <AiExplanationCard
        accessToken="jwt-alice"
        datasetId="ds-1"
        scope="eda"
        title="AI EDA Insights"
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Generate AI Explanation" }));

    await waitFor(() => {
      expect(screen.getByText("Deterministic Fallback")).toBeInTheDocument();
    });
    expect(screen.getByText(/Groq API key is not configured/i)).toBeInTheDocument();
    expect(screen.getByText(/Deterministic summary for churn\.csv/i)).toBeInTheDocument();
  });

  it("builds, previews inline, lists, downloads, and deletes PDF reports with simplified attribution", async () => {
    Object.defineProperty(URL, "createObjectURL", {
      value: vi.fn(() => "blob:mock-pdf-1"),
      configurable: true,
      writable: true,
    });
    const revokeSpy = vi.fn();
    Object.defineProperty(URL, "revokeObjectURL", {
      value: revokeSpy,
      configurable: true,
      writable: true,
    });

    const reportRecord = {
      id: "rep-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      experiment_id: "exp-1",
      owner_id: "11111111-1111-1111-1111-111111111111",
      title: "Churn Evaluation PDF",
      report_type: "full",
      sections_json: { ai_assisted_used: true },
      storage_path: "u/reports/rep-1/report.pdf",
      content_type: "application/pdf",
      file_size_bytes: 2048,
      include_ai_summary: true,
      ai_model: "openai/gpt-oss-20b",
      prompt_version: "v1.0.0",
      created_at: "2026-12-05T10:00:00Z",
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";
      if (url.endsWith("/api/v1/projects") && method === "GET") {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: "proj-1",
                owner_id: "u",
                name: "Churn Project",
                description: null,
                created_at: "2026-12-05T09:00:00Z",
                updated_at: "2026-12-05T09:00:00Z",
                archived_at: null,
              },
            ],
            limit: 50,
            offset: 0,
            count: 1,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/reports") && method === "GET") {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/projects/proj-1/datasets")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: "ds-1",
                project_id: "proj-1",
                owner_id: "u",
                name: "churn.csv",
                storage_path: "u/ds-1/churn.csv",
                file_type: "csv",
                file_size_bytes: 1024,
                row_count: 100,
                column_count: 4,
                schema_json: null,
                status: "ready",
                created_at: "2026-12-05T09:00:00Z",
              },
            ],
            limit: 50,
            offset: 0,
            count: 1,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/datasets/ds-1/experiments")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: "exp-1",
                project_id: "proj-1",
                dataset_id: "ds-1",
                owner_id: "u",
                name: "Baseline Run",
                task_type: "classification",
                target_column: "churn",
                status: "succeeded",
                config_json: {
                  task_type: "classification",
                  target_column: "churn",
                  models: ["logistic_regression"],
                  test_size: 0.2,
                  random_seed: 42,
                  stratify: true,
                  preprocessing: {},
                },
                metrics_json: null,
                best_model_name: "logistic_regression",
                artifact_path: null,
                created_at: "2026-12-05T09:00:00Z",
              },
            ],
            limit: 50,
            offset: 0,
            count: 1,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/projects/proj-1/reports") && method === "POST") {
        return new Response(JSON.stringify(reportRecord), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/reports/rep-1/preview")) {
        return new Response("%PDF-1.4\n%%EOF\n", {
          status: 200,
          headers: {
            "Content-Type": "application/pdf",
            "Content-Disposition": 'inline; filename="Churn_Evaluation_PDF.pdf"',
          },
        });
      }
      if (url.endsWith("/api/v1/reports/rep-1/download")) {
        return new Response("%PDF-1.4\n%%EOF\n", {
          status: 200,
          headers: { "Content-Type": "application/pdf" },
        });
      }
      if (url.endsWith("/api/v1/reports/rep-1") && method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });

    renderWithAuth(<ReportsWorkspace />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Generate PDF Report" })).toBeEnabled();
    });

    fireEvent.click(screen.getByRole("button", { name: "Generate PDF Report" }));

    await waitFor(() => {
      expect(screen.getByText("Churn Evaluation PDF")).toBeInTheDocument();
    });
    expect(screen.getByText("AI-Assisted")).toBeInTheDocument();
    expect(screen.queryByText(/openai\/gpt-oss-20b/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Groq AI/i)).not.toBeInTheDocument();

    // Preview opens integrated dialog via /preview without calling /download
    fireEvent.click(screen.getByRole("button", { name: "View PDF" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toBeInTheDocument();
    await waitFor(() => {
      const iframe = screen.getByTitle("PDF preview: Churn Evaluation PDF");
      expect(iframe).toHaveAttribute("src", "blob:mock-pdf-1");
    });
    expect(fetchSpy).toHaveBeenCalledWith(
      expect.stringContaining("/api/v1/reports/rep-1/preview"),
      expect.any(Object),
    );
    expect(fetchSpy).not.toHaveBeenCalledWith(
      expect.stringContaining("/api/v1/reports/rep-1/download"),
      expect.any(Object),
    );

    fireEvent.click(screen.getByRole("button", { name: "Close PDF preview" }));
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(revokeSpy).toHaveBeenCalledWith("blob:mock-pdf-1");

    // Download still works independently
    fireEvent.click(screen.getByRole("button", { name: "Download PDF" }));
    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        expect.stringContaining("/api/v1/reports/rep-1/download"),
        expect.any(Object),
      );
    });

    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    const confirmDialog = await screen.findByRole("dialog");
    expect(within(confirmDialog).getByText("Delete this report?")).toBeInTheDocument();
    expect(
      within(confirmDialog).getByText(
        "Are you sure you want to permanently delete Churn Evaluation PDF?",
      ),
    ).toBeInTheDocument();
    fireEvent.click(within(confirmDialog).getByRole("button", { name: "Delete Report" }));
    await waitFor(() => {
      expect(screen.queryByText("Churn Evaluation PDF")).not.toBeInTheDocument();
    });
  });

  it("requires confirmation before deleting reports and handles cancel, Escape, backdrop, loading, and retry", async () => {
    const reportsFixture = [
      {
        id: "rep-1",
        project_id: "proj-1",
        dataset_id: "ds-1",
        experiment_id: null,
        owner_id: MOCK_USER.id,
        title: "Q1 Churn Report",
        report_type: "full",
        sections_json: { ai_assisted_used: true },
        storage_path: "u/reports/rep-1/report.pdf",
        content_type: "application/pdf",
        file_size_bytes: 2048,
        include_ai_summary: true,
        ai_model: "openai/gpt-oss-20b",
        prompt_version: "v1.0.0",
        created_at: "2026-12-01T10:00:00Z",
      },
      {
        id: "rep-2",
        project_id: "proj-1",
        dataset_id: "ds-1",
        experiment_id: null,
        owner_id: MOCK_USER.id,
        title: "Q2 Revenue Report",
        report_type: "profile_eda",
        sections_json: { ai_assisted_used: false },
        storage_path: "u/reports/rep-2/report.pdf",
        content_type: "application/pdf",
        file_size_bytes: 1024,
        include_ai_summary: false,
        ai_model: null,
        prompt_version: null,
        created_at: "2026-12-02T10:00:00Z",
      },
    ];

    let deleteAttempts = 0;
    let resolveDeferredDelete: (() => void) | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";
      if (url.endsWith("/api/v1/projects") && method === "GET") {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/reports") && method === "GET") {
        return new Response(
          JSON.stringify({ items: reportsFixture, limit: 50, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/reports/rep-1") && method === "DELETE") {
        deleteAttempts += 1;
        if (deleteAttempts === 1) {
          return new Response(
            JSON.stringify({ code: "HTTP_500", message: "Storage delete failed" }),
            { status: 500, headers: { "Content-Type": "application/json" } },
          );
        }
        await new Promise<void>((resolve) => {
          resolveDeferredDelete = resolve;
        });
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });

    renderWithAuth(<ReportsWorkspace />);

    await waitFor(() => {
      expect(screen.getByText("Q1 Churn Report")).toBeInTheDocument();
      expect(screen.getByText("Q2 Revenue Report")).toBeInTheDocument();
    });

    // 1. Clicking Delete opens confirmation dialog with exact copy without calling DELETE
    const deleteButtons = screen.getAllByRole("button", { name: "Delete" });
    fireEvent.click(deleteButtons[0]!);

    let dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Delete this report?")).toBeInTheDocument();
    expect(
      within(dialog).getByText("Are you sure you want to permanently delete Q1 Churn Report?"),
    ).toBeInTheDocument();
    expect(
      within(dialog).getByText("This action cannot be undone. The generated PDF report will be deleted."),
    ).toBeInTheDocument();
    expect(deleteAttempts).toBe(0);

    // 2. Clicking Cancel closes dialog without deleting
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(deleteAttempts).toBe(0);
    expect(screen.getByText("Q1 Churn Report")).toBeInTheDocument();

    // 3. Pressing Escape closes dialog without deleting
    fireEvent.click(screen.getAllByRole("button", { name: "Delete" })[0]!);
    await screen.findByRole("dialog");
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(deleteAttempts).toBe(0);
    expect(screen.getByText("Q1 Churn Report")).toBeInTheDocument();

    // 4. Clicking outside backdrop closes dialog without deleting
    fireEvent.click(screen.getAllByRole("button", { name: "Delete" })[0]!);
    await screen.findByRole("dialog");
    fireEvent.click(screen.getByTestId("confirm-dialog-backdrop"));
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(deleteAttempts).toBe(0);
    expect(screen.getByText("Q1 Churn Report")).toBeInTheDocument();

    // 5. Failed deletion preserves report, keeps dialog open, shows error alert, allows retry
    fireEvent.click(screen.getAllByRole("button", { name: "Delete" })[0]!);
    dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete Report" }));

    await waitFor(() => {
      expect(within(dialog).getByRole("alert")).toHaveTextContent("Storage delete failed");
    });
    expect(deleteAttempts).toBe(1);
    expect(screen.getByText("Q1 Churn Report")).toBeInTheDocument();

    // 6. Retry shows disabled "Deleting..." state, ignores Escape/backdrop/extra clicks, then removes only Q1 report
    const retryConfirmBtn = within(dialog).getByRole("button", { name: "Delete Report" });
    fireEvent.click(retryConfirmBtn);
    fireEvent.click(retryConfirmBtn);

    await waitFor(() => {
      expect(within(dialog).getByRole("button", { name: "Deleting..." })).toBeDisabled();
    });
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(deleteAttempts).toBe(2);

    // Dismiss attempts during pending request are ignored
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.click(screen.getByTestId("confirm-dialog-backdrop"));
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    expect(resolveDeferredDelete).not.toBeNull();
    resolveDeferredDelete!();

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(screen.queryByText("Q1 Churn Report")).not.toBeInTheDocument();
    expect(screen.getByText("Q2 Revenue Report")).toBeInTheDocument();
    expect(screen.getByText("Report deleted.")).toBeInTheDocument();
  });

  it("supports switching between multiple existing reports and displays errors for missing PDFs", async () => {
    let urlCounter = 0;
    Object.defineProperty(URL, "createObjectURL", {
      value: vi.fn(() => {
        urlCounter += 1;
        return `blob:mock-pdf-${urlCounter}`;
      }),
      configurable: true,
      writable: true,
    });
    const revokeSpy = vi.fn();
    Object.defineProperty(URL, "revokeObjectURL", {
      value: revokeSpy,
      configurable: true,
      writable: true,
    });

    const existingReports = [
      {
        id: "rep-legacy-1",
        project_id: "proj-1",
        dataset_id: "ds-1",
        experiment_id: null,
        owner_id: MOCK_USER.id,
        title: "Q3 Legacy AI Report",
        report_type: "profile_eda",
        sections_json: { ai_assisted_used: true },
        storage_path: "u/reports/rep-legacy-1/report.pdf",
        content_type: "application/pdf",
        file_size_bytes: 1500,
        include_ai_summary: true,
        ai_model: "openai/gpt-oss-20b",
        prompt_version: "v1.0.0",
        created_at: "2026-12-01T10:00:00Z",
      },
      {
        id: "rep-broken-2",
        project_id: "proj-1",
        dataset_id: "ds-1",
        experiment_id: null,
        owner_id: MOCK_USER.id,
        title: "Corrupted Report",
        report_type: "full",
        sections_json: { ai_assisted_used: true },
        storage_path: "u/reports/rep-broken-2/report.pdf",
        content_type: "application/pdf",
        file_size_bytes: 512,
        include_ai_summary: true,
        ai_model: "legacy/provider-x",
        prompt_version: "v1.0.0",
        created_at: "2026-12-02T10:00:00Z",
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/v1/projects")) {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/reports")) {
        return new Response(
          JSON.stringify({ items: existingReports, limit: 50, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/reports/rep-legacy-1/preview")) {
        return new Response("%PDF-1.4\n%%EOF\n", {
          status: 200,
          headers: {
            "Content-Type": "application/pdf",
            "Content-Disposition": 'inline; filename="Q3_Legacy_AI_Report.pdf"',
          },
        });
      }
      if (url.endsWith("/api/v1/reports/rep-broken-2/preview")) {
        return new Response(
          JSON.stringify({
            code: "HTTP_422",
            message: "Stored report PDF is missing or corrupted.",
          }),
          { status: 422, headers: { "Content-Type": "application/json" } },
        );
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    renderWithAuth(<ReportsWorkspace />);

    await waitFor(() => {
      expect(screen.getByText("Q3 Legacy AI Report")).toBeInTheDocument();
    });
    expect(screen.getAllByText("AI-Assisted")).toHaveLength(2);
    expect(screen.queryByText(/openai\/gpt-oss-20b/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/legacy\/provider-x/i)).not.toBeInTheDocument();

    const viewButtons = screen.getAllByRole("button", { name: "View PDF" });
    fireEvent.click(viewButtons[0]!);
    await waitFor(() => {
      expect(screen.getByTitle("PDF preview: Q3 Legacy AI Report")).toHaveAttribute(
        "src",
        "blob:mock-pdf-1",
      );
    });

    // Close and open second (broken) report -> first report URL is revoked and error is shown
    fireEvent.click(screen.getByRole("button", { name: "Close PDF preview" }));
    expect(revokeSpy).toHaveBeenCalledWith("blob:mock-pdf-1");

    fireEvent.click(viewButtons[1]!);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Stored report PDF is missing or corrupted.",
      );
    });
    expect(screen.queryByTitle("PDF preview: Q3 Legacy AI Report")).not.toBeInTheDocument();
  });

  it("requires explicit security warning acknowledgement before downloading .joblib model artifact", async () => {
    Object.defineProperty(URL, "createObjectURL", {
      value: vi.fn(() => "blob:mock-joblib"),
      configurable: true,
      writable: true,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      value: vi.fn(),
      configurable: true,
      writable: true,
    });

    const completedExp = {
      id: "exp-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-1",
      owner_id: "u-1",
      name: "Classification (churn)",
      task_type: "classification",
      target_column: "churn",
      status: "succeeded",
      config_json: {
        task_type: "classification",
        target_column: "churn",
        models: ["dummy_classifier", "logistic_regression"],
        test_size: 0.2,
        random_seed: 42,
        stratify: true,
        preprocessing: {},
      },
      metrics_json: {
        task_type: "classification",
        target_column: "churn",
        primary_metric: "f1_weighted",
        best_model_name: "logistic_regression",
        best_model_display_name: "Logistic Regression",
        baseline_model_name: "dummy_classifier",
        split: {
          rows_before_cleaning: 20,
          rows_after_cleaning: 20,
          train_rows: 16,
          test_rows: 4,
          train_outliers_removed: 0,
          test_size: 0.2,
          random_seed: 42,
          stratified: true,
          fitted_on_train_only: true,
        },
        class_distribution: [],
        models: [
          {
            model_name: "logistic_regression",
            display_name: "Logistic Regression",
            is_baseline: false,
            metrics: { accuracy: 0.9, f1_weighted: 0.9 },
          },
        ],
        warnings: [],
        disclosure: "Held-out test evaluation.",
      },
      best_model_name: "logistic_regression",
      artifact_path: "u-1/experiments/exp-1/best_model.joblib",
      created_at: "2026-12-05T09:00:00Z",
    };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [completedExp], limit: 50, offset: 0, count: 1 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response("joblib-binary", {
          status: 200,
          headers: { "Content-Type": "application/octet-stream" },
        }),
      );

    renderWithAuth(
      <DatasetModelLabPanel datasetId="ds-1" accessToken="jwt-alice" columns={COLUMNS} />,
    );

    const downloadBtn = await screen.findByRole("button", { name: "Download Model (.joblib)" });
    expect(downloadBtn).toBeDisabled();

    const ackCheckbox = screen.getByLabelText(
      /I understand serialized Python models should only be loaded from trusted sources/i,
    );
    fireEvent.click(ackCheckbox);
    expect(downloadBtn).toBeEnabled();

    fireEvent.click(downloadBtn);
    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        expect.stringContaining("acknowledge_security_warning=true"),
        expect.any(Object),
      );
    });
  });

  it("supports report style presets, 500-char custom prompt counter, disabled state, and report style badges", async () => {
    let submittedBody: Record<string, unknown> | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";
      if (url.endsWith("/api/v1/projects") && method === "GET") {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: "proj-1",
                owner_id: "u",
                name: "Churn Project",
                description: null,
                created_at: "2026-12-05T09:00:00Z",
                updated_at: "2026-12-05T09:00:00Z",
                archived_at: null,
              },
            ],
            limit: 50,
            offset: 0,
            count: 1,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/reports") && method === "GET") {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/projects/proj-1/datasets")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: "ds-1",
                project_id: "proj-1",
                owner_id: "u",
                name: "churn.csv",
                storage_path: "u/ds-1/churn.csv",
                file_type: "csv",
                file_size_bytes: 1024,
                row_count: 100,
                column_count: 4,
                schema_json: null,
                status: "ready",
                created_at: "2026-12-05T09:00:00Z",
              },
            ],
            limit: 50,
            offset: 0,
            count: 1,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/datasets/ds-1/experiments")) {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/projects/proj-1/reports") && method === "POST") {
        submittedBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            id: "rep-styled-1",
            project_id: "proj-1",
            dataset_id: "ds-1",
            experiment_id: null,
            owner_id: MOCK_USER.id,
            title: "Technical Summary Report",
            report_type: "full",
            sections_json: {
              ai_assisted_used: true,
              report_style: submittedBody.report_style,
              has_custom_prompt: Boolean(submittedBody.custom_prompt),
              custom_prompt: submittedBody.custom_prompt,
            },
            storage_path: "u/reports/rep-styled-1/report.pdf",
            content_type: "application/pdf",
            file_size_bytes: 2400,
            include_ai_summary: true,
            ai_model: "openai/gpt-oss-20b",
            prompt_version: "v1.0.0",
            created_at: "2026-12-05T10:00:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        );
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });

    renderWithAuth(<ReportsWorkspace />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Generate PDF Report" })).toBeEnabled();
    });

    const styleGroup = screen.getByRole("group", { name: "Report style preset" });
    const executiveBtn = within(styleGroup).getByRole("button", { name: "Executive" });
    const technicalBtn = within(styleGroup).getByRole("button", { name: "Technical" });
    expect(executiveBtn).toHaveAttribute("aria-pressed", "true");
    expect(technicalBtn).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(technicalBtn);
    expect(technicalBtn).toHaveAttribute("aria-pressed", "true");

    const promptInput = screen.getByLabelText("Custom Instructions (optional)");
    expect(screen.getByText("0 / 500")).toBeInTheDocument();
    fireEvent.change(promptInput, { target: { value: "Focus on precision vs recall tradeoffs." } });
    expect(screen.getByText("39 / 500")).toBeInTheDocument();

    // Unchecking Include AI summary disables preset chips + prompt textarea and shows hint
    const aiCheckbox = screen.getByLabelText(/Include Grounded AI-Assisted Executive Summary/i);
    fireEvent.click(aiCheckbox);
    expect(technicalBtn).toBeDisabled();
    expect(promptInput).toBeDisabled();
    expect(
      screen.getByText(
        "Enable Grounded AI-Assisted Executive Summary above to apply custom style or prompt instructions.",
      ),
    ).toBeInTheDocument();

    // Re-check and submit
    fireEvent.click(aiCheckbox);
    expect(technicalBtn).toBeEnabled();
    expect(promptInput).toBeEnabled();

    fireEvent.click(screen.getByRole("button", { name: "Generate PDF Report" }));

    await waitFor(() => {
      expect(screen.getByText("Technical Summary Report")).toBeInTheDocument();
    });

    expect(submittedBody).toMatchObject({
      report_style: "technical",
      custom_prompt: "Focus on precision vs recall tradeoffs.",
    });

    const reportItem = screen.getByText("Technical Summary Report").closest("li");
    expect(reportItem).not.toBeNull();
    expect(within(reportItem!).getByText("Technical")).toBeInTheDocument();
    expect(within(reportItem!).getByText("Custom Prompt")).toBeInTheDocument();
  });
});
