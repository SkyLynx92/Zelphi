import type { User } from "@supabase/supabase-js";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";
import { PlaygroundWorkspace } from "@/components/PlaygroundWorkspace";
import type { ExperimentRecord, PreprocessingConfig } from "@/lib/api";

beforeAll(() => {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

let mockSearchParams = new URLSearchParams();

vi.mock("next/navigation", () => ({
  useSearchParams: () => mockSearchParams,
}));

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

const BASE_PREPROCESSING: PreprocessingConfig = {
  target_column: null,
  drop_columns: [],
  selected_features: null,
  drop_duplicates: true,
  missing_row_policy: "keep",
  numeric_imputation: "median",
  numeric_fill_value: 0,
  categorical_imputation: "most_frequent",
  categorical_fill_value: "missing",
  numeric_scaling: "standard",
  categorical_encoding: "onehot",
  outlier_method: "none",
  outlier_iqr_multiplier: 1.5,
  variance_threshold: null,
  test_size: 0.2,
  random_seed: 42,
};

const SUCCEEDED_EXPERIMENTS: ExperimentRecord[] = [
  {
    id: "exp-cls-1",
    project_id: "proj-1",
    dataset_id: "ds-1",
    preprocessing_config_id: null,
    job_id: "job-1",
    owner_id: MOCK_USER.id,
    name: "Churn Classifier",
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
      preprocessing: BASE_PREPROCESSING,
    },
    metrics_json: null,
    best_model_name: "logistic_regression",
    artifact_path: "u-1/experiments/exp-cls-1/best_model.joblib",
    error_code: null,
    error_message_safe: null,
    created_at: "2026-12-10T10:00:00Z",
    started_at: "2026-12-10T10:00:01Z",
    finished_at: "2026-12-10T10:00:05Z",
  },
  {
    id: "exp-reg-2",
    project_id: "proj-1",
    dataset_id: "ds-2",
    preprocessing_config_id: null,
    job_id: "job-2",
    owner_id: MOCK_USER.id,
    name: "Revenue Regressor",
    task_type: "regression",
    target_column: "revenue",
    status: "succeeded",
    config_json: {
      task_type: "regression",
      target_column: "revenue",
      models: ["ridge_regression"],
      test_size: 0.2,
      random_seed: 42,
      stratify: false,
      preprocessing: BASE_PREPROCESSING,
    },
    metrics_json: null,
    best_model_name: "ridge_regression",
    artifact_path: "u-1/experiments/exp-reg-2/best_model.joblib",
    error_code: null,
    error_message_safe: null,
    created_at: "2026-12-09T10:00:00Z",
    started_at: "2026-12-09T10:00:01Z",
    finished_at: "2026-12-09T10:00:05Z",
  },
];

function renderPlayground(overrides: Partial<AuthContextValue> = {}) {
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
  return render(
    <AuthContext.Provider value={value}>
      <PlaygroundWorkspace />
    </AuthContext.Provider>,
  );
}

describe("PlaygroundWorkspace", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    mockSearchParams = new URLSearchParams();
  });

  it("renders loading, auth gate, and empty state cleanly", async () => {
    const { unmount } = renderPlayground({ loading: true, user: null, accessToken: null });
    expect(screen.getByText(/Checking authentication status/i)).toBeInTheDocument();
    unmount();

    const { unmount: unmountUnauth } = renderPlayground({
      loading: false,
      user: null,
      accessToken: null,
    });
    expect(
      screen.getByRole("heading", { name: "Interactive Inference Playground" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Go to sign in/i })).toHaveAttribute("href", "/auth");
    unmountUnauth();

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ items: [], limit: 100, offset: 0, count: 0 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    renderPlayground();
    expect(
      await screen.findByText(/No trained models ready for inference yet/i),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Projects" })).toHaveAttribute("href", "/projects");
  });

  it("loads schema defaults, resets defaults, and runs classification prediction with probability bars", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/experiments?")) {
        return new Response(
          JSON.stringify({ items: SUCCEEDED_EXPERIMENTS, limit: 100, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/inference-schema")) {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-cls-1",
            experiment_name: "Churn Classifier",
            task_type: "classification",
            target_column: "churn",
            best_model_name: "logistic_regression",
            features: [
              { name: "tenure", kind: "numeric", default_value: 12.5, options: null },
              { name: "plan", kind: "categorical", default_value: "pro", options: ["free", "pro"] },
            ],
            classes: ["no", "yes"],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/predict") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-cls-1",
            task_type: "classification",
            target_column: "churn",
            best_model_name: "logistic_regression",
            predicted_value: "yes",
            probabilities: [
              { label: "yes", probability: 0.842 },
              { label: "no", probability: 0.158 },
            ],
            contributions: [
              {
                feature: "tenure",
                value: 24,
                baseline_value: 12.5,
                impact: 0.184,
                direction: "positive",
              },
              {
                feature: "plan",
                value: "pro",
                baseline_value: "free",
                impact: -0.052,
                direction: "negative",
              },
            ],
            warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected call" }), { status: 500 });
    });

    renderPlayground();

    const tenureInput = (await screen.findByLabelText(/tenure/i)) as HTMLInputElement;
    const planSelect = screen.getByLabelText(/plan/i) as HTMLSelectElement;
    expect(tenureInput.value).toBe("12.5");
    expect(planSelect.value).toBe("pro");
    expect(screen.getByText("Logistic Regression")).toBeInTheDocument();

    // Edit input then reset to defaults
    fireEvent.change(tenureInput, { target: { value: "36" } });
    expect(tenureInput.value).toBe("36");
    fireEvent.click(screen.getByRole("button", { name: "Reset to Defaults" }));
    expect(tenureInput.value).toBe("12.5");

    // Submit prediction
    fireEvent.change(tenureInput, { target: { value: "24" } });
    fireEvent.click(screen.getByRole("button", { name: "Run Prediction" }));

    const resultSection = screen.getByRole("region", { name: "Prediction result" });
    await waitFor(() => {
      expect(within(resultSection).getByText("84.2%")).toBeInTheDocument();
    });
    expect(within(resultSection).getByText("15.8%")).toBeInTheDocument();
    expect(within(resultSection).getByText("Class Probabilities")).toBeInTheDocument();
    expect(within(resultSection).getByText("Top Prediction Drivers")).toBeInTheDocument();
    expect(within(resultSection).getByText("+18.4%")).toBeInTheDocument();
    expect(within(resultSection).getByText("-5.2%")).toBeInTheDocument();
    expect(
      fetchSpy.mock.calls.some(([url]) =>
        String(url).endsWith("/api/v1/experiments/exp-cls-1/predict"),
      ),
    ).toBe(true);
  });

  it("pre-selects experiment from ?experimentId= and runs regression prediction", async () => {
    mockSearchParams = new URLSearchParams("experimentId=exp-reg-2");

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/experiments?")) {
        return new Response(
          JSON.stringify({ items: SUCCEEDED_EXPERIMENTS, limit: 100, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-reg-2/inference-schema")) {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-reg-2",
            experiment_name: "Revenue Regressor",
            task_type: "regression",
            target_column: "revenue",
            best_model_name: "ridge_regression",
            features: [{ name: "seats", kind: "numeric", default_value: 5, options: null }],
            classes: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-reg-2/predict") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-reg-2",
            task_type: "regression",
            target_column: "revenue",
            best_model_name: "ridge_regression",
            predicted_value: 4250.75,
            probabilities: null,
            contributions: [
              {
                feature: "seats",
                value: 12,
                baseline_value: 5,
                impact: 1250.25,
                direction: "positive",
              },
            ],
            warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected call" }), { status: 500 });
    });

    renderPlayground();

    const modelSelect = (await screen.findByLabelText("Trained Experiment")) as HTMLSelectElement;
    expect(modelSelect.value).toBe("exp-reg-2");

    await screen.findByLabelText(/seats/i);
    fireEvent.click(screen.getByRole("button", { name: "Run Prediction" }));

    const resultSection = screen.getByRole("region", { name: "Prediction result" });
    await waitFor(() => {
      expect(within(resultSection).getByText("4,250.75")).toBeInTheDocument();
    });
    expect(within(resultSection).queryByText("Class Probabilities")).not.toBeInTheDocument();
    expect(within(resultSection).getByText("Top Prediction Drivers")).toBeInTheDocument();
    expect(within(resultSection).getByText("+1250.25")).toBeInTheDocument();
  });

  it("supports Batch CSV mode, sample template download, validation, scoring, and error display", async () => {
    const createObjectUrlSpy = vi.fn(() => "blob:zelphi-batch-csv");
    const revokeObjectUrlSpy = vi.fn();
    Object.defineProperty(URL, "createObjectURL", {
      writable: true,
      value: createObjectUrlSpy,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      writable: true,
      value: revokeObjectUrlSpy,
    });
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/experiments?")) {
        return new Response(
          JSON.stringify({ items: SUCCEEDED_EXPERIMENTS, limit: 100, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/inference-schema")) {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-cls-1",
            experiment_name: "Churn Classifier",
            task_type: "classification",
            target_column: "churn",
            best_model_name: "logistic_regression",
            features: [
              { name: "tenure", kind: "numeric", default_value: 12.5, options: null },
              { name: "plan", kind: "categorical", default_value: "pro", options: ["free", "pro"] },
            ],
            classes: ["no", "yes"],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (
        url.endsWith("/api/v1/experiments/exp-cls-1/predict-batch") &&
        init?.method === "POST"
      ) {
        if (fetchSpy.mock.calls.filter(([u]) => String(u).includes("predict-batch")).length === 1) {
          return new Response("tenure,plan,predicted_churn,prediction_confidence\n24,pro,yes,0.91\n", {
            status: 200,
            headers: {
              "Content-Type": "text/csv; charset=utf-8",
              "Content-Disposition": 'attachment; filename="churn_predictions.csv"',
            },
          });
        }
        return new Response(
          JSON.stringify({ message: "Uploaded CSV does not contain any expected model feature columns." }),
          { status: 422, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/drift") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            message: "Source training dataset is no longer available for drift analysis.",
          }),
          { status: 404, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ message: "Unexpected call" }), { status: 500 });
    });

    renderPlayground();

    await screen.findByLabelText(/tenure/i);
    fireEvent.click(screen.getByRole("button", { name: "Batch CSV" }));
    expect(screen.getByRole("heading", { name: "Batch CSV Predictions" })).toBeInTheDocument();
    expect(screen.getByText(/Upload up to 5,000 rows/i)).toBeInTheDocument();
    expect(screen.getByText("No CSV file selected.")).toBeInTheDocument();

    // 1. Client-side sample template download
    fireEvent.click(screen.getByRole("button", { name: "Download Sample Input CSV" }));
    await screen.findByText('Downloaded sample template "churn_sample_input.csv".');
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(revokeObjectUrlSpy).toHaveBeenCalledWith("blob:zelphi-batch-csv");

    const fileInput = screen.getByLabelText("Upload CSV file for batch predictions");

    // 2. Reject non-CSV extension client-side
    const txtFile = new File(["tenure,plan\n24,pro\n"], "bad.txt", { type: "text/plain" });
    fireEvent.change(fileInput, { target: { files: [txtFile] } });
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Only .csv files are supported for batch predictions.",
    );

    // 3. Reject > 5 MB file client-side
    const bigFile = new File(["x"], "huge.csv", { type: "text/csv" });
    Object.defineProperty(bigFile, "size", { value: 6 * 1024 * 1024 });
    fireEvent.change(fileInput, { target: { files: [bigFile] } });
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Batch CSV exceeds the 5 MB upload limit.",
    );

    // 4. Upload valid CSV -> score & download
    const validCsv = new File(["tenure,plan\n24,pro\n"], "inputs.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [validCsv] } });
    expect(screen.getByText("inputs.csv")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Run Batch Predictions" }));
    const resultsPanel = await screen.findByRole("region", { name: "Batch prediction results" });
    expect(within(resultsPanel).getByText("Batch Prediction Results")).toBeInTheDocument();
    expect(within(resultsPanel).getByText(/1 row scored/i)).toBeInTheDocument();
    expect(within(resultsPanel).getByText("predicted_churn")).toBeInTheDocument();
    expect(within(resultsPanel).getByText("prediction_confidence")).toBeInTheDocument();
    expect(within(resultsPanel).getByText("0.91")).toBeInTheDocument();
    // No auto-download on completion (still 1 click from sample template download)
    expect(clickSpy).toHaveBeenCalledTimes(1);

    fireEvent.click(within(resultsPanel).getByRole("button", { name: "Download Predictions CSV" }));
    expect(clickSpy).toHaveBeenCalledTimes(2);
    expect(await screen.findByText('Downloaded "churn_predictions.csv".')).toBeInTheDocument();

    // Non-fatal drift fallback keeps prediction preview & download usable
    const driftSection = await screen.findByRole("region", { name: "Batch drift analysis" });
    expect(
      await within(driftSection).findByText("Drift check unavailable (scoring succeeded)"),
    ).toBeInTheDocument();
    expect(
      within(driftSection).getByRole("button", { name: "Retry Drift Check" }),
    ).toBeInTheDocument();

    // 5. Server validation error surfaces in role="alert"
    fireEvent.click(screen.getByRole("button", { name: "Run Batch Predictions" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Uploaded CSV does not contain any expected model feature columns.",
    );

    // 6. Toggle back to Single Row cleanly
    fireEvent.click(screen.getByRole("button", { name: "Single Row" }));
    expect(screen.getByRole("heading", { name: "Feature Inputs" })).toBeInTheDocument();
  });

  it("auto-triggers sequential batch drift analysis, renders health banner, prediction drift, and expandable feature distributions", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/experiments?")) {
        return new Response(
          JSON.stringify({ items: SUCCEEDED_EXPERIMENTS, limit: 100, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/inference-schema")) {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-cls-1",
            experiment_name: "Churn Classifier",
            task_type: "classification",
            target_column: "churn",
            best_model_name: "logistic_regression",
            features: [
              { name: "tenure", kind: "numeric", default_value: 12.5, options: null },
              { name: "plan", kind: "categorical", default_value: "pro", options: ["free", "pro"] },
            ],
            classes: ["no", "yes"],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (
        url.endsWith("/api/v1/experiments/exp-cls-1/predict-batch") &&
        init?.method === "POST"
      ) {
        return new Response(
          "tenure,plan,predicted_churn,prediction_confidence\n72,enterprise_vip,yes,0.94\n",
          {
            status: 200,
            headers: {
              "Content-Type": "text/csv; charset=utf-8",
              "Content-Disposition": 'attachment; filename="churn_predictions.csv"',
            },
          },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/drift") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-cls-1",
            dataset_id: "ds-1",
            task_type: "classification",
            target_column: "churn",
            overall_status: "significant",
            baseline_row_count: 200,
            batch_row_count: 5,
            baseline_sampled: false,
            features_evaluated: 2,
            drifted_features_count: 1,
            moderate_features_count: 1,
            unseen_category_features_count: 1,
            missing_spike_features_count: 0,
            prediction_drift: {
              task_type: "classification",
              target_column: "churn",
              psi: 0.34,
              status: "significant",
              ks_stat: null,
              ks_pvalue: null,
              baseline_mean: null,
              batch_mean: null,
              baseline_std: null,
              batch_std: null,
              unseen_count: 0,
              unseen_values: [],
              bins: [
                { label: "no", baseline_pct: 70, batch_pct: 20 },
                { label: "yes", baseline_pct: 30, batch_pct: 80 },
              ],
            },
            features: [
              {
                feature: "tenure",
                kind: "numeric",
                psi: 0.48,
                status: "significant",
                ks_stat: 0.72,
                ks_pvalue: 0.002,
                missing_rate_baseline: 0.0,
                missing_rate_batch: 0.0,
                missing_rate_delta: 0.0,
                baseline_mean: 12.5,
                batch_mean: 64.0,
                baseline_std: 4.0,
                batch_std: 8.5,
                unseen_count: 0,
                unseen_row_pct: 0.0,
                unseen_values: [],
                bins: [{ label: "10–20", baseline_pct: 50, batch_pct: 0 }],
              },
              {
                feature: "plan",
                kind: "categorical",
                psi: 0.19,
                status: "moderate",
                ks_stat: null,
                ks_pvalue: null,
                missing_rate_baseline: 0.0,
                missing_rate_batch: 0.0,
                missing_rate_delta: 0.0,
                baseline_mean: null,
                batch_mean: null,
                baseline_std: null,
                batch_std: null,
                unseen_count: 1,
                unseen_row_pct: 40.0,
                unseen_values: ["enterprise_vip"],
                bins: [{ label: "pro", baseline_pct: 60, batch_pct: 60 }],
              },
            ],
            warnings: ["Batch has fewer than 10 rows; drift scores may be noisy."],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ message: "Unexpected call" }), { status: 500 });
    });

    renderPlayground();

    await screen.findByLabelText(/tenure/i);
    fireEvent.click(screen.getByRole("button", { name: "Batch CSV" }));

    const fileInput = screen.getByLabelText("Upload CSV file for batch predictions");
    const csvFile = new File(["tenure,plan\n72,enterprise_vip\n"], "drift.csv", {
      type: "text/csv",
    });
    fireEvent.change(fileInput, { target: { files: [csvFile] } });
    fireEvent.click(screen.getByRole("button", { name: "Run Batch Predictions" }));

    const driftSection = await screen.findByRole("region", { name: "Batch drift analysis" });
    expect(
      await within(driftSection).findByText("Data Drift & Batch Observability"),
    ).toBeInTheDocument();
    expect(within(driftSection).getByText("Drifted Features")).toBeInTheDocument();
    expect(within(driftSection).getByText(/\/ 2 drifted features/i)).toBeInTheDocument();
    expect(
      within(driftSection).getByText("Batch has fewer than 10 rows; drift scores may be noisy."),
    ).toBeInTheDocument();
    expect(
      within(driftSection).getByText("Prediction Drift: Baseline Target vs. Batch Predictions"),
    ).toBeInTheDocument();

    // First ranked feature ("tenure") is expanded initially; click "plan" to inspect unseen category chip
    const planToggle = within(driftSection).getByRole("button", { name: /plan/i });
    fireEvent.click(planToggle);
    expect(planToggle).toHaveAttribute("aria-expanded", "true");
    expect(within(driftSection).getByText("Unseen batch categories:")).toBeInTheDocument();
    expect(within(driftSection).getByText("enterprise_vip")).toBeInTheDocument();
  });

  it("displays Chronological Forecast Mode banner for forecast experiments", async () => {
    const tsExperiment: ExperimentRecord = {
      ...SUCCEEDED_EXPERIMENTS[0]!,
      id: "exp-ts-banner",
      name: "Weekly Sales Forecast",
      task_type: "regression",
      target_column: "sales",
      config_json: {
        task_type: "regression",
        target_column: "sales",
        models: ["ridge_regression"],
        test_size: 0.2,
        random_seed: 42,
        stratify: false,
        split_strategy: "chronological",
        time_column: "order_date",
        forecast_horizon: 14,
        enable_lag_features: true,
        preprocessing: BASE_PREPROCESSING,
      },
      metrics_json: {
        task_type: "regression",
        target_column: "sales",
        primary_metric: "rmse",
        best_model_name: "ridge_regression",
        best_model_display_name: "Ridge Regression",
        baseline_model_name: "dummy_regressor",
        split: {
          split_strategy: "chronological",
          rows_before_cleaning: 40,
          rows_after_cleaning: 40,
          train_rows: 25,
          test_rows: 8,
          train_outliers_removed: 0,
          test_size: 0.2,
          random_seed: 42,
          stratified: false,
          fitted_on_train_only: true,
        },
        class_distribution: [],
        models: [],
        forecast: {
          time_column: "order_date",
          inferred_frequency: "daily",
          median_step_seconds: 86400,
          regularity_ratio: 1,
          has_duplicates: false,
          duplicate_count: 0,
          forecast_horizon: 14,
          enable_lag_features: true,
          lag_columns: ["ts_lag_1"],
          calendar_columns: ["ts_year"],
          exogenous_columns: [],
          exogenous_strategy: "pure_autoregressive_calendar",
          split_timestamp: "2026-02-01",
          forecast_start_timestamp: "2026-02-10",
          residual_std: 1.2,
          best_smape: 2.1,
          skill_vs_naive_pct: 35.0,
          naive_baseline: { rmse: 3.0, mae: 2.0, smape: 3.5 },
          train_tail: [],
          held_out: [],
          future: [],
        },
        warnings: [],
        disclosure: "Chronological evaluation.",
      },
      best_model_name: "ridge_regression",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/experiments?")) {
        return new Response(JSON.stringify({ items: [tsExperiment], limit: 100, offset: 0, count: 1 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/experiments/exp-ts-banner/inference-schema")) {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-ts-banner",
            experiment_name: "Weekly Sales Forecast",
            task_type: "regression",
            target_column: "sales",
            best_model_name: "ridge_regression",
            features: [{ name: "ts_lag_1", kind: "numeric", default_value: 215.5, options: null }],
            classes: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ message: "Unexpected" }), { status: 500 });
    });

    renderPlayground();
    expect(await screen.findByText("Chronological Forecast Mode")).toBeInTheDocument();
    expect(screen.getByText(/2026-02-10/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Model Lab Chart" })).toHaveAttribute(
      "href",
      "/datasets/ds-1",
    );
  });

  it("displays conformal single-row prediction set/interval and supports opt-in batch conformal CSV", async () => {
    const clsSchemaWithConformal = {
      experiment_id: "exp-cls-1",
      experiment_name: "Churn Classifier",
      task_type: "classification",
      target_column: "churn",
      best_model_name: "logistic_regression",
      features: [{ name: "tenure", kind: "numeric", default_value: 12.5, options: null }],
      classes: ["no", "yes"],
      conformal: {
        method: "split_conformal_lac",
        task_type: "classification",
        available: true,
        unavailable_reason: null,
        calibration_n: 25,
        non_exchangeable_warning: false,
        warning: null,
        levels: {
          "0.80": { level: 0.8, available: true, min_samples_required: 4, q_hat: 0.25, prob_threshold: 0.75 },
          "0.90": { level: 0.9, available: true, min_samples_required: 9, q_hat: 0.4, prob_threshold: 0.6 },
          "0.95": { level: 0.95, available: true, min_samples_required: 19, q_hat: 0.65, prob_threshold: 0.35 },
        },
      },
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/experiments?")) {
        return new Response(
          JSON.stringify({ items: SUCCEEDED_EXPERIMENTS, limit: 100, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/inference-schema")) {
        return new Response(JSON.stringify(clsSchemaWithConformal), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/predict") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-cls-1",
            task_type: "classification",
            target_column: "churn",
            best_model_name: "logistic_regression",
            predicted_value: "yes",
            probabilities: [
              { label: "yes", probability: 0.55 },
              { label: "no", probability: 0.45 },
            ],
            contributions: [],
            conformal: {
              confidence_level: 0.95,
              available: true,
              calibration_n: 25,
              non_exchangeable_warning: false,
              warning: null,
              prediction_set: ["yes", "no"],
              set_size: 2,
              is_singleton: false,
              needs_review: true,
              prob_threshold: 0.35,
            },
            warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (
        url.includes("/api/v1/experiments/exp-cls-1/predict-batch?include_conformal=true&confidence_level=0.8") &&
        init?.method === "POST"
      ) {
        return new Response(
          "tenure,predicted_churn,prediction_confidence,conformal_set,conformal_set_size,needs_review\n12.5,yes,0.55,no|yes,2,True\n",
          {
            status: 200,
            headers: {
              "Content-Type": "text/csv; charset=utf-8",
              "Content-Disposition": 'attachment; filename="churn_predictions.csv"',
            },
          },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/drift") && init?.method === "POST") {
        return new Response(JSON.stringify({ message: "Unavailable" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ message: "Unexpected" }), { status: 500 });
    });

    renderPlayground();

    const confGroup = await screen.findByRole("group", { name: "Single-row conformal confidence" });
    fireEvent.click(within(confGroup).getByRole("button", { name: "95%" }));
    fireEvent.click(screen.getByRole("button", { name: "Run Prediction" }));

    const resultSection = screen.getByRole("region", { name: "Prediction result" });
    await waitFor(() => {
      expect(within(resultSection).getByText("Conformal Prediction Set (95%)")).toBeInTheDocument();
    });
    expect(within(resultSection).getByText("Review Recommended (Ambiguous Set)")).toBeInTheDocument();

    const predictCall = fetchSpy.mock.calls.find(([url]) =>
      String(url).endsWith("/api/v1/experiments/exp-cls-1/predict"),
    );
    expect(JSON.parse(String(predictCall![1]?.body))).toEqual({
      inputs: { tenure: 12.5 },
      confidence_level: 0.95,
    });

    // Switch to Batch CSV and enable opt-in Conformal Uncertainty Columns
    fireEvent.click(screen.getByRole("button", { name: "Batch CSV" }));
    fireEvent.click(screen.getByLabelText("Include Conformal Uncertainty Columns"));
    fireEvent.change(screen.getByLabelText("Batch conformal confidence"), {
      target: { value: "0.8" },
    });

    const csvFile = new File(["tenure\n12.5\n"], "batch.csv", { type: "text/csv" });
    fireEvent.change(screen.getByLabelText("Upload CSV file for batch predictions"), {
      target: { files: [csvFile] },
    });
    fireEvent.click(screen.getByRole("button", { name: "Run Batch Predictions" }));

    const batchResults = await screen.findByRole("region", { name: "Batch prediction results" });
    expect(await within(batchResults).findByText("Flagged for Review: 1 / 1 previewed")).toBeInTheDocument();
    expect(within(batchResults).getByText("no|yes")).toBeInTheDocument();
  });

  it("displays auto-engineered derived features note across Single Row and Batch CSV modes", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/experiments?")) {
        return new Response(
          JSON.stringify({ items: SUCCEEDED_EXPERIMENTS, limit: 100, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-cls-1/inference-schema")) {
        return new Response(
          JSON.stringify({
            experiment_id: "exp-cls-1",
            experiment_name: "Churn Classifier",
            task_type: "classification",
            target_column: "churn",
            best_model_name: "logistic_regression",
            features: [{ name: "tenure", kind: "numeric", default_value: 12.5, options: null }],
            classes: ["no", "yes"],
            derived_features: [
              {
                name: "price_over_qty",
                op: "ratio",
                source_col: "price",
                secondary_col: "qty",
              },
              {
                name: "order_month",
                op: "date_month",
                source_col: "order_date",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ message: "Unexpected" }), { status: 500 });
    });

    renderPlayground();

    const derivedNote = await screen.findByRole("note", {
      name: "Auto-engineered derived features",
    });
    expect(within(derivedNote).getByText("Auto-Engineered (2)")).toBeInTheDocument();
    expect(within(derivedNote).getByText("price_over_qty, order_month")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Batch CSV" }));
    expect(
      screen.getByRole("note", { name: "Auto-engineered derived features" }),
    ).toBeInTheDocument();
  });
});
