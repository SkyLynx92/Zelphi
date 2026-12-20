import type { User } from "@supabase/supabase-js";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";
import { ExperimentsWorkspace } from "@/components/ExperimentsWorkspace";
import type { ExperimentRecord, PreprocessingConfig } from "@/lib/api";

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

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

const SAMPLE_PROJECTS = [
  {
    id: "proj-1",
    owner_id: MOCK_USER.id,
    name: "Customer Retention",
    description: "Churn analytics",
    created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-01T10:00:00Z",
    archived_at: null,
  },
  {
    id: "proj-2",
    owner_id: MOCK_USER.id,
    name: "Revenue Forecasting",
    description: "Pricing models",
    created_at: "2026-12-02T10:00:00Z",
    updated_at: "2026-12-02T10:00:00Z",
    archived_at: null,
  },
];

const SAMPLE_EXPERIMENTS: ExperimentRecord[] = [
  {
    id: "exp-1",
    project_id: "proj-1",
    dataset_id: "ds-1",
    preprocessing_config_id: null,
    job_id: "job-1",
    owner_id: MOCK_USER.id,
    name: "Churn RF Baseline",
    task_type: "classification",
    target_column: "churn",
    status: "succeeded",
    config_json: {
      task_type: "classification",
      target_column: "churn",
      models: ["dummy_classifier", "random_forest_classifier"],
      test_size: 0.2,
      random_seed: 42,
      stratify: true,
      cv_folds: 5,
      preprocessing: BASE_PREPROCESSING,
    },
    metrics_json: {
      task_type: "classification",
      target_column: "churn",
      primary_metric: "f1_weighted",
      cv_folds: 5,
      cv_metric: "f1_weighted",
      best_model_name: "random_forest_classifier",
      best_model_display_name: "Random Forest Classifier",
      baseline_model_name: "dummy_classifier",
      split: {
        rows_before_cleaning: 100,
        rows_after_cleaning: 100,
        train_rows: 80,
        test_rows: 20,
        train_outliers_removed: 0,
        test_size: 0.2,
        random_seed: 42,
        stratified: true,
        fitted_on_train_only: true,
      },
      class_distribution: [],
      models: [
        {
          model_name: "dummy_classifier",
          display_name: "Dummy Baseline",
          is_baseline: true,
          metrics: { f1_weighted: 0.5432 },
        },
        {
          model_name: "random_forest_classifier",
          display_name: "Random Forest Classifier",
          is_baseline: false,
          metrics: { f1_weighted: 0.8841 },
        },
      ],
      warnings: [],
      disclosure: "",
    },
    best_model_name: "random_forest_classifier",
    artifact_path: "u-1/experiments/exp-1/best_model.joblib",
    error_code: null,
    error_message_safe: null,
    created_at: "2026-12-09T12:00:00Z",
    started_at: "2026-12-09T12:00:01Z",
    finished_at: "2026-12-09T12:00:05Z",
  },
  {
    id: "exp-2",
    project_id: "proj-2",
    dataset_id: "ds-2",
    preprocessing_config_id: null,
    job_id: "job-2",
    owner_id: MOCK_USER.id,
    name: "Churn GB Cross-Project",
    task_type: "classification",
    target_column: "churn_flag",
    status: "succeeded",
    config_json: {
      task_type: "classification",
      target_column: "churn_flag",
      models: ["dummy_classifier", "hist_gradient_boosting_classifier"],
      test_size: 0.2,
      random_seed: 42,
      stratify: true,
      preprocessing: BASE_PREPROCESSING,
    },
    metrics_json: {
      task_type: "classification",
      target_column: "churn_flag",
      primary_metric: "f1_weighted",
      best_model_name: "hist_gradient_boosting_classifier",
      best_model_display_name: "HistGradientBoosting Classifier",
      baseline_model_name: "dummy_classifier",
      split: {
        rows_before_cleaning: 100,
        rows_after_cleaning: 100,
        train_rows: 80,
        test_rows: 20,
        train_outliers_removed: 0,
        test_size: 0.2,
        random_seed: 42,
        stratified: true,
        fitted_on_train_only: true,
      },
      class_distribution: [],
      models: [
        {
          model_name: "hist_gradient_boosting_classifier",
          display_name: "HistGradientBoosting Classifier",
          is_baseline: false,
          metrics: { f1_weighted: 0.9125 },
        },
      ],
      warnings: [],
      disclosure: "",
    },
    best_model_name: "hist_gradient_boosting_classifier",
    artifact_path: null,
    error_code: null,
    error_message_safe: null,
    created_at: "2026-12-08T12:00:00Z",
    started_at: "2026-12-08T12:00:01Z",
    finished_at: "2026-12-08T12:00:04Z",
  },
  {
    id: "exp-3",
    project_id: "proj-2",
    dataset_id: "ds-2",
    preprocessing_config_id: null,
    job_id: "job-3",
    owner_id: MOCK_USER.id,
    name: "Price Ridge Model",
    task_type: "regression",
    target_column: "price",
    status: "failed",
    config_json: {
      task_type: "regression",
      target_column: "price",
      models: ["ridge_regression"],
      test_size: 0.2,
      random_seed: 42,
      stratify: false,
      preprocessing: BASE_PREPROCESSING,
    },
    metrics_json: null,
    best_model_name: null,
    artifact_path: null,
    error_code: "INVALID_TARGET",
    error_message_safe: "Target column error",
    created_at: "2026-12-07T12:00:00Z",
    started_at: null,
    finished_at: null,
  },
];

function renderWorkspace(overrides: Partial<AuthContextValue> = {}) {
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
      <ExperimentsWorkspace />
    </AuthContext.Provider>,
  );
}

function mockBaseResponses() {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.includes("/api/v1/projects")) {
      return new Response(
        JSON.stringify({ items: SAMPLE_PROJECTS, limit: 50, offset: 0, count: 2 }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url.includes("/api/v1/experiments?")) {
      return new Response(
        JSON.stringify({ items: SAMPLE_EXPERIMENTS, limit: 100, offset: 0, count: 3 }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    return new Response(JSON.stringify({ detail: "Unexpected request" }), { status: 500 });
  });
}

describe("ExperimentsWorkspace", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders loading state and unauthenticated sign-in gate", () => {
    const { unmount } = renderWorkspace({ loading: true, user: null, accessToken: null });
    expect(screen.getByText(/Checking authentication status/i)).toBeInTheDocument();
    unmount();

    renderWorkspace({ loading: false, user: null, accessToken: null });
    expect(screen.getByRole("heading", { name: "Experiments Hub" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Go to sign in/i })).toHaveAttribute("href", "/auth");
  });

  it("renders summary stats, cross-project list, and supports search and API filters", async () => {
    const fetchSpy = mockBaseResponses();
    renderWorkspace();

    await screen.findByText("Churn RF Baseline");
    expect(screen.getByText("Churn GB Cross-Project")).toBeInTheDocument();
    expect(screen.getByText("Price Ridge Model")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Customer Retention" })).toHaveAttribute(
      "href",
      "/projects/proj-1",
    );
    expect(screen.getByText("Random Forest Classifier")).toBeInTheDocument();
    expect(screen.getByText("Hist Gradient Boosting Classifier")).toBeInTheDocument();
    expect(screen.getByText("0.8841")).toBeInTheDocument();
    expect(screen.getByText("0.9125")).toBeInTheDocument();

    // Non-succeeded experiment disables compare checkbox and CSV/JSON exports with tooltips
    const failedCheckbox = screen.getByLabelText("Compare Price Ridge Model");
    const failedCsv = screen.getByRole("button", {
      name: "Export CSV metrics for Price Ridge Model",
    });
    const failedJson = screen.getByRole("button", {
      name: "Export JSON metrics for Price Ridge Model",
    });
    expect(failedCheckbox).toBeDisabled();
    expect(failedCheckbox).toHaveAttribute(
      "title",
      "Only succeeded experiments can be compared",
    );
    expect(failedCsv).toBeDisabled();
    expect(failedCsv).toHaveAttribute("title", "Only succeeded experiments can be exported");
    expect(failedJson).toBeDisabled();
    expect(failedJson).toHaveAttribute("title", "Only succeeded experiments can be exported");

    const summary = screen.getByRole("region", { name: "Experiment summary" });
    expect(within(summary).getByText("Total Experiments")).toBeInTheDocument();
    expect(within(summary).getByText("3")).toBeInTheDocument();

    // Client-side search narrows rows by name/target/model
    fireEvent.change(screen.getByLabelText("Search"), { target: { value: "Ridge" } });
    expect(screen.queryByText("Churn RF Baseline")).not.toBeInTheDocument();
    expect(screen.getByText("Price Ridge Model")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Search"), { target: { value: "" } });

    // Server-side filter triggers GET /api/v1/experiments with query parameters
    fireEvent.change(screen.getByLabelText("Task type"), {
      target: { value: "classification" },
    });
    await waitFor(() => {
      expect(
        fetchSpy.mock.calls.some(([url]) => String(url).includes("task_type=classification")),
      ).toBe(true);
    });
  });

  it("compares two cross-project experiments side by side", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/projects")) {
        return new Response(
          JSON.stringify({ items: SAMPLE_PROJECTS, limit: 50, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/compare") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            task_type: "classification",
            primary_metric: "f1_weighted",
            items: [
              {
                experiment_id: "exp-1",
                name: "Churn RF Baseline",
                dataset_id: "ds-1",
                target_column: "churn",
                task_type: "classification",
                status: "succeeded",
                best_model_name: "random_forest_classifier",
                best_metrics: { f1_weighted: 0.8841 },
                baseline_model_name: "dummy_classifier",
                baseline_metrics: { f1_weighted: 0.5432 },
                config_summary: {
                  model_name: "random_forest_classifier",
                  cv_folds: 5,
                  numeric_scaling: "standard",
                  numeric_imputation: "median",
                  categorical_encoding: "onehot",
                  outlier_method: "none",
                },
                created_at: "2026-12-09T12:00:00Z",
              },
              {
                experiment_id: "exp-2",
                name: "Churn GB Cross-Project",
                dataset_id: "ds-2",
                target_column: "churn_flag",
                task_type: "classification",
                status: "succeeded",
                best_model_name: "hist_gradient_boosting_classifier",
                best_metrics: { f1_weighted: 0.9125 },
                baseline_model_name: "dummy_classifier",
                baseline_metrics: { f1_weighted: 0.51 },
                config_summary: {
                  model_name: "hist_gradient_boosting_classifier",
                  cv_folds: null,
                  numeric_scaling: "robust",
                  numeric_imputation: "median",
                  categorical_encoding: "onehot",
                  outlier_method: "none",
                },
                created_at: "2026-12-08T12:00:00Z",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/experiments")) {
        return new Response(
          JSON.stringify({ items: SAMPLE_EXPERIMENTS, limit: 100, offset: 0, count: 3 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected request" }), { status: 500 });
    });

    renderWorkspace();
    await screen.findByText("Churn RF Baseline");

    fireEvent.click(screen.getByLabelText("Compare Churn RF Baseline"));
    fireEvent.click(screen.getByLabelText("Compare Churn GB Cross-Project"));
    fireEvent.click(screen.getByRole("button", { name: "Compare Selected (2)" }));

    const compareRegion = await screen.findByRole("region", { name: "Experiment comparison" });
    expect(within(compareRegion).getByText("Cross-Project Comparison")).toBeInTheDocument();
    expect(within(compareRegion).getByText("0.5432")).toBeInTheDocument();
    expect(within(compareRegion).getByText("+0.0284 F1")).toBeInTheDocument();
    expect(within(compareRegion).getByText("Configuration Diff")).toBeInTheDocument();
    expect(within(compareRegion).getByText("robust")).toBeInTheDocument();
    expect(within(compareRegion).getByText("standard")).toBeInTheDocument();

    // Flipping Baseline Run updates signed delta to negative
    const baselineSelect = within(compareRegion).getByLabelText("Baseline run");
    fireEvent.change(baselineSelect, { target: { value: "exp-2" } });
    expect(within(compareRegion).getByText("-0.0284 F1")).toBeInTheDocument();
    expect(
      fetchSpy.mock.calls.some(([url]) => String(url).endsWith("/api/v1/experiments/compare")),
    ).toBe(true);
  });

  it("opens ConfirmDialog on Delete and removes experiment upon confirmation", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/projects")) {
        return new Response(
          JSON.stringify({ items: SAMPLE_PROJECTS, limit: 50, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/exp-1") && init?.method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      if (url.includes("/api/v1/experiments")) {
        return new Response(
          JSON.stringify({ items: SAMPLE_EXPERIMENTS, limit: 100, offset: 0, count: 3 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected request" }), { status: 500 });
    });

    renderWorkspace();
    await screen.findByText("Churn RF Baseline");

    // Cancel closes dialog without calling DELETE
    fireEvent.click(screen.getByRole("button", { name: "Delete Churn RF Baseline" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("Delete this experiment?")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.getByText("Churn RF Baseline")).toBeInTheDocument();

    // Confirm calls DELETE and removes row
    fireEvent.click(screen.getByRole("button", { name: "Delete Churn RF Baseline" }));
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Delete experiment" }));

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      expect(screen.queryByText("Churn RF Baseline")).not.toBeInTheDocument();
    });
    expect(
      fetchSpy.mock.calls.some(
        ([url, init]) => String(url).endsWith("/api/v1/experiments/exp-1") && init?.method === "DELETE",
      ),
    ).toBe(true);
  });

  it("auto-clears comparison error on selection change and allows manual dismissal", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/projects")) {
        return new Response(
          JSON.stringify({ items: SAMPLE_PROJECTS, limit: 50, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/compare") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            code: "VALIDATION_ERROR",
            message: "Cannot compare mixed task types.",
            request_id: "req-test-1",
          }),
          { status: 422, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/experiments")) {
        return new Response(
          JSON.stringify({ items: SAMPLE_EXPERIMENTS, limit: 100, offset: 0, count: 3 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected request" }), { status: 500 });
    });

    renderWorkspace();
    await screen.findByText("Churn RF Baseline");

    fireEvent.click(screen.getByLabelText("Compare Churn RF Baseline"));
    fireEvent.click(screen.getByLabelText("Compare Churn GB Cross-Project"));
    fireEvent.click(screen.getByRole("button", { name: "Compare Selected (2)" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Cannot compare mixed task types.");

    // Unchecking a selection auto-clears the comparison error banner
    fireEvent.click(screen.getByLabelText("Compare Churn GB Cross-Project"));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    // Trigger error again and verify manual × dismiss button clears it
    fireEvent.click(screen.getByLabelText("Compare Churn GB Cross-Project"));
    fireEvent.click(screen.getByRole("button", { name: "Compare Selected (2)" }));
    const secondAlert = await screen.findByRole("alert");
    fireEvent.click(within(secondAlert).getByRole("button", { name: "Dismiss error" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("displays CV fold badge on experiment rows when CV was enabled", async () => {
    mockBaseResponses();
    renderWorkspace();
    await screen.findByText("Churn RF Baseline");
    expect(screen.getByText("5-Fold CV")).toBeInTheDocument();
    expect(screen.queryByText("3-Fold CV")).not.toBeInTheDocument();
  });

  it("displays Forecast badge and chronological config diff rows in Experiments Hub", async () => {
    const forecastExp1: ExperimentRecord = {
      ...SAMPLE_EXPERIMENTS[0]!,
      id: "exp-ts-hub-1",
      name: "Sales 7d Forecast",
      task_type: "regression",
      target_column: "sales",
      config_json: {
        task_type: "regression",
        target_column: "sales",
        models: ["ridge_regression"],
        test_size: 0.2,
        random_seed: 42,
        stratify: false,
        cv_folds: 3,
        split_strategy: "chronological",
        time_column: "order_date",
        forecast_horizon: 7,
        enable_lag_features: true,
        preprocessing: BASE_PREPROCESSING,
      },
      metrics_json: {
        task_type: "regression",
        target_column: "sales",
        primary_metric: "rmse",
        cv_folds: 3,
        best_model_name: "ridge_regression",
        best_model_display_name: "Ridge Regression",
        baseline_model_name: "dummy_regressor",
        split: {
          split_strategy: "chronological",
          rows_before_cleaning: 50,
          rows_after_cleaning: 50,
          train_rows: 40,
          test_rows: 10,
          train_outliers_removed: 0,
          test_size: 0.2,
          random_seed: 42,
          stratified: false,
          fitted_on_train_only: true,
        },
        class_distribution: [],
        models: [
          {
            model_name: "ridge_regression",
            display_name: "Ridge Regression",
            is_baseline: false,
            metrics: { rmse: 1.5 },
          },
        ],
        warnings: [],
        disclosure: "Chronological tail split.",
      },
      best_model_name: "ridge_regression",
    };
    const regExp2: ExperimentRecord = {
      ...SAMPLE_EXPERIMENTS[2]!,
      id: "exp-reg-hub-2",
      name: "Sales Tabular Ridge",
      status: "succeeded",
      best_model_name: "ridge_regression",
      metrics_json: {
        ...forecastExp1.metrics_json!,
        cv_folds: null,
        models: [
          {
            model_name: "ridge_regression",
            display_name: "Ridge Regression",
            is_baseline: false,
            metrics: { rmse: 2.5 },
          },
        ],
      },
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/projects")) {
        return new Response(
          JSON.stringify({ items: SAMPLE_PROJECTS, limit: 50, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/experiments/compare") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            task_type: "regression",
            primary_metric: "rmse",
            items: [
              {
                experiment_id: "exp-ts-hub-1",
                name: "Sales 7d Forecast",
                dataset_id: "ds-1",
                target_column: "sales",
                task_type: "regression",
                status: "succeeded",
                best_model_name: "ridge_regression",
                best_metrics: { rmse: 1.5 },
                baseline_model_name: "dummy_regressor",
                baseline_metrics: { rmse: 3.0 },
                config_summary: {
                  model_name: "ridge_regression",
                  split_strategy: "chronological",
                  time_column: "order_date",
                  forecast_horizon: 7,
                  cv_folds: 3,
                },
                created_at: "2026-12-09T12:00:00Z",
              },
              {
                experiment_id: "exp-reg-hub-2",
                name: "Sales Tabular Ridge",
                dataset_id: "ds-2",
                target_column: "sales",
                task_type: "regression",
                status: "succeeded",
                best_model_name: "ridge_regression",
                best_metrics: { rmse: 2.5 },
                baseline_model_name: "dummy_regressor",
                baseline_metrics: { rmse: 3.0 },
                config_summary: {
                  model_name: "ridge_regression",
                  split_strategy: "random",
                  time_column: null,
                  forecast_horizon: null,
                  cv_folds: null,
                },
                created_at: "2026-12-08T12:00:00Z",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/experiments")) {
        return new Response(
          JSON.stringify({ items: [forecastExp1, regExp2], limit: 100, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected" }), { status: 500 });
    });

    renderWorkspace();
    await screen.findByText("Sales 7d Forecast");
    expect(screen.getByText("Forecast")).toBeInTheDocument();
    expect(screen.getByText("3-Fold CV")).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("Compare Sales 7d Forecast"));
    fireEvent.click(screen.getByLabelText("Compare Sales Tabular Ridge"));
    fireEvent.click(screen.getByRole("button", { name: "Compare Selected (2)" }));

    const compareRegion = await screen.findByRole("region", { name: "Experiment comparison" });
    expect(within(compareRegion).getByText("Split Strategy")).toBeInTheDocument();
    expect(within(compareRegion).getByText("Time Column")).toBeInTheDocument();
    expect(within(compareRegion).getByText("Forecast Horizon")).toBeInTheDocument();
    expect(within(compareRegion).getByText("order_date")).toBeInTheDocument();
    expect(within(compareRegion).getByText("7 steps")).toBeInTheDocument();
  });
});
