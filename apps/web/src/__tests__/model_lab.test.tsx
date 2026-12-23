import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { DatasetModelLabPanel } from "@/components/DatasetModelLabPanel";
import type { ColumnSchemaItem } from "@/lib/api";

beforeAll(() => {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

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

describe("DatasetModelLabPanel", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("inspects target, starts training experiment, and renders evaluation metrics", async () => {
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
            metrics: {
              accuracy: 0.9,
              precision_weighted: 0.9,
              recall_weighted: 0.9,
              f1_macro: 0.89,
              f1_weighted: 0.9,
              roc_auc: 0.95,
              roc_auc_note: "Binary ROC-AUC computed.",
              confusion_matrix: {
                labels: ["no", "yes"],
                matrix: [
                  [2, 0],
                  [0, 2],
                ],
              },
            },
          },
        ],
        warnings: [],
        feature_importances: [
          { feature: "age", importance: 1.42, normalized_importance: 0.72 },
          { feature: "city", importance: 0.55, normalized_importance: 0.28 },
        ],
        feature_importance_method: "coefficients",
        disclosure: "Evaluated strictly on held-out test rows.",
      },
      best_model_name: "logistic_regression",
      artifact_path: "u-1/experiments/exp-1/best_model.joblib",
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: null,
      finished_at: "2026-12-05T00:00:02Z",
    };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            target_column: "churn",
            inferred_target_type: "categorical",
            suggested_task: "classification",
            rationale: "Suggested classification because 'churn' is categorical with 2 classes.",
            row_count: 20,
            non_null_count: 20,
            null_count: 0,
            unique_count: 2,
            class_distribution: [],
            numeric_summary: null,
            imbalance_warning: null,
            leakage_warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ ...completedExp, status: "queued", metrics_json: null }), {
          status: 202,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ id: "job-1", progress: 100, status: "succeeded" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(completedExp), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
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
      );

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    await screen.findByText(/No training experiments yet/i);
    fireEvent.click(screen.getByRole("button", { name: "Inspect" }));
    await screen.findByText(/Suggested classification because 'churn'/i);

    fireEvent.click(screen.getByRole("button", { name: "Start Training" }));
    await waitFor(() => {
      expect(screen.getByText(/Evaluation: Classification \(churn\)/i)).toBeInTheDocument();
    });
    expect(screen.getByText("0.9500")).toBeInTheDocument();
    expect(screen.getByText("Top Feature Importances")).toBeInTheDocument();
    expect(screen.getByText("coefficients")).toBeInTheDocument();
    expect(screen.getByText("72.0%")).toBeInTheDocument();
    expect(screen.getByText("28.0%")).toBeInTheDocument();
    expect(screen.getByText(/Confusion Matrix/i)).toBeInTheDocument();
  });

  it("compares two historical experiments side by side", async () => {
    const expA = {
      id: "exp-a",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-a",
      owner_id: "u-1",
      name: "Run A",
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
      metrics_json: null,
      best_model_name: "logistic_regression",
      artifact_path: null,
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: null,
      finished_at: null,
    };
    const expB = { ...expA, id: "exp-b", name: "Run B", best_model_name: "random_forest_classifier" };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [expA, expB], limit: 50, offset: 0, count: 2 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            task_type: "classification",
            primary_metric: "f1_weighted",
            items: [
              {
                experiment_id: "exp-a",
                name: "Run A",
                dataset_id: "ds-1",
                target_column: "churn",
                task_type: "classification",
                status: "succeeded",
                best_model_name: "logistic_regression",
                best_metrics: { f1_weighted: 0.85 },
                baseline_model_name: "dummy_classifier",
                baseline_metrics: { f1_weighted: 0.5 },
                created_at: "2026-12-05T00:00:00Z",
              },
              {
                experiment_id: "exp-b",
                name: "Run B",
                dataset_id: "ds-1",
                target_column: "churn",
                task_type: "classification",
                status: "succeeded",
                best_model_name: "random_forest_classifier",
                best_metrics: { f1_weighted: 0.92 },
                baseline_model_name: "dummy_classifier",
                baseline_metrics: { f1_weighted: 0.5 },
                created_at: "2026-12-05T00:00:00Z",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    await screen.findByText("Run A");
    const checkboxes = screen.getAllByRole("checkbox");
    fireEvent.click(checkboxes[checkboxes.length - 2]!);
    fireEvent.click(checkboxes[checkboxes.length - 1]!);

    fireEvent.click(screen.getByRole("button", { name: /Compare Selected \(2\)/i }));
    await screen.findByText("0.9200");
    expect(screen.getByText("0.8500")).toBeInTheDocument();
  });

  it("opens ConfirmDialog on experiment Delete and calls delete only after confirmation", async () => {
    const expA = {
      id: "exp-del-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-a",
      owner_id: "user-a",
      name: "Run To Delete",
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
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: "2026-12-05T00:00:01Z",
      finished_at: "2026-12-05T00:00:02Z",
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/preprocessing")) {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/experiments/exp-del-1") && init?.method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      if (url.includes("/api/v1/datasets/ds-1/experiments")) {
        const deleted = fetchSpy.mock.calls.some(
          ([u, i]) => String(u).endsWith("/api/v1/experiments/exp-del-1") && i?.method === "DELETE",
        );
        return new Response(
          JSON.stringify({
            items: deleted ? [] : [expA],
            limit: 50,
            offset: 0,
            count: deleted ? 0 : 1,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected request" }), { status: 500 });
    });

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    await screen.findByText("Run To Delete");

    // Clicking Delete opens ConfirmDialog; Cancel avoids calling DELETE
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("Delete this experiment?")).toBeInTheDocument();
    expect(within(dialog).getByText(/Run To Delete/i)).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(
      fetchSpy.mock.calls.some(([, i]) => i?.method === "DELETE"),
    ).toBe(false);

    // Confirming calls DELETE and refreshes list
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    fireEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", { name: "Delete experiment" }),
    );
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      expect(screen.queryByText("Run To Delete")).not.toBeInTheDocument();
    });
    expect(
      fetchSpy.mock.calls.some(
        ([u, i]) => String(u).endsWith("/api/v1/experiments/exp-del-1") && i?.method === "DELETE",
      ),
    ).toBe(true);
  });

  it("renders status-specific detail cards and Refresh Status when clicking View", async () => {
    const runningExp = {
      id: "exp-run-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-run",
      owner_id: "user-a",
      name: "In Progress Run",
      task_type: "classification",
      target_column: "churn",
      status: "running",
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
      best_model_name: null,
      artifact_path: null,
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: "2026-12-05T00:00:01Z",
      finished_at: null,
    };

    const failedExp = {
      ...runningExp,
      id: "exp-fail-2",
      name: "Failed Run",
      status: "failed",
      error_code: "WORKER_INTERRUPTED",
      error_message_safe:
        "Training was interrupted or timed out before completion. Please run the experiment again.",
    };

    const succeededExp = {
      ...runningExp,
      id: "exp-ok-3",
      name: "Completed Run",
      status: "succeeded",
      best_model_name: "logistic_regression",
      artifact_path: "user-a/experiments/exp-ok-3/best_model.joblib",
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
            metrics: {
              accuracy: 0.9,
              precision_weighted: 0.9,
              recall_weighted: 0.9,
              f1_macro: 0.89,
              f1_weighted: 0.9,
              roc_auc: 0.95,
            },
          },
        ],
        warnings: [],
        disclosure: "Held-out evaluation complete.",
      },
    };

    const refreshedRunningExp = {
      ...runningExp,
      status: "failed",
      error_code: "WORKER_INTERRUPTED",
      error_message_safe: "Refreshed failure notice.",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/preprocessing")) {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/experiments/exp-run-1")) {
        return new Response(JSON.stringify(refreshedRunningExp), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/datasets/ds-1/experiments")) {
        return new Response(
          JSON.stringify({
            items: [runningExp, failedExp, succeededExp],
            limit: 50,
            offset: 0,
            count: 3,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected request" }), { status: 500 });
    });

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    await screen.findByText("In Progress Run");
    const viewButtons = screen.getAllByRole("button", { name: "View" });

    // Clicking View on failed experiment shows failure details card
    fireEvent.click(viewButtons[1]!);
    expect(await screen.findByText("Experiment failed: Failed Run")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(
      /Training was interrupted or timed out before completion/i,
    );

    // Clicking View on succeeded experiment shows evaluation metrics + Try in Playground
    fireEvent.click(viewButtons[2]!);
    expect(await screen.findByText("Evaluation: Completed Run")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Try in Playground" })).toHaveAttribute(
      "href",
      "/playground?experimentId=exp-ok-3",
    );

    // Clicking View on running experiment shows progress card and Refresh Status updates it
    fireEvent.click(viewButtons[0]!);
    expect(await screen.findByText("Experiment in progress: In Progress Run")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Refresh Status" }));
    expect(await screen.findByText("Experiment failed: In Progress Run")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Refreshed failure notice.");
  });

  it("renders Extra Trees, SGD, and ElasticNet options unchecked by default", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    const extraTreesCls = (await screen.findByLabelText("Extra Trees Classifier")) as HTMLInputElement;
    const sgdCls = screen.getByLabelText("SGD Classifier") as HTMLInputElement;
    const logisticCls = screen.getByLabelText("Logistic Regression") as HTMLInputElement;
    expect(extraTreesCls.checked).toBe(false);
    expect(sgdCls.checked).toBe(false);
    expect(logisticCls.checked).toBe(true);

    fireEvent.change(screen.getByLabelText("Task Type (Confirm)"), {
      target: { value: "regression" },
    });

    const extraTreesReg = screen.getByLabelText("Extra Trees Regressor") as HTMLInputElement;
    const elasticNet = screen.getByLabelText("ElasticNet Regression") as HTMLInputElement;
    const ridgeReg = screen.getByLabelText("Ridge Regression") as HTMLInputElement;
    expect(extraTreesReg.checked).toBe(false);
    expect(elasticNet.checked).toBe(false);
    expect(ridgeReg.checked).toBe(true);
  });

  it("submits cv_folds=3 and renders conditional CV columns and badges for classification and regression", async () => {
    const cvClassificationExp = {
      id: "exp-cv-cls",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-cv-1",
      owner_id: "u-1",
      name: "CV Classification Run",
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
        cv_folds: 3,
        preprocessing: {},
      },
      metrics_json: {
        task_type: "classification",
        target_column: "churn",
        primary_metric: "f1_weighted",
        cv_folds: 3,
        cv_metric: "f1_weighted",
        best_model_name: "logistic_regression",
        best_model_display_name: "Logistic Regression",
        baseline_model_name: "dummy_classifier",
        split: {
          rows_before_cleaning: 30,
          rows_after_cleaning: 30,
          train_rows: 24,
          test_rows: 6,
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
            cv_mean: 0.872,
            cv_std: 0.0145,
            metrics: {
              accuracy: 0.88,
              precision_weighted: 0.88,
              recall_weighted: 0.88,
              f1_macro: 0.87,
              f1_weighted: 0.88,
              roc_auc: 0.91,
            },
          },
        ],
        warnings: [],
        disclosure: "Evaluated strictly on held-out test rows.",
      },
      best_model_name: "logistic_regression",
      artifact_path: "u-1/experiments/exp-cv-cls/best_model.joblib",
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-10T00:00:00Z",
      started_at: null,
      finished_at: "2026-12-10T00:00:02Z",
    };

    const cvRegressionExp = {
      ...cvClassificationExp,
      id: "exp-cv-reg",
      name: "CV Regression Run",
      task_type: "regression",
      target_column: "age",
      config_json: {
        ...cvClassificationExp.config_json,
        task_type: "regression",
        target_column: "age",
        models: ["dummy_regressor", "ridge_regression"],
        cv_folds: 5,
      },
      metrics_json: {
        ...cvClassificationExp.metrics_json,
        task_type: "regression",
        target_column: "age",
        primary_metric: "rmse",
        cv_folds: 5,
        cv_metric: "rmse",
        best_model_name: "ridge_regression",
        best_model_display_name: "Ridge Regression",
        baseline_model_name: "dummy_regressor",
        models: [
          {
            model_name: "ridge_regression",
            display_name: "Ridge Regression",
            is_baseline: false,
            cv_mean: 1.2345,
            cv_std: 0.1111,
            metrics: { rmse: 1.2, mae: 0.9, mse: 1.44, r2: 0.85 },
          },
          {
            model_name: "dummy_regressor",
            display_name: "Dummy Baseline (Mean)",
            is_baseline: true,
            cv_mean: null,
            cv_std: null,
            metrics: { rmse: 3.1, mae: 2.4, mse: 9.61, r2: 0.0 },
          },
        ],
      },
      best_model_name: "ridge_regression",
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/preprocessing")) {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/datasets/ds-1/experiments") && init?.method === "POST") {
        return new Response(JSON.stringify(cvClassificationExp), {
          status: 202,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/datasets/ds-1/experiments")) {
        return new Response(
          JSON.stringify({
            items: [cvClassificationExp, cvRegressionExp],
            limit: 50,
            offset: 0,
            count: 2,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ detail: "Unexpected request" }), { status: 500 });
    });

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    const cvSelect = (await screen.findByLabelText("Cross-Validation")) as HTMLSelectElement;
    expect(cvSelect.value).toBe("");

    fireEvent.change(cvSelect, { target: { value: "3" } });
    expect(cvSelect.value).toBe("3");

    // Classification table shows CV F1 column and 3-Fold CV header badge
    expect(screen.getByText("CV F1 (Mean ± Std)")).toBeInTheDocument();
    expect(screen.getByText("0.8720 ± 0.0145")).toBeInTheDocument();
    expect(screen.getAllByText("3-Fold CV").length).toBeGreaterThanOrEqual(1);

    fireEvent.click(screen.getByRole("button", { name: "Start Training" }));

    await waitFor(() => {
      const postCall = fetchSpy.mock.calls.find(
        ([url, init]) =>
          String(url).endsWith("/api/v1/datasets/ds-1/experiments") && init?.method === "POST",
      );
      expect(postCall).toBeDefined();
      const parsedBody = JSON.parse(String(postCall![1]?.body)) as { cv_folds?: number | null };
      expect(parsedBody.cv_folds).toBe(3);
    });

    // Switch to regression run with 5-Fold CV -> shows CV RMSE column and fallback "—"
    const viewButtons = screen.getAllByRole("button", { name: "View" });
    fireEvent.click(viewButtons[1]!);
    expect(await screen.findByText("CV RMSE (Mean ± Std)")).toBeInTheDocument();
    expect(screen.getByText("1.2345 ± 0.1111")).toBeInTheDocument();
    expect(screen.getByText("5-Fold CV", { selector: "span" })).toBeInTheDocument();
    expect(screen.getAllByText("—").length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByText(/Retrain an experiment to unlock deep diagnostics/i),
    ).toBeInTheDocument();
  });

  it("renders binary threshold & cost-matrix optimizer, calibration curve, and top held-out errors", async () => {
    const diagExperiment = {
      id: "exp-diag-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-diag-1",
      owner_id: "u-1",
      name: "Diagnostics Classifier",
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
      metrics_json: {
        task_type: "classification",
        target_column: "churn",
        primary_metric: "f1_weighted",
        best_model_name: "logistic_regression",
        best_model_display_name: "Logistic Regression",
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
        class_distribution: [
          { label: "no", count: 60, ratio: 0.6 },
          { label: "yes", count: 40, ratio: 0.4 },
        ],
        models: [
          {
            model_name: "logistic_regression",
            display_name: "Logistic Regression",
            is_baseline: false,
            metrics: {
              accuracy: 0.85,
              precision_weighted: 0.85,
              recall_weighted: 0.85,
              f1_macro: 0.84,
              f1_weighted: 0.85,
              roc_auc: 0.91,
              confusion_matrix: {
                labels: ["no", "yes"],
                matrix: [
                  [10, 2],
                  [1, 7],
                ],
              },
            },
          },
        ],
        threshold_curve: {
          positive_label: "yes",
          negative_label: "no",
          optimal_f1_threshold: 0.5,
          points: [
            {
              threshold: 0.2,
              tp: 8,
              fp: 4,
              tn: 8,
              fn: 0,
              precision: 0.6667,
              recall: 1.0,
              f1: 0.8,
              positive_rate: 0.6,
            },
            {
              threshold: 0.5,
              tp: 7,
              fp: 2,
              tn: 10,
              fn: 1,
              precision: 0.7778,
              recall: 0.875,
              f1: 0.8235,
              positive_rate: 0.45,
            },
            {
              threshold: 0.8,
              tp: 4,
              fp: 0,
              tn: 12,
              fn: 4,
              precision: 1.0,
              recall: 0.5,
              f1: 0.6667,
              positive_rate: 0.2,
            },
          ],
        },
        calibration: {
          brier_score: 0.1142,
          n_bins: 3,
          strategy: "quantile",
          bins: [
            { mean_predicted: 0.15, fraction_positive: 0.1 },
            { mean_predicted: 0.52, fraction_positive: 0.5 },
            { mean_predicted: 0.86, fraction_positive: 0.9 },
          ],
        },
        top_errors: [
          {
            row_index: 42,
            actual: "no",
            predicted: "yes",
            confidence: 0.88,
            features: { age: 58, plan: "free" },
          },
        ],
        warnings: [],
        disclosure: "Evaluated strictly on held-out test rows.",
      },
      best_model_name: "logistic_regression",
      artifact_path: "u-1/experiments/exp-diag-1/best_model.joblib",
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: null,
      finished_at: "2026-12-05T00:00:02Z",
    };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [diagExperiment], limit: 50, offset: 0, count: 1 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    expect(
      await screen.findByText("Binary Threshold & Cost-Matrix Optimizer"),
    ).toBeInTheDocument();
    expect(screen.getByText(/Brier Score: 0\.1142/)).toBeInTheDocument();
    expect(screen.getByText("Top Held-Out Misclassifications")).toBeInTheDocument();
    expect(screen.getByText("88.0%")).toBeInTheDocument();
    expect(screen.getByText("42")).toBeInTheDocument();

    // Default costs: FP=1, FN=5 -> threshold 0.2 has FP*1 + FN*5 = 4 (vs 7 at 0.50, 20 at 0.80)
    expect(screen.getByText(/Min-Cost Threshold: 0\.20 \(Cost 4\)/)).toBeInTheDocument();

    // Raise FP cost to 10 -> threshold 0.80 (FP=0, FN=4 -> cost 20 vs 40 at 0.20, 25 at 0.50) becomes optimal
    const fpInput = screen.getByLabelText("False Positive Cost");
    fireEvent.change(fpInput, { target: { value: "10" } });
    expect(screen.getByText(/Min-Cost Threshold: 0\.80 \(Cost 20\)/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Apply Optimal" }));
    const slider = screen.getByLabelText("Decision threshold") as HTMLInputElement;
    expect(slider.value).toBe("0.8");
  });

  it("supports chronological forecasting mode toggle, forecast timeline, naive skill, and CSV download", async () => {
    const forecastExp = {
      id: "exp-ts-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-ts-1",
      owner_id: "u-1",
      name: "Daily Sales Forecast",
      task_type: "regression",
      target_column: "sales",
      status: "succeeded",
      config_json: {
        task_type: "regression",
        target_column: "sales",
        models: ["dummy_regressor", "ridge_regression"],
        test_size: 0.2,
        random_seed: 42,
        stratify: false,
        cv_folds: 3,
        split_strategy: "chronological",
        time_column: "order_date",
        forecast_horizon: 7,
        enable_lag_features: true,
        preprocessing: {},
      },
      metrics_json: {
        task_type: "regression",
        target_column: "sales",
        primary_metric: "rmse",
        cv_folds: 3,
        cv_metric: "rmse",
        best_model_name: "ridge_regression",
        best_model_display_name: "Ridge Regression",
        baseline_model_name: "dummy_regressor",
        split: {
          split_strategy: "chronological",
          rows_before_cleaning: 60,
          rows_after_cleaning: 60,
          train_rows: 34,
          test_rows: 12,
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
            cv_mean: 2.1,
            cv_std: 0.3,
            metrics: {
              rmse: 1.85,
              mae: 1.42,
              mse: 3.42,
              r2: 0.981,
              smape: 1.12,
              skill_vs_naive_pct: 42.5,
            },
          },
        ],
        forecast: {
          time_column: "order_date",
          inferred_frequency: "daily",
          median_step_seconds: 86400,
          regularity_ratio: 1,
          has_duplicates: false,
          duplicate_count: 0,
          forecast_horizon: 7,
          enable_lag_features: true,
          lag_columns: ["ts_lag_1"],
          calendar_columns: ["ts_year"],
          exogenous_columns: [],
          exogenous_strategy: "pure_autoregressive_calendar",
          split_timestamp: "2026-02-15",
          forecast_start_timestamp: "2026-02-27",
          residual_std: 1.5,
          best_smape: 1.12,
          skill_vs_naive_pct: 42.5,
          naive_baseline: { rmse: 3.22, mae: 2.5, smape: 2.4 },
          train_tail: [{ timestamp: "2026-02-14", actual: 180.0 }],
          held_out: [{ timestamp: "2026-02-15", actual: 182.5, predicted: 182.1, naive: 180.0 }],
          future: [
            {
              step: 1,
              timestamp: "2026-02-27",
              forecast: 205.4,
              lower_95: 202.46,
              upper_95: 208.34,
            },
          ],
        },
        warnings: [],
        disclosure: "Chronological tail split disclosure.",
      },
      best_model_name: "ridge_regression",
      artifact_path: "u-1/experiments/exp-ts-1/best_model.joblib",
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: null,
      finished_at: "2026-12-05T00:00:02Z",
    };

    const tsColumns: ColumnSchemaItem[] = [
      {
        name: "order_date",
        safe_name: "order_date",
        index: 0,
        inferred_type: "categorical",
        override_type: null,
        effective_type: "categorical",
        null_count: 0,
      },
      {
        name: "sales",
        safe_name: "sales",
        index: 1,
        inferred_type: "numeric",
        override_type: null,
        effective_type: "numeric",
        null_count: 0,
      },
    ];

    const createObjectUrlSpy = vi.fn(() => "blob:mock-forecast");
    const revokeObjectUrlSpy = vi.fn();
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: createObjectUrlSpy,
      revokeObjectURL: revokeObjectUrlSpy,
    });
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {});

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            target_column: "sales",
            inferred_target_type: "numeric",
            suggested_task: "regression",
            rationale: "Suggested regression for sales.",
            row_count: 60,
            non_null_count: 60,
            null_count: 0,
            unique_count: 60,
            class_distribution: [],
            numeric_summary: { min: 100, max: 210, mean: 155, median: 155, std: 30 },
            imbalance_warning: null,
            leakage_warnings: [],
            recommended_time_column: "order_date",
            time_candidates: [
              {
                column: "order_date",
                valid_ratio: 1,
                unique_timestamps: 60,
                min_timestamp: "2026-01-01T00:00:00+00:00",
                max_timestamp: "2026-03-01T00:00:00+00:00",
                inferred_frequency: "daily",
                median_step_seconds: 86400,
                regularity_ratio: 1,
                has_duplicates: false,
                duplicate_count: 0,
                panel_warning: null,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ ...forecastExp, status: "queued" }), {
          status: 202,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "job-ts-1",
            dataset_id: "ds-1",
            owner_id: "u-1",
            job_type: "train",
            status: "succeeded",
            progress: 100,
            error_code: null,
            error_message_safe: null,
            created_at: "2026-12-05T00:00:00Z",
            started_at: null,
            finished_at: "2026-12-05T00:00:02Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(forecastExp), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [forecastExp], limit: 50, offset: 0, count: 1 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={tsColumns}
      />,
    );

    const tsToggleBtn = screen.getByRole("button", { name: "Time-Series Forecast" });
    expect(tsToggleBtn).toBeDisabled();
    expect(screen.getByText(/No datetime column detected yet/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Inspect" }));
    await waitFor(() => expect(tsToggleBtn).toBeEnabled());

    fireEvent.click(tsToggleBtn);
    expect(screen.getByLabelText("Time Column")).toHaveValue("order_date");
    expect(screen.getByLabelText("Stratify split")).toBeDisabled();
    expect(screen.getByLabelText("Task Type (Confirm)")).toBeDisabled();
    expect(screen.getByLabelText("Expanding-Window TimeSeriesSplit")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Forecast Horizon (1–60 steps)"), {
      target: { value: "7" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Start Training" }));

    expect(await screen.findByText(/Forecast Timeline & Horizon/)).toBeInTheDocument();
    expect(screen.getByText(/\+42\.5% RMSE skill/)).toBeInTheDocument();
    expect(screen.getByText("205.4000")).toBeInTheDocument();

    const createCall = fetchSpy.mock.calls.find(([url, init]) =>
      String(url).endsWith("/api/v1/datasets/ds-1/experiments") && init?.method === "POST",
    );
    expect(createCall).toBeDefined();
    const sentPayload = JSON.parse(String(createCall![1]?.body));
    expect(sentPayload.split_strategy).toBe("chronological");
    expect(sentPayload.time_column).toBe("order_date");
    expect(sentPayload.forecast_horizon).toBe(7);
    expect(sentPayload.enable_lag_features).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Download Forecast CSV" }));
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1);
    expect(anchorClickSpy).toHaveBeenCalledTimes(1);
    vi.unstubAllGlobals();
  });

  it("runs subgroup fairness audit, displays 4/5 rule badge, low-sample pill, and subgroup table", async () => {
    const auditCols: ColumnSchemaItem[] = [
      ...COLUMNS,
      {
        name: "gender",
        safe_name: "gender",
        index: 2,
        inferred_type: "categorical",
        override_type: null,
        effective_type: "categorical",
        null_count: 0,
      },
    ];
    const expRecord = {
      id: "exp-fair-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-1",
      owner_id: "u-1",
      name: "Fairness Classification Run",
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
        preprocessing: { pii_actions: { gender: "drop" } },
      },
      metrics_json: {
        task_type: "classification",
        target_column: "churn",
        primary_metric: "f1_weighted",
        best_model_name: "logistic_regression",
        best_model_display_name: "Logistic Regression",
        baseline_model_name: "dummy_classifier",
        split: {
          rows_before_cleaning: 50,
          rows_after_cleaning: 50,
          train_rows: 40,
          test_rows: 10,
          train_outliers_removed: 0,
          test_size: 0.2,
          random_seed: 42,
          stratified: true,
          fitted_on_train_only: true,
        },
        class_distribution: [
          { label: "yes", count: 25, ratio: 0.5 },
          { label: "no", count: 25, ratio: 0.5 },
        ],
        models: [
          {
            model_name: "logistic_regression",
            display_name: "Logistic Regression",
            is_baseline: false,
            metrics: {
              accuracy: 0.9,
              precision_weighted: 0.9,
              recall_weighted: 0.9,
              f1_macro: 0.89,
              f1_weighted: 0.9,
              roc_auc: 0.94,
              roc_auc_note: "Binary ROC-AUC computed.",
            },
          },
        ],
        warnings: [],
        disclosure: "Evaluated strictly on held-out test rows.",
      },
      best_model_name: "logistic_regression",
      artifact_path: "u-1/experiments/exp-fair-1/best_model.joblib",
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: null,
      finished_at: "2026-12-05T00:00:02Z",
    };

    const fairnessResponse = {
      experiment_id: "exp-fair-1",
      dataset_id: "ds-1",
      task_type: "classification",
      target_column: "churn",
      slice_column: "gender",
      slice_kind: "categorical",
      evaluated_on: "held_out",
      evaluated_rows: 30,
      reference_group: "male",
      positive_label: "yes",
      available_classes: ["no", "yes"],
      scope_disclosure:
        "Evaluated strictly on the reconstructed held-out test split (30 rows, test_size=0.2).",
      summary: {
        headline_group_count: 2,
        low_sample_excluded_count: 1,
        demographic_parity_diff: 0.35,
        disparate_impact_ratio: 0.5625,
        passes_four_fifths_rule: false,
        equal_opportunity_gap: 0.2,
        equalized_odds_gap: 0.2,
      },
      subgroups: [
        {
          group: "male",
          count: 14,
          low_sample: false,
          positive_rate: 0.8,
          actual_positive_rate: 0.7143,
          accuracy: 0.8571,
          precision: 0.8,
          recall: 0.9,
          fpr: 0.15,
          f1: 0.84,
        },
        {
          group: "female",
          count: 12,
          low_sample: false,
          positive_rate: 0.45,
          actual_positive_rate: 0.5,
          accuracy: 0.8333,
          precision: 0.8,
          recall: 0.7,
          fpr: 0.1,
          f1: 0.75,
        },
        {
          group: "non_binary",
          count: 4,
          low_sample: true,
          positive_rate: 0.25,
          actual_positive_rate: 0.5,
          accuracy: 0.75,
          precision: 1.0,
          recall: 0.5,
          fpr: 0.0,
          f1: 0.6667,
        },
      ],
      warnings: [
        "Excluded 1 low-sample subgroup(s) (n < 10) from headline fairness ratios so small buckets do not trigger false alerts.",
      ],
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
        new Response(JSON.stringify({ items: [expRecord], limit: 50, offset: 0, count: 1 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(fairnessResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(
      <DatasetModelLabPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={auditCols}
      />,
    );

    const sliceSelect = await screen.findByLabelText("Fairness slice column");
    fireEvent.change(sliceSelect, { target: { value: "gender" } });
    fireEvent.click(screen.getByRole("button", { name: "Run Fairness Audit" }));

    expect(await screen.findByText("Disparity")).toBeInTheDocument();
    expect(screen.getByText("0.56")).toBeInTheDocument();
    expect(screen.getByText("Reference")).toBeInTheDocument();
    expect(screen.getByText("Low n (<10)")).toBeInTheDocument();
    expect(screen.getByText("non_binary")).toBeInTheDocument();
    expect(
      screen.getByText(/Excluded 1 low-sample subgroup\(s\) \(n < 10\)/),
    ).toBeInTheDocument();

    const auditCall = fetchSpy.mock.calls.find(([url]) =>
      String(url).endsWith("/api/v1/experiments/exp-fair-1/fairness-audit"),
    );
    expect(auditCall).toBeDefined();
    expect(JSON.parse(String(auditCall![1]?.body))).toEqual({
      slice_column: "gender",
      positive_label: null,
      reference_group: null,
      num_bins: 4,
      evaluation_scope: "auto",
    });
  });

  it("renders Conformal Calibration card, switches 80/90/95 levels, disables small-split 95%, and handles legacy runs", async () => {
    const expWithConformal = {
      id: "exp-conf-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-1",
      owner_id: "u-1",
      name: "Conformal Regression",
      task_type: "regression",
      target_column: "churn",
      status: "succeeded",
      config_json: {
        task_type: "regression",
        target_column: "churn",
        models: ["ridge_regression"],
        test_size: 0.2,
        random_seed: 42,
        stratify: false,
        preprocessing: {},
      },
      metrics_json: {
        task_type: "regression",
        target_column: "churn",
        primary_metric: "rmse",
        best_model_name: "ridge_regression",
        best_model_display_name: "Ridge Regression",
        baseline_model_name: "dummy_regressor",
        split: {
          rows_before_cleaning: 60,
          rows_after_cleaning: 60,
          train_rows: 48,
          test_rows: 12,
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
            metrics: { rmse: 4.1, mae: 3.2, mse: 16.81, r2: 0.88 },
          },
        ],
        conformal: {
          method: "split_conformal_residual",
          task_type: "regression",
          available: true,
          unavailable_reason: null,
          calibration_n: 12,
          scale_reference: "iqr",
          non_exchangeable_warning: false,
          warning: null,
          levels: {
            "0.80": {
              level: 0.8,
              available: true,
              min_samples_required: 4,
              q_hat: 5.25,
              avg_interval_width: 10.5,
              calibration_coverage: 0.8333,
              relative_width_pct: 32.0,
            },
            "0.90": {
              level: 0.9,
              available: true,
              min_samples_required: 9,
              q_hat: 7.5,
              avg_interval_width: 15.0,
              calibration_coverage: 0.9167,
              relative_width_pct: 45.5,
            },
            "0.95": {
              level: 0.95,
              available: false,
              min_samples_required: 19,
              q_hat: null,
              avg_interval_width: null,
              calibration_coverage: null,
              relative_width_pct: null,
            },
          },
        },
        warnings: [],
        disclosure: "Held-out evaluation.",
      },
      best_model_name: "ridge_regression",
      artifact_path: "u-1/experiments/exp-conf-1/best_model.joblib",
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: null,
      finished_at: "2026-12-05T00:00:02Z",
    };

    const legacyExp = {
      ...expWithConformal,
      id: "exp-legacy-0",
      name: "Legacy Run",
      metrics_json: {
        ...expWithConformal.metrics_json,
        conformal: null,
      },
    };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ items: [expWithConformal, legacyExp], limit: 50, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(<DatasetModelLabPanel datasetId="ds-1" accessToken="token-user-a" columns={COLUMNS} />);

    const confRegion = await screen.findByRole("region", {
      name: "Conformal prediction and uncertainty calibration",
    });
    expect(within(confRegion).getByText("n=12")).toBeInTheDocument();
    expect(within(confRegion).getByText("15.0000")).toBeInTheDocument();
    expect(within(confRegion).getByText("91.7%")).toBeInTheDocument();

    const btn95 = within(confRegion).getByRole("button", { name: "95%" });
    expect(btn95).toBeDisabled();

    fireEvent.click(within(confRegion).getByRole("button", { name: "80%" }));
    expect(within(confRegion).getByText("10.5000")).toBeInTheDocument();
    expect(within(confRegion).getByText("83.3%")).toBeInTheDocument();

    // Switch to legacy pre-v1.4.0 run without conformal calibration
    const viewButtons = screen.getAllByRole("button", { name: "View" });
    fireEvent.click(viewButtons[1]!);
    expect(
      await within(confRegion).findByText(
        /Retrain an experiment to unlock split-conformal prediction intervals/i,
      ),
    ).toBeInTheDocument();
  });

  it("toggles between Model Native and Held-Out Permutation importance and handles legacy fallback", async () => {
    const expWithPerm = {
      id: "exp-perm-1",
      project_id: "proj-1",
      dataset_id: "ds-1",
      preprocessing_config_id: null,
      job_id: "job-perm-1",
      owner_id: "u-1",
      name: "Permutation Run",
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
      metrics_json: {
        task_type: "classification",
        target_column: "churn",
        primary_metric: "f1_weighted",
        best_model_name: "logistic_regression",
        best_model_display_name: "Logistic Regression",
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
        models: [],
        feature_importances: [
          { feature: "age", importance: 1.5, normalized_importance: 0.8 },
          { feature: "noise_col", importance: 0.375, normalized_importance: 0.2 },
        ],
        feature_importance_method: "coefficients",
        permutation_importance: {
          metric: "f1_weighted",
          n_repeats: 5,
          sample_size: 20,
          total_features: 2,
          items: [
            { feature: "age", importance_mean: 0.145, importance_std: 0.022 },
            { feature: "noise_col", importance_mean: -0.012, importance_std: 0.008 },
          ],
        },
        warnings: [],
        disclosure: "Evaluated strictly on held-out test rows.",
      },
      best_model_name: "logistic_regression",
      artifact_path: "u-1/experiments/exp-perm-1/best_model.joblib",
      error_code: null,
      error_message_safe: null,
      created_at: "2026-12-05T00:00:00Z",
      started_at: null,
      finished_at: "2026-12-05T00:00:02Z",
    };

    const legacyExp = {
      ...expWithPerm,
      id: "exp-legacy-perm",
      name: "Legacy Run",
      metrics_json: {
        ...expWithPerm.metrics_json,
        permutation_importance: null,
      },
    };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ items: [expWithPerm, legacyExp], limit: 50, offset: 0, count: 2 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(<DatasetModelLabPanel datasetId="ds-1" accessToken="token-user-a" columns={COLUMNS} />);

    const modeGroup = await screen.findByRole("group", { name: "Feature importance mode" });
    expect(within(modeGroup).getByRole("button", { name: "Model Native" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByText("80.0%")).toBeInTheDocument();

    fireEvent.click(
      within(modeGroup).getByRole("button", { name: "Held-Out Permutation (Mean ± Std)" }),
    );
    expect(screen.getByText("+0.1450 ± 0.0220")).toBeInTheDocument();
    expect(screen.getByText("-0.0120 ± 0.0080")).toBeInTheDocument();
    expect(screen.getByText("Noisy (<= 0)")).toBeInTheDocument();

    // Switch to legacy experiment and confirm graceful fallback copy
    const viewButtons = screen.getAllByRole("button", { name: "View" });
    fireEvent.click(viewButtons[1]!);
    expect(
      await screen.findByText(
        /Held-out permutation importance is unavailable for experiments trained prior to v1\.4\.0/i,
      ),
    ).toBeInTheDocument();
  });
});
