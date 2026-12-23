import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DatasetPreprocessingPanel } from "@/components/DatasetPreprocessingPanel";
import type { ColumnSchemaItem } from "@/lib/api";

const SAMPLE_COLUMNS: ColumnSchemaItem[] = [
  {
    name: "age",
    safe_name: "age",
    index: 0,
    inferred_type: "numeric",
    override_type: null,
    effective_type: "numeric",
    null_count: 1,
  },
  {
    name: "city",
    safe_name: "city",
    index: 1,
    inferred_type: "categorical",
    override_type: null,
    effective_type: "categorical",
    null_count: 0,
  },
  {
    name: "target",
    safe_name: "target",
    index: 2,
    inferred_type: "numeric",
    override_type: null,
    effective_type: "numeric",
    null_count: 0,
  },
];

describe("DatasetPreprocessingPanel", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("previews leak-free preprocessing pipeline and displays train/test rows", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Not profiled" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            summary: {
              rows_before: 10,
              rows_after_cleaning: 9,
              duplicates_removed: 1,
              missing_rows_removed: 0,
              train_rows: 7,
              test_rows: 2,
              train_outliers_removed: 0,
              input_feature_count: 2,
              output_feature_count: 3,
              numeric_features: ["age"],
              categorical_features: ["city"],
              target_column: "target",
              random_seed: 42,
              test_size: 0.2,
              fitted_on_train_only: true,
            },
            outlier_summary: [
              {
                column: "age",
                lower_bound: 10,
                upper_bound: 55,
                train_outliers: 0,
                test_outliers: 1,
              },
            ],
            output_columns: ["age", "city_LA", "city_NYC"],
            train_preview_rows: [{ age: -0.5, city_LA: 1, city_NYC: 0 }],
            test_preview_rows: [{ age: 1.2, city_LA: 0, city_NYC: 1 }],
            warnings: [],
            pipeline_steps: ["Numeric (1 cols): impute=median, outlier=none, scale=standard"],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(
      <DatasetPreprocessingPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={SAMPLE_COLUMNS}
      />,
    );

    await screen.findByText(/No saved preprocessing configurations yet/i);
    fireEvent.change(screen.getByLabelText(/Target Column/i), { target: { value: "target" } });
    fireEvent.click(screen.getByRole("button", { name: "Preview Pipeline" }));

    await waitFor(() => {
      expect(screen.getByText("Transformed Pipeline Preview")).toBeInTheDocument();
    });
    expect(screen.getByText("7 / 2")).toBeInTheDocument();
    expect(screen.getByText("city_LA")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Test Split Preview/i }));
    expect(screen.getByText("1.2")).toBeInTheDocument();
  });

  it("saves and deletes persisted preprocessing configurations", async () => {
    const savedRecord = {
      id: "cfg-1",
      dataset_id: "ds-1",
      owner_id: "u-1",
      name: "My Clean Pipeline",
      version: 1,
      config_json: {
        target_column: "target",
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
        outlier_method: "iqr_clip",
        outlier_iqr_multiplier: 1.5,
        variance_threshold: null,
        test_size: 0.2,
        random_seed: 42,
      },
      summary_json: null,
      is_default: true,
      created_at: "2026-12-05T00:00:00Z",
      updated_at: "2026-12-05T00:00:00Z",
    };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Not profiled" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(savedRecord), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [savedRecord], limit: 50, offset: 0, count: 1 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(
      <DatasetPreprocessingPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={SAMPLE_COLUMNS}
      />,
    );

    await screen.findByText(/No saved preprocessing configurations yet/i);
    fireEvent.change(screen.getByLabelText("Configuration Name"), {
      target: { value: "My Clean Pipeline" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save Configuration" }));

    await screen.findByText("My Clean Pipeline");
    fireEvent.click(screen.getByRole("button", { name: "Load" }));
    await screen.findByText(/Loaded "My Clean Pipeline" \(v1\)/i);
    expect(screen.getByLabelText("Remove exact duplicate rows")).toBeChecked();
    expect((screen.getByLabelText(/Outlier Handling/i) as HTMLSelectElement).value).toBe(
      "iqr_clip",
    );

    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await screen.findByText("Deleted preprocessing configuration.");
  });

  it("exports cleaned CSV from the current form and saved config rows, handling errors", async () => {
    const savedRecord = {
      id: "cfg-export-1",
      dataset_id: "ds-1",
      owner_id: "u-1",
      name: "Export Pipeline",
      version: 1,
      config_json: {
        target_column: "target",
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
      },
      summary_json: null,
      is_default: true,
      created_at: "2026-12-05T00:00:00Z",
      updated_at: "2026-12-05T00:00:00Z",
    };

    const createObjectUrlSpy = vi.fn(() => "blob:zelphi-cleaned-csv");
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

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [savedRecord], limit: 50, offset: 0, count: 1 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Not profiled" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response("age,city,target\n25,NYC,1\n", {
          status: 200,
          headers: {
            "Content-Type": "text/csv; charset=utf-8",
            "Content-Disposition": 'attachment; filename="customers_cleaned.csv"',
          },
        }),
      )
      .mockResolvedValueOnce(
        new Response("age,city,target\n30,LA,0\n", {
          status: 200,
          headers: {
            "Content-Type": "text/csv; charset=utf-8",
            "Content-Disposition": 'attachment; filename="saved_cleaned.csv"',
          },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ message: "Export rate limit reached." }), {
          status: 429,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(
      <DatasetPreprocessingPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={SAMPLE_COLUMNS}
      />,
    );

    await screen.findByText("Export Pipeline");

    fireEvent.click(screen.getByRole("button", { name: "Download Cleaned CSV" }));
    await screen.findByText('Exported cleaned CSV "customers_cleaned.csv".');
    expect(fetchMock).toHaveBeenNthCalledWith(
      3,
      expect.stringContaining("/api/v1/datasets/ds-1/preprocessing/export-csv"),
      expect.objectContaining({ method: "POST" }),
    );
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(revokeObjectUrlSpy).toHaveBeenCalledWith("blob:zelphi-cleaned-csv");

    fireEvent.click(screen.getByRole("button", { name: "Download CSV" }));
    await screen.findByText('Exported cleaned CSV "saved_cleaned.csv" using "Export Pipeline".');
    expect(fetchMock).toHaveBeenNthCalledWith(
      4,
      expect.stringContaining("/api/v1/datasets/ds-1/preprocessing/cfg-export-1/export-csv"),
      expect.objectContaining({ method: "GET" }),
    );
    expect(clickSpy).toHaveBeenCalledTimes(2);

    fireEvent.click(screen.getByRole("button", { name: "Download CSV" }));
    await screen.findByRole("alert");
    expect(screen.getByRole("alert")).toHaveTextContent("Export rate limit reached.");
  });

  it("renders segmented Keep/Drop/Mask/Hash PII controls and applies recommended actions", async () => {
    const piiColumns: ColumnSchemaItem[] = [
      {
        name: "email",
        safe_name: "email",
        index: 0,
        inferred_type: "categorical",
        override_type: null,
        effective_type: "categorical",
        null_count: 0,
      },
      {
        name: "ssn",
        safe_name: "ssn",
        index: 1,
        inferred_type: "categorical",
        override_type: null,
        effective_type: "categorical",
        null_count: 0,
      },
      ...SAMPLE_COLUMNS,
    ];

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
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
            job_id: "job-pii",
            computed_at: "2026-12-21T08:00:00Z",
            profile: {
              summary: {
                row_count: 10,
                column_count: 5,
                duplicate_row_count: 0,
                duplicate_row_pct: 0,
                total_missing_cells: 0,
                total_missing_pct: 0,
                memory_estimate_bytes: 512,
                iqr_multiplier: 1.5,
                constant_columns: [],
                potential_id_columns: [],
                high_missing_columns: [],
                pii_findings: [
                  {
                    column: "email",
                    pii_type: "email",
                    confidence: "high",
                    match_ratio: 1.0,
                    sample_count: 10,
                    recommended_action: "mask",
                  },
                  {
                    column: "ssn",
                    pii_type: "ssn_or_gov_id_like",
                    confidence: "high",
                    match_ratio: 0.9,
                    sample_count: 10,
                    recommended_action: "drop",
                  },
                ],
              },
              columns: [],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            summary: {
              rows_before: 10,
              rows_after_cleaning: 10,
              duplicates_removed: 0,
              missing_rows_removed: 0,
              train_rows: 8,
              test_rows: 2,
              train_outliers_removed: 0,
              input_feature_count: 3,
              output_feature_count: 3,
              numeric_features: ["age"],
              categorical_features: ["email", "city"],
              target_column: "target",
              random_seed: 42,
              test_size: 0.2,
              fitted_on_train_only: true,
            },
            outlier_summary: [],
            output_columns: ["age", "email_hashed", "city_LA"],
            train_preview_rows: [{ age: 0, email_hashed: 1, city_LA: 1 }],
            test_preview_rows: [{ age: 1, email_hashed: 0, city_LA: 1 }],
            warnings: [],
            pipeline_steps: ["PII guardrails (2 cols): email=hash, ssn=drop"],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(
      <DatasetPreprocessingPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={piiColumns}
      />,
    );

    const emailGroup = await screen.findByRole("group", { name: "PII action for email" });
    expect(within(emailGroup).getByRole("button", { name: "keep" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    fireEvent.click(screen.getByRole("button", { name: "Apply Recommended Actions" }));
    expect(within(emailGroup).getByRole("button", { name: "mask" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    const ssnGroup = screen.getByRole("group", { name: "PII action for ssn" });
    expect(within(ssnGroup).getByRole("button", { name: "drop" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    fireEvent.click(within(emailGroup).getByRole("button", { name: "hash" }));
    expect(within(emailGroup).getByRole("button", { name: "hash" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    fireEvent.click(screen.getByRole("button", { name: "Preview Pipeline" }));
    await screen.findByText(/PII guardrails \(2 cols\): email=hash, ssn=drop/);

    const previewCall = fetchMock.mock.calls.find(([url]) =>
      String(url).endsWith("/preprocessing/preview"),
    );
    expect(previewCall).toBeDefined();
    const sentBody = JSON.parse(String(previewCall![1]?.body));
    expect(sentBody.config.pii_actions).toEqual({ email: "hash", ssn: "drop" });
  });

  it("adds and removes derived features in Feature Engineering Studio and sends them in preview", async () => {
    const studioColumns: ColumnSchemaItem[] = [
      ...SAMPLE_COLUMNS,
      {
        name: "income",
        safe_name: "income",
        index: 3,
        inferred_type: "numeric",
        override_type: null,
        effective_type: "numeric",
        null_count: 0,
      },
      {
        name: "signup_date",
        safe_name: "signup_date",
        index: 4,
        inferred_type: "datetime",
        override_type: null,
        effective_type: "datetime",
        null_count: 0,
      },
    ];

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Not profiled" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            summary: {
              rows_before: 10,
              rows_after_cleaning: 10,
              duplicates_removed: 0,
              missing_rows_removed: 0,
              train_rows: 8,
              test_rows: 2,
              train_outliers_removed: 0,
              input_feature_count: 5,
              output_feature_count: 5,
              numeric_features: ["age", "income", "income_over_age"],
              categorical_features: ["city"],
              target_column: "target",
              random_seed: 42,
              test_size: 0.2,
              fitted_on_train_only: true,
              derived_features_added: 1,
            },
            outlier_summary: [],
            output_columns: ["age", "income", "income_over_age", "city_LA"],
            train_preview_rows: [{ age: 0, income: 0, income_over_age: 1.5, city_LA: 1 }],
            test_preview_rows: [{ age: 1, income: 1, income_over_age: 0.8, city_LA: 0 }],
            warnings: [],
            pipeline_steps: ["Feature engineering (1 derived cols): income_over_age=ratio"],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(
      <DatasetPreprocessingPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={studioColumns}
      />,
    );

    await screen.findByText("Feature Engineering Studio");
    fireEvent.change(screen.getByLabelText(/Target Column/i), { target: { value: "target" } });
    fireEvent.change(screen.getByLabelText("Derived feature operation"), {
      target: { value: "ratio" },
    });
    fireEvent.change(screen.getByLabelText("Primary source column"), {
      target: { value: "income" },
    });
    fireEvent.change(screen.getByLabelText("Secondary source column"), {
      target: { value: "age" },
    });
    fireEvent.change(screen.getByLabelText("Derived feature name"), {
      target: { value: "income_over_age" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Add Feature" }));

    expect(screen.getByText("1 / 15 rules")).toBeInTheDocument();
    expect(screen.getByText("income_over_age = income / age")).toBeInTheDocument();

    // Verify pill removal works cleanly and can re-add
    fireEvent.click(screen.getByRole("button", { name: "Remove income_over_age" }));
    expect(screen.getByText("0 / 15 rules")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Derived feature name"), {
      target: { value: "income_over_age" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Add Feature" }));
    expect(screen.getByText("1 / 15 rules")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Preview Pipeline" }));
    await screen.findByText("Feature engineering (1 derived cols): income_over_age=ratio");

    const previewCall = fetchMock.mock.calls.find(([url]) =>
      String(url).endsWith("/preprocessing/preview"),
    );
    expect(previewCall).toBeDefined();
    const sentBody = JSON.parse(String(previewCall![1]?.body));
    expect(sentBody.config.derived_features).toEqual([
      {
        name: "income_over_age",
        op: "ratio",
        source_col: "income",
        secondary_col: "age",
      },
    ]);
  });
});
