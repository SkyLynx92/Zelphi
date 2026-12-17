import type { User } from "@supabase/supabase-js";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";
import { DatasetAnomalyPanel } from "@/components/DatasetAnomalyPanel";
import { DatasetDetailWorkspace } from "@/components/DatasetDetailWorkspace";
import type { ColumnSchemaItem } from "@/lib/api";

beforeAll(() => {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

const COLUMNS: ColumnSchemaItem[] = [
  {
    name: "spend",
    safe_name: "spend",
    index: 0,
    inferred_type: "numeric",
    override_type: null,
    effective_type: "numeric",
    null_count: 0,
  },
  {
    name: "frequency",
    safe_name: "frequency",
    index: 1,
    inferred_type: "numeric",
    override_type: null,
    effective_type: "numeric",
    null_count: 0,
  },
  {
    name: "tier",
    safe_name: "tier",
    index: 2,
    inferred_type: "categorical",
    override_type: null,
    effective_type: "categorical",
    null_count: 0,
  },
];

describe("DatasetAnomalyPanel & Unsupervised tab", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("runs anomaly detection, renders deviations, top rows, scatter plot, and downloads CSV", async () => {
    const createObjectUrlSpy = vi.fn().mockReturnValue("blob:zelphi-anomaly-csv");
    const revokeObjectUrlSpy = vi.fn();
    Object.defineProperty(URL, "createObjectURL", {
      writable: true,
      value: createObjectUrlSpy,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      writable: true,
      value: revokeObjectUrlSpy,
    });
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/preprocessing")) {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/datasets/ds-1/anomaly/run") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            contamination: 0.05,
            row_count: 100,
            anomaly_count: 5,
            anomaly_rate_pct: 5.0,
            score_threshold: 0.0,
            max_anomaly_score: 0.1425,
            min_anomaly_score: -0.181,
            sampled_for_scatter: false,
            scatter_point_count: 100,
            feature_count: 5,
            numeric_features: ["spend", "frequency"],
            categorical_features: ["tier"],
            display_columns: ["spend", "frequency", "tier"],
            explained_variance_ratio: [0.72, 0.19],
            feature_deviations: [
              {
                feature: "spend",
                anomaly_mean: 480.0,
                inlier_mean: 50.2,
                z_shift: 12.4,
                direction: "higher",
              },
            ],
            top_anomalies: [
              {
                rank: 1,
                row_index: 99,
                anomaly_score: 0.1425,
                values: { spend: 480.0, frequency: 65.0, tier: "enterprise" },
              },
            ],
            points: [
              { x: -0.8, y: 0.2, is_anomaly: false, anomaly_score: -0.14, row_index: 0 },
              { x: 3.1, y: 1.4, is_anomaly: true, anomaly_score: 0.1425, row_index: 99 },
            ],
            warnings: [],
            random_seed: 42,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/datasets/ds-1/anomaly/export-csv") && init?.method === "POST") {
        return new Response("spend,frequency,tier,is_anomaly,anomaly_score\n480,65,enterprise,True,0.1425\n", {
          status: 200,
          headers: {
            "Content-Type": "text/csv",
            "Content-Disposition": 'attachment; filename="transactions_anomalies.csv"',
          },
        });
      }
      return new Response(JSON.stringify({ message: "Unexpected call" }), { status: 500 });
    });

    render(
      <DatasetAnomalyPanel datasetId="ds-1" accessToken="token-user-a" columns={COLUMNS} />,
    );

    const downloadBtn = screen.getByRole("button", { name: "Download Scored CSV" });
    expect(downloadBtn).toBeDisabled();

    fireEvent.change(screen.getByLabelText("Contamination"), { target: { value: "0.05" } });
    fireEvent.click(screen.getByRole("button", { name: "Run Anomaly Detection" }));

    expect(await screen.findByText("5.00%")).toBeInTheDocument();
    expect(screen.getByText("91.0%")).toBeInTheDocument();
    expect(screen.getByRole("article", { name: "2D anomaly scatter plot" })).toBeInTheDocument();
    expect(screen.getByText("Top Deviating Numeric Features")).toBeInTheDocument();
    expect(screen.getByText("+12.40σ higher")).toBeInTheDocument();
    expect(screen.getByText("Top Anomalous Rows (1)")).toBeInTheDocument();
    expect(screen.getByText("enterprise")).toBeInTheDocument();
    expect(downloadBtn).toBeEnabled();

    fireEvent.click(downloadBtn);
    await waitFor(() => {
      expect(screen.getByText('Downloaded "transactions_anomalies.csv".')).toBeInTheDocument();
    });
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(revokeObjectUrlSpy).toHaveBeenCalledWith("blob:zelphi-anomaly-csv");
    expect(
      fetchSpy.mock.calls.some(([url]) =>
        String(url).endsWith("/api/v1/datasets/ds-1/anomaly/export-csv"),
      ),
    ).toBe(true);
  });

  it("handles zero anomalies under auto contamination and surfaces server errors", async () => {
    vi.spyOn(globalThis, "fetch")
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
            contamination: "auto",
            row_count: 40,
            anomaly_count: 0,
            anomaly_rate_pct: 0.0,
            score_threshold: 0.0,
            max_anomaly_score: -0.021,
            min_anomaly_score: -0.18,
            sampled_for_scatter: false,
            scatter_point_count: 40,
            feature_count: 3,
            numeric_features: ["spend", "frequency"],
            categorical_features: ["tier"],
            display_columns: ["spend", "frequency", "tier"],
            explained_variance_ratio: [0.6, 0.25],
            feature_deviations: [],
            top_anomalies: [],
            points: [{ x: 0.1, y: 0.2, is_anomaly: false, anomaly_score: -0.05, row_index: 0 }],
            warnings: [
              "Bypassed configured outlier_method='iqr_clip' during anomaly preprocessing so extreme records are not clipped or dropped before scoring.",
            ],
            random_seed: 42,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            message: "At least 8 rows must remain after cleaning to run anomaly detection.",
          }),
          { status: 422, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(
      <DatasetAnomalyPanel datasetId="ds-1" accessToken="token-user-a" columns={COLUMNS} />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Run Anomaly Detection" }));
    expect(await screen.findByRole("note")).toHaveTextContent(/No rows crossed the anomaly threshold/i);
    expect(screen.queryByText(/Top Anomalous Rows/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Run Anomaly Detection" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "At least 8 rows must remain after cleaning to run anomaly detection.",
    );
  });

  it("switches smoothly between Clustering and Anomaly Detection inside the Unsupervised tab", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/v1/datasets/ds-1")) {
        return new Response(
          JSON.stringify({
            id: "ds-1",
            project_id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "transactions.csv",
            storage_path: "u/p/d/original.csv",
            file_type: "csv",
            file_size_bytes: 1024,
            row_count: 30,
            column_count: 3,
            schema_json: { memory_estimate_bytes: 512, columns: COLUMNS },
            status: "ready",
            created_at: "2026-12-04T12:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/preview")) {
        return new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            name: "transactions.csv",
            file_type: "csv",
            row_count: 30,
            column_count: 3,
            offset: 0,
            limit: 100,
            columns: COLUMNS,
            rows: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const authValue: AuthContextValue = {
      user: MOCK_USER,
      accessToken: "jwt-alice",
      loading: false,
      configured: true,
      signIn: vi.fn(),
      signUp: vi.fn(),
      signOut: vi.fn(),
    };

    render(
      <AuthContext.Provider value={authValue}>
        <DatasetDetailWorkspace datasetId="ds-1" />
      </AuthContext.Provider>,
    );

    const unsupervisedTab = await screen.findByRole("tab", { name: "Unsupervised" });
    fireEvent.click(unsupervisedTab);

    expect(
      screen.getByRole("heading", { name: /Unsupervised Clustering & Segmentation/i }),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Anomaly Detection" }));
    expect(
      screen.getByRole("heading", { name: /Unsupervised Anomaly Detection & Outlier Scoring/i }),
    ).toBeInTheDocument();
  });
});
