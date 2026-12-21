import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { DatasetEdaPanel } from "@/components/DatasetEdaPanel";
import { DatasetProfilePanel } from "@/components/DatasetProfilePanel";

beforeAll(() => {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

describe("DatasetProfilePanel and DatasetEdaPanel", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("triggers profiling job, polls completion, and displays summary stats", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ code: "HTTP_404", message: "No profile yet." }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "job-1",
            dataset_id: "ds-1",
            owner_id: "u-1",
            job_type: "profile",
            status: "queued",
            progress: 0,
            error_code: null,
            error_message_safe: null,
            created_at: "2026-12-04T12:00:00Z",
            started_at: null,
            finished_at: null,
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "job-1",
            dataset_id: "ds-1",
            owner_id: "u-1",
            job_type: "profile",
            status: "succeeded",
            progress: 100,
            error_code: null,
            error_message_safe: null,
            created_at: "2026-12-04T12:00:00Z",
            started_at: "2026-12-04T12:00:01Z",
            finished_at: "2026-12-04T12:00:02Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            job_id: "job-1",
            computed_at: "2026-12-04T12:00:02Z",
            profile: {
              summary: {
                row_count: 10,
                column_count: 2,
                duplicate_row_count: 1,
                duplicate_row_pct: 10.0,
                total_missing_cells: 2,
                total_missing_pct: 10.0,
                memory_estimate_bytes: 512,
                iqr_multiplier: 1.5,
                constant_columns: [],
                potential_id_columns: [],
                high_missing_columns: [],
              },
              columns: [
                {
                  name: "revenue",
                  safe_name: "revenue",
                  effective_type: "numeric",
                  non_null_count: 8,
                  missing_count: 2,
                  missing_pct: 20.0,
                  unique_count: 8,
                  cardinality_ratio: 1.0,
                  is_constant: false,
                  is_potential_id: false,
                  numeric_stats: {
                    mean: 50.0,
                    median: 48.0,
                    std: 12.5,
                    min: 10.0,
                    max: 90.0,
                    q25: 40.0,
                    q50: 48.0,
                    q75: 60.0,
                    iqr: 20.0,
                    outlier_count: 0,
                    outlier_pct: 0.0,
                    skewness: 0.1,
                  },
                  categorical_stats: null,
                  datetime_stats: null,
                },
              ],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(<DatasetProfilePanel datasetId="ds-1" accessToken="jwt-alice" />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Run profile" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Run profile" }));

    await waitFor(() => {
      expect(screen.getByText(/Mean: 50/)).toBeInTheDocument();
    });
    expect(screen.getByText(/Duplicate Rows/i)).toBeInTheDocument();
  });

  it("renders EDA correlation heatmap and sampling banner", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          dataset_id: "ds-1",
          job_id: "job-2",
          computed_at: "2026-12-04T12:05:00Z",
          eda: {
            total_row_count: 250000,
            analyzed_row_count: 200000,
            sampled: true,
            numeric_columns: ["x", "y"],
            categorical_columns: ["segment"],
            datetime_columns: [],
            histograms: [
              {
                column: "x",
                bins: [{ label: "0.00–10.00", bin_start: 0, bin_end: 10, count: 50 }],
              },
            ],
            box_plots: [
              {
                column: "x",
                min: 0,
                whisker_low: 0,
                q25: 2.5,
                median: 5,
                q75: 7.5,
                whisker_high: 10,
                max: 10,
                outlier_count: 0,
              },
            ],
            categorical_bars: [
              {
                column: "segment",
                unique_count: 2,
                bars: [
                  { category: "A", count: 120, pct: 60 },
                  { category: "B", count: 80, pct: 40 },
                ],
              },
            ],
            correlation_matrix: {
              columns: ["x", "y"],
              matrix: [
                [1.0, 0.85],
                [0.85, 1.0],
              ],
              top_pairs: [{ x: "x", y: "y", correlation: 0.85 }],
              note: "Correlation measures linear association only and does not imply causation.",
            },
            scatter_plots: [
              {
                x_column: "x",
                y_column: "y",
                total_valid_points: 100,
                sampled_points: 100,
                points: [{ x: 1, y: 2 }],
              },
            ],
            time_trends: [],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    render(<DatasetEdaPanel datasetId="ds-1" accessToken="jwt-alice" />);

    await waitFor(() => {
      expect(screen.getByText(/Numeric Correlation Heatmap/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Showing deterministic sample of/i)).toBeInTheDocument();
    expect(screen.getByText(/does not imply causation/i)).toBeInTheDocument();
  });

  it("renders Privacy & PII Scan banner, column badges, and Configure PII Guardrails trigger", async () => {
    const onConfigurePii = vi.fn();
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          dataset_id: "ds-1",
          job_id: "job-pii",
          computed_at: "2026-12-21T08:00:00Z",
          profile: {
            summary: {
              row_count: 20,
              column_count: 2,
              duplicate_row_count: 0,
              duplicate_row_pct: 0,
              total_missing_cells: 0,
              total_missing_pct: 0,
              memory_estimate_bytes: 1024,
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
                  sample_count: 20,
                  recommended_action: "mask",
                },
              ],
            },
            columns: [
              {
                name: "email",
                safe_name: "email",
                effective_type: "categorical",
                non_null_count: 20,
                missing_count: 0,
                missing_pct: 0,
                unique_count: 20,
                cardinality_ratio: 1.0,
                is_constant: false,
                is_potential_id: true,
                pii_finding: {
                  column: "email",
                  pii_type: "email",
                  confidence: "high",
                  match_ratio: 1.0,
                  sample_count: 20,
                  recommended_action: "mask",
                },
                numeric_stats: null,
                categorical_stats: {
                  top_values: [{ value: "a***@example.com", count: 10, pct: 50 }],
                  other_count: 10,
                },
                datetime_stats: null,
              },
            ],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    render(
      <DatasetProfilePanel
        datasetId="ds-1"
        accessToken="jwt-alice"
        onConfigurePii={onConfigurePii}
      />,
    );

    const piiRegion = await screen.findByRole("region", { name: "Privacy and PII scan" });
    expect(piiRegion).toHaveTextContent(/1 flagged column/i);
    expect(piiRegion).toHaveTextContent(/100% match/i);
    expect(screen.getByText("PII: email")).toBeInTheDocument();
    expect(screen.getByText(/a\*\*\*@example\.com/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Configure PII Guardrails/i }));
    expect(onConfigurePii).toHaveBeenCalledTimes(1);
  });
});
