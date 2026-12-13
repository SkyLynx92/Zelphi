import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { DatasetClusteringPanel } from "@/components/DatasetClusteringPanel";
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
    name: "spend",
    safe_name: "spend",
    index: 0,
    inferred_type: "numeric",
    override_type: null,
    effective_type: "numeric",
    null_count: 0,
  },
  {
    name: "tier",
    safe_name: "tier",
    index: 1,
    inferred_type: "categorical",
    override_type: null,
    effective_type: "categorical",
    null_count: 0,
  },
];

describe("DatasetClusteringPanel", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("runs fixed-k clustering, renders scatter plot and cluster profiles, and downloads CSV", async () => {
    const createObjectUrlSpy = vi.fn().mockReturnValue("blob:zelphi-cluster-csv");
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
      if (url.endsWith("/api/v1/datasets/ds-1/clustering/run") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            n_clusters: 3,
            auto_k_used: false,
            k_scan: [],
            row_count: 90,
            sampled_for_scatter: false,
            scatter_point_count: 90,
            feature_count: 4,
            numeric_features: ["spend"],
            categorical_features: ["tier"],
            silhouette_score: 0.7421,
            inertia: 112.45,
            explained_variance_ratio: [0.68, 0.24],
            clusters: [
              {
                cluster_id: 0,
                label: "Cluster 1",
                count: 30,
                percentage: 33.33,
                numeric_means: { spend: 14.5 },
                categorical_modes: { tier: "bronze" },
              },
              {
                cluster_id: 1,
                label: "Cluster 2",
                count: 30,
                percentage: 33.33,
                numeric_means: { spend: 54.2 },
                categorical_modes: { tier: "silver" },
              },
              {
                cluster_id: 2,
                label: "Cluster 3",
                count: 30,
                percentage: 33.34,
                numeric_means: { spend: 124.8 },
                categorical_modes: { tier: "gold" },
              },
            ],
            points: [
              { x: -1.5, y: 0.4, cluster_id: 0, row_index: 0 },
              { x: 0.2, y: 1.1, cluster_id: 1, row_index: 30 },
              { x: 1.9, y: -0.3, cluster_id: 2, row_index: 60 },
            ],
            warnings: [],
            random_seed: 42,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/datasets/ds-1/clustering/export-csv") && init?.method === "POST") {
        return new Response("spend,tier,cluster_id,cluster_label\n14.5,bronze,0,Cluster 1\n", {
          status: 200,
          headers: {
            "Content-Type": "text/csv",
            "Content-Disposition": 'attachment; filename="segments_clustered.csv"',
          },
        });
      }
      return new Response(JSON.stringify({ message: "Unexpected call" }), { status: 500 });
    });

    render(
      <DatasetClusteringPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    const downloadBtn = screen.getByRole("button", { name: "Download Clustered CSV" });
    expect(downloadBtn).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "Run Clustering" }));

    expect(await screen.findByText("0.7421")).toBeInTheDocument();
    expect(screen.getByText("92.0%")).toBeInTheDocument();
    expect(screen.getByRole("article", { name: "2D cluster scatter plot" })).toBeInTheDocument();
    expect(screen.getByText("Cluster 1")).toBeInTheDocument();
    expect(screen.getByText("bronze")).toBeInTheDocument();
    expect(screen.getAllByText("30 rows (33.33%)")).toHaveLength(2);
    expect(downloadBtn).toBeEnabled();

    fireEvent.click(downloadBtn);
    await waitFor(() => {
      expect(screen.getByText('Downloaded "segments_clustered.csv".')).toBeInTheDocument();
    });
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(revokeObjectUrlSpy).toHaveBeenCalledWith("blob:zelphi-cluster-csv");
    expect(
      fetchSpy.mock.calls.some(([url]) =>
        String(url).endsWith("/api/v1/datasets/ds-1/clustering/export-csv"),
      ),
    ).toBe(true);
  });

  it("supports Auto (2–6) cluster scan, sampled scatter badge, and error banner", async () => {
    const fetchSpy = vi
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
            n_clusters: 4,
            auto_k_used: true,
            k_scan: [
              { k: 2, inertia: 320.5, silhouette: 0.51 },
              { k: 3, inertia: 210.2, silhouette: 0.63 },
              { k: 4, inertia: 140.1, silhouette: 0.78 },
            ],
            row_count: 1200,
            sampled_for_scatter: true,
            scatter_point_count: 600,
            feature_count: 4,
            numeric_features: ["spend"],
            categorical_features: ["tier"],
            silhouette_score: 0.78,
            inertia: 140.1,
            explained_variance_ratio: [0.65, 0.2],
            clusters: [
              {
                cluster_id: 0,
                label: "Cluster 1",
                count: 300,
                percentage: 25.0,
                numeric_means: { spend: 10.0 },
                categorical_modes: { tier: "bronze" },
              },
            ],
            points: [{ x: 0.1, y: 0.2, cluster_id: 0, row_index: 0 }],
            warnings: [],
            random_seed: 42,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ message: "At least 4 rows must remain after cleaning to run clustering." }),
          { status: 422, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(
      <DatasetClusteringPanel
        datasetId="ds-1"
        accessToken="token-user-a"
        columns={COLUMNS}
      />,
    );

    const kSelect = screen.getByLabelText("Clusters (k)") as HTMLSelectElement;
    fireEvent.change(kSelect, { target: { value: "auto" } });
    fireEvent.click(screen.getByRole("button", { name: "Run Clustering" }));

    expect(await screen.findByText("Showing 600 of 1,200 rows")).toBeInTheDocument();
    expect(screen.getByText("Auto-k Silhouette & Inertia Scan")).toBeInTheDocument();
    expect(screen.getByText("Selected")).toBeInTheDocument();

    const runCall = fetchSpy.mock.calls.find(([url]) =>
      String(url).endsWith("/api/v1/datasets/ds-1/clustering/run"),
    );
    const parsedBody = JSON.parse(String(runCall?.[1]?.body)) as { auto_k?: boolean };
    expect(parsedBody.auto_k).toBe(true);

    // Trigger server 422 error banner
    fireEvent.click(screen.getByRole("button", { name: "Run Clustering" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "At least 4 rows must remain after cleaning to run clustering.",
    );
  });
});
