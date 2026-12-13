import type { User } from "@supabase/supabase-js";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";
import { DatasetDetailWorkspace } from "@/components/DatasetDetailWorkspace";
import { ProjectDetailWorkspace } from "@/components/ProjectDetailWorkspace";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn() }),
}));

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

function wrapAuth(ui: React.ReactNode) {
  const value: AuthContextValue = {
    user: MOCK_USER,
    accessToken: "jwt-alice",
    loading: false,
    configured: true,
    signIn: vi.fn(),
    signUp: vi.fn(),
    signOut: vi.fn(),
  };
  return <AuthContext.Provider value={value}>{ui}</AuthContext.Provider>;
}

describe("Dataset upload and inspection", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("displays the configured upload limit dynamically instead of a hardcoded 50 MB string", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "Limit Check",
            description: null,
            created_at: "2026-12-04T12:00:00Z",
            updated_at: "2026-12-04T12:00:00Z",
            archived_at: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    const { unmount } = render(wrapAuth(<ProjectDetailWorkspace projectId="proj-1" />));
    await waitFor(() => {
      expect(
        screen.getByText(/Upload a CSV or XLSX file \(up to 5,000 rows, max 10 MB\)\./i),
      ).toBeInTheDocument();
    });
    expect(screen.queryByText(/50 MB/i)).not.toBeInTheDocument();
    unmount();

    vi.stubEnv("NEXT_PUBLIC_MAX_UPLOAD_MB", "8");
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "Custom Limit",
            description: null,
            created_at: "2026-12-04T12:00:00Z",
            updated_at: "2026-12-04T12:00:00Z",
            archived_at: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(wrapAuth(<ProjectDetailWorkspace projectId="proj-1" />));
    await waitFor(() => {
      expect(
        screen.getByText(/Upload a CSV or XLSX file \(up to 5,000 rows, max 8 MB\)\./i),
      ).toBeInTheDocument();
    });
  });

  it("enforces 10 MB upload size boundaries for both CSV and XLSX files", async () => {
    const TEN_MB_BYTES = 10 * 1024 * 1024;
    const makeSizedFile = (size: number, name: string, type: string) =>
      new File([new Uint8Array(size)], name, { type });

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "Boundary Study",
            description: null,
            created_at: "2026-12-04T12:00:00Z",
            updated_at: "2026-12-04T12:00:00Z",
            archived_at: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "ds-below",
            project_id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "below_limit.csv",
            storage_path: "u/p/d1/original.csv",
            file_type: "csv",
            file_size_bytes: TEN_MB_BYTES - 1,
            row_count: 100,
            column_count: 2,
            schema_json: { memory_estimate_bytes: 256, columns: [] },
            status: "ready",
            created_at: "2026-12-04T12:01:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "ds-exact-csv",
            project_id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "exact_limit.csv",
            storage_path: "u/p/d2/original.csv",
            file_type: "csv",
            file_size_bytes: TEN_MB_BYTES,
            row_count: 100,
            column_count: 2,
            schema_json: { memory_estimate_bytes: 256, columns: [] },
            status: "ready",
            created_at: "2026-12-04T12:02:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "ds-exact-xlsx",
            project_id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "exact_limit.xlsx",
            storage_path: "u/p/d3/original.xlsx",
            file_type: "xlsx",
            file_size_bytes: TEN_MB_BYTES,
            row_count: 10,
            column_count: 2,
            schema_json: { memory_estimate_bytes: 256, columns: [] },
            status: "ready",
            created_at: "2026-12-04T12:03:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(wrapAuth(<ProjectDetailWorkspace projectId="proj-1" />));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Boundary Study" })).toBeInTheDocument();
    });

    const fileInput = screen.getByLabelText(/Dataset file/i);
    const submitBtn = screen.getByRole("button", { name: "Upload dataset" });

    // Oversized CSV (10 MB + 1 byte) rejected before upload POST
    fireEvent.change(fileInput, {
      target: { files: [makeSizedFile(TEN_MB_BYTES + 1, "too_big.csv", "text/csv")] },
    });
    expect(screen.getByRole("alert")).toHaveTextContent(/Uploaded file exceeds the 10 MB limit\./i);
    fireEvent.click(submitBtn);
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Oversized XLSX (10 MB + 1 byte) rejected before upload POST
    fireEvent.change(fileInput, {
      target: {
        files: [
          makeSizedFile(
            TEN_MB_BYTES + 1,
            "too_big.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
          ),
        ],
      },
    });
    expect(screen.getByRole("alert")).toHaveTextContent(/Uploaded file exceeds the 10 MB limit\./i);
    fireEvent.click(submitBtn);
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Below 10 MB CSV succeeds
    fireEvent.change(fileInput, {
      target: { files: [makeSizedFile(TEN_MB_BYTES - 1, "below_limit.csv", "text/csv")] },
    });
    fireEvent.click(submitBtn);
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(/Uploaded below_limit\.csv/i);
    });

    // Exactly 10 MB CSV succeeds
    fireEvent.change(fileInput, {
      target: { files: [makeSizedFile(TEN_MB_BYTES, "exact_limit.csv", "text/csv")] },
    });
    fireEvent.click(submitBtn);
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(/Uploaded exact_limit\.csv/i);
    });

    // Exactly 10 MB XLSX succeeds
    fireEvent.change(fileInput, {
      target: {
        files: [
          makeSizedFile(
            TEN_MB_BYTES,
            "exact_limit.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
          ),
        ],
      },
    });
    fireEvent.click(submitBtn);
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(/Uploaded exact_limit\.xlsx/i);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(5);
  });

  it("uploads a valid CSV and rejects unsupported extensions in ProjectDetailWorkspace", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "Churn Study",
            description: "Q4 analysis",
            created_at: "2026-12-04T12:00:00Z",
            updated_at: "2026-12-04T12:00:00Z",
            archived_at: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "ds-1",
            project_id: "proj-1",
            owner_id: MOCK_USER.id,
            name: "customers.csv",
            storage_path: "u/p/d/original.csv",
            file_type: "csv",
            file_size_bytes: 120,
            row_count: 2,
            column_count: 2,
            schema_json: { memory_estimate_bytes: 256, columns: [] },
            status: "ready",
            created_at: "2026-12-04T12:01:00Z",
          }),
          { status: 201, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(wrapAuth(<ProjectDetailWorkspace projectId="proj-1" />));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Churn Study" })).toBeInTheDocument();
    });

    const fileInput = screen.getByLabelText(/Dataset file/i);
    const badFile = new File(["hello"], "notes.txt", { type: "text/plain" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload dataset" }));

    expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported file format/i);

    const csvFile = new File(["id,age\n1,30\n2,40\n"], "customers.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [csvFile] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload dataset" }));

    await waitFor(() => {
      expect(screen.getByText("customers.csv")).toBeInTheDocument();
    });
    expect(screen.getByRole("status")).toHaveTextContent(/Uploaded customers\.csv \(2 rows\)/i);
  });

  it("renders dataset preview rows, null badges, and saves schema overrides", async () => {
    const schema = {
      memory_estimate_bytes: 512,
      columns: [
        {
          name: "customer_id",
          safe_name: "customer_id",
          index: 0,
          inferred_type: "numeric",
          override_type: null,
          effective_type: "numeric",
          null_count: 0,
        },
        {
          name: "spend",
          safe_name: "spend",
          index: 1,
          inferred_type: "numeric",
          override_type: null,
          effective_type: "numeric",
          null_count: 1,
        },
      ],
    };

    const datasetPayload = {
      id: "ds-1",
      project_id: "proj-1",
      owner_id: MOCK_USER.id,
      name: "customers.csv",
      storage_path: "u/p/d/original.csv",
      file_type: "csv",
      file_size_bytes: 2048,
      row_count: 2,
      column_count: 2,
      schema_json: schema,
      status: "ready",
      created_at: "2026-12-04T12:00:00Z",
    };

    const updatedDatasetPayload = {
      ...datasetPayload,
      schema_json: {
        ...schema,
        columns: [
          {
            ...schema.columns[0],
            override_type: "categorical",
            effective_type: "categorical",
          },
          schema.columns[1],
        ],
      },
    };

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify(datasetPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            name: "customers.csv",
            file_type: "csv",
            row_count: 2,
            column_count: 2,
            offset: 0,
            limit: 100,
            columns: schema.columns,
            rows: [
              { customer_id: 101, spend: 45.5 },
              { customer_id: 102, spend: null },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(updatedDatasetPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(wrapAuth(<DatasetDetailWorkspace datasetId="ds-1" />));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "customers.csv" })).toBeInTheDocument();
    });
    expect(screen.getByText("101")).toBeInTheDocument();
    expect(screen.getByText("null")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: /Schema & Types/i }));
    const select = screen.getByLabelText("Override type for customer_id");
    fireEvent.change(select, { target: { value: "categorical" } });

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(
        'Updated column "customer_id" type.',
      );
    });
  });
});
