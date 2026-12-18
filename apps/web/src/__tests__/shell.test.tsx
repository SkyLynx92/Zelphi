import type { User } from "@supabase/supabase-js";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import OverviewPage from "@/app/overview/page";
import ReportsPage from "@/app/reports/page";
import { ApiStatusCard } from "@/components/ApiStatusCard";
import { AppShell } from "@/components/AppShell";
import { AuthContext, AuthProvider, type AuthContextValue } from "@/components/AuthProvider";

const mockReplace = vi.fn();

vi.mock("next/navigation", () => ({
  usePathname: () => "/overview",
  useRouter: () => ({ replace: mockReplace, push: vi.fn() }),
}));

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

describe("Zelphi shell", () => {
  afterEach(() => {
    mockReplace.mockReset();
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("renders all main navigation sections", () => {
    render(
      <AuthProvider>
        <AppShell>
          <div>Workspace body</div>
        </AppShell>
      </AuthProvider>,
    );

    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    expect(screen.getByRole("img", { name: "Zelphi logo" })).toHaveAttribute(
      "src",
      "/brand/zelphi-logo.png",
    );
    expect(screen.getByText("Zelphi")).toBeInTheDocument();
    expect(screen.getByText("Beyond Data. Into Intelligence.")).toBeInTheDocument();
    expect(screen.queryByText(/DataForge/i)).not.toBeInTheDocument();
    for (const label of [
      "Overview",
      "Projects",
      "Datasets",
      "Experiments",
      "Playground",
      "Reports",
      "Settings",
    ]) {
      expect(nav).toHaveTextContent(label);
    }
    expect(nav).not.toHaveTextContent("M5");
    expect(nav).toHaveTextContent("Workspace");
    expect(nav).toHaveTextContent("Modeling");
    expect(screen.getByText("v1.2.0")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Overview" })).toHaveAttribute("href", "/overview");
    expect(screen.getByRole("link", { name: "Projects" })).toHaveAttribute("href", "/projects");
    expect(screen.getByRole("link", { name: "Datasets" })).toHaveAttribute("href", "/datasets");
    expect(screen.getByRole("link", { name: "Experiments" })).toHaveAttribute(
      "href",
      "/experiments",
    );
    expect(screen.getByRole("link", { name: "Playground" })).toHaveAttribute("href", "/playground");
    expect(screen.getByRole("link", { name: "Reports" })).toHaveAttribute("href", "/reports");
    expect(screen.getByRole("link", { name: "Settings" })).toHaveAttribute("href", "/settings");
  });

  it("displays connected backend health metadata when /api/v1/health succeeds", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          status: "ok",
          service: "Zelphi API",
          version: "0.1.0",
          environment: "test",
          timestamp: "2026-12-03T18:00:00Z",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    render(<ApiStatusCard />);
    expect(screen.getByRole("heading", { name: "Connection" })).toBeInTheDocument();
    expect(screen.getByText("Connecting...")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Refreshing..." })).toBeDisabled();

    await waitFor(() => {
      expect(screen.getByText("Connected")).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: "Refresh" })).toBeEnabled();
    expect(screen.queryByText("Zelphi API")).not.toBeInTheDocument();
    expect(screen.queryByText("0.1.0")).not.toBeInTheDocument();
    expect(screen.queryByText("2026-12-03T18:00:00Z")).not.toBeInTheDocument();
  });

  it("shows a friendly unavailable message without technical details and retries cleanly", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValueOnce(new Error("Connection refused"))
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            status: "ok",
            service: "Zelphi API",
            version: "0.1.0",
            environment: "test",
            timestamp: "2026-12-08T10:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(<ApiStatusCard />);

    await waitFor(() => {
      expect(screen.getByText("Disconnected")).toBeInTheDocument();
    });
    expect(
      screen.getByText(
        "We're having trouble connecting to the Zelphi service right now. Please try again in a moment.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/Backend unreachable/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Connection refused/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/uv run/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/uvicorn/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/localhost:8000/i)).not.toBeInTheDocument();
    expect(consoleErrorSpy).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => {
      expect(screen.getByText("Connected")).toBeInTheDocument();
    });
    expect(fetchSpy).toHaveBeenCalledTimes(2);
  });

  it("handles unexpected API responses and renders friendly production error messaging", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubEnv("NODE_ENV", "production");
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ unexpected: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    render(<ApiStatusCard />);

    await waitFor(() => {
      expect(screen.getByText("Disconnected")).toBeInTheDocument();
    });
    expect(
      screen.getByText("Zelphi is temporarily unavailable. Please try again shortly."),
    ).toBeInTheDocument();
    expect(screen.queryByText("Connected")).not.toBeInTheDocument();
  });

  it("renders overview quick-start links and downloadable sample CSV when authenticated", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          status: "ok",
          service: "Zelphi API",
          version: "0.1.0",
          environment: "test",
          timestamp: "2026-12-05T10:00:00Z",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const authValue: AuthContextValue = {
      user: MOCK_USER,
      accessToken: "jwt-alice",
      loading: false,
      configured: true,
      signIn: vi.fn().mockResolvedValue({ error: null }),
      signUp: vi.fn().mockResolvedValue({ error: null }),
      signOut: vi.fn().mockResolvedValue(undefined),
    };

    render(
      <AuthContext.Provider value={authValue}>
        <OverviewPage />
      </AuthContext.Provider>,
    );

    expect(screen.getByText("Zelphi Workspace")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Zelphi logo" })).toHaveAttribute(
      "src",
      "/brand/zelphi-logo.png",
    );
    expect(screen.queryByText(/DataForge/i)).not.toBeInTheDocument();
    expect(
      screen.getByText(
        "Turn raw data into meaningful insights. Explore datasets, uncover patterns, prepare your data, and build machine learning models through one unified workspace.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/Reproducible tabular data analysis/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Release Ready/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/v0\.1\.0 · Release Ready/i)).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /New Project/i })).toHaveAttribute("href", "/projects");
    expect(screen.getByRole("link", { name: /Download Sample CSV/i })).toHaveAttribute(
      "href",
      "/sample-datasets/customer_churn_demo.csv",
    );
    expect(screen.getByRole("link", { name: "Account" })).toHaveAttribute("href", "/auth");
    expect(screen.queryByRole("link", { name: "Sign in / Account" })).not.toBeInTheDocument();

    expect(screen.getByRole("heading", { name: "End-to-End Workflow" })).toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: "End-to-End Workflow Architecture" }),
    ).not.toBeInTheDocument();

    for (const [stepTitle, expectedHref] of [
      ["1. Ingest & Validate", "/projects"],
      ["2. Profile & AI-Assisted EDA", "/datasets"],
      ["3. Clean, Preprocess & Export", "/datasets"],
      ["4. Train & Explain Models", "/experiments"],
      ["5. Interactive Inference Playground", "/playground"],
      ["6. Track, Compare & Report", "/reports"],
    ] as const) {
      expect(screen.getByRole("heading", { name: stepTitle })).toBeInTheDocument();
      expect(
        screen.getByRole("link", { name: new RegExp(stepTitle.replace(".", "\\."), "i") }),
      ).toHaveAttribute("href", expectedHref);
    }

    for (const removedLabel of [
      "Milestones 1–2",
      "Milestone 3",
      "Milestones 4–5",
      "Milestones 6–7",
    ]) {
      expect(screen.queryByText(removedLabel)).not.toBeInTheDocument();
    }

    expect(screen.getByText(/private, owner-scoped storage/i)).toBeInTheDocument();
    expect(screen.getByText(/stream human-readable Cleaned CSV exports/i)).toBeInTheDocument();
    expect(screen.getByText(/Top Feature Importances/i)).toBeInTheDocument();
    expect(screen.getByText(/Top Prediction Drivers showing what pushed/i)).toBeInTheDocument();
    expect(screen.getByText(/structured PDF reports and metrics in CSV or JSON/i)).toBeInTheDocument();
    for (const internalTerm of [/Supabase/i, /scikit-learn/i, /ColumnTransformer/i, /Groq/i]) {
      expect(screen.queryByText(internalTerm)).not.toBeInTheDocument();
    }

    await waitFor(() => {
      expect(screen.getByText("Connected")).toBeInTheDocument();
    });
  });

  it("redirects signed-out visitors on /overview to /auth without calling /api/v1/health", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const authValue: AuthContextValue = {
      user: null,
      accessToken: null,
      loading: false,
      configured: true,
      signIn: vi.fn().mockResolvedValue({ error: null }),
      signUp: vi.fn().mockResolvedValue({ error: null }),
      signOut: vi.fn().mockResolvedValue(undefined),
    };

    render(
      <AuthContext.Provider value={authValue}>
        <OverviewPage />
      </AuthContext.Provider>,
    );

    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith("/auth");
    });
    expect(screen.queryByText("Zelphi Workspace")).not.toBeInTheDocument();
    expect(fetchSpy).toHaveBeenCalledTimes(0);
  });

  it("shows Account instead of Sign in / Account on Overview when authenticated", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          status: "ok",
          service: "Zelphi API",
          version: "0.1.0",
          environment: "test",
          timestamp: "2026-12-08T10:00:00Z",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const authValue: AuthContextValue = {
      user: MOCK_USER,
      accessToken: "jwt-alice",
      loading: false,
      configured: true,
      signIn: vi.fn().mockResolvedValue({ error: null }),
      signUp: vi.fn().mockResolvedValue({ error: null }),
      signOut: vi.fn().mockResolvedValue(undefined),
    };

    render(
      <AuthContext.Provider value={authValue}>
        <OverviewPage />
      </AuthContext.Provider>,
    );

    expect(screen.getByRole("link", { name: "Account" })).toHaveAttribute("href", "/auth");
    expect(screen.queryByRole("link", { name: "Sign in / Account" })).not.toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("Connected")).toBeInTheDocument();
    });
  });

  it("renders ReportsPage inside the shared AppShell navigation and container", () => {
    render(
      <AuthProvider>
        <ReportsPage />
      </AuthProvider>,
    );

    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    expect(screen.getByRole("img", { name: "Zelphi logo" })).toHaveAttribute(
      "src",
      "/brand/zelphi-logo.png",
    );
    expect(screen.getByText("Zelphi")).toBeInTheDocument();
    expect(screen.getByText("Beyond Data. Into Intelligence.")).toBeInTheDocument();
    expect(screen.queryByText(/DataForge/i)).not.toBeInTheDocument();
    for (const label of [
      "Overview",
      "Projects",
      "Datasets",
      "Experiments",
      "Playground",
      "Reports",
      "Settings",
    ]) {
      expect(nav).toHaveTextContent(label);
    }
    expect(screen.getByRole("heading", { name: /Reports & Exports/i })).toBeInTheDocument();
    expect(screen.queryByText(/DataForge/i)).not.toBeInTheDocument();
  });

  it("shows waking status during Render cold starts and recovers to Connected", async () => {
    vi.useFakeTimers();
    let resolveSlowFirstCheck: ((value: Response) => void) | null = null;
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveSlowFirstCheck = resolve;
          }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            status: "ok",
            service: "Zelphi API",
            version: "1.2.0",
            environment: "production",
            timestamp: "2026-12-13T10:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    render(<ApiStatusCard />);
    expect(screen.getByText("Connecting...")).toBeInTheDocument();

    // After 3s without response, enters warm amber waking state
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_100);
    });
    expect(screen.getByText("Waking up...")).toBeInTheDocument();
    expect(screen.getByText("Waking up analysis server...")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Waking..." })).toBeEnabled();

    // First attempt fails with transient 503, schedules 4.5s backoff retry and recovers
    await act(async () => {
      resolveSlowFirstCheck?.(new Response("Bad Gateway", { status: 503 }));
      await Promise.resolve();
    });
    expect(screen.getByText("Waking up...")).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(4_600);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Connected")).toBeInTheDocument();
    expect(screen.queryByText("Waking up analysis server...")).not.toBeInTheDocument();
  });

  it("transitions from waking to Disconnected after exhausting the 75s cold-start window", async () => {
    vi.useFakeTimers();
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));

    render(<ApiStatusCard />);
    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByText("Waking up...")).toBeInTheDocument();

    // Exhaust 75s total wake window across 4.5s retry ticks
    for (let step = 0; step < 18; step += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(4_500);
      });
    }

    expect(screen.getByText("Disconnected")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toBeInTheDocument();
  });
});
