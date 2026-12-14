import type { User } from "@supabase/supabase-js";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import HomePage from "@/app/page";
import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";
import { ThemeProvider } from "@/components/ThemeProvider";

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

function renderLanding(authOverrides: Partial<AuthContextValue> = {}) {
  const authValue: AuthContextValue = {
    user: null,
    accessToken: null,
    loading: false,
    configured: true,
    signIn: vi.fn().mockResolvedValue({ error: null }),
    signUp: vi.fn().mockResolvedValue({ error: null }),
    signOut: vi.fn().mockResolvedValue(undefined),
    ...authOverrides,
  };

  return render(
    <ThemeProvider>
      <AuthContext.Provider value={authValue}>
        <HomePage />
      </AuthContext.Provider>
    </ThemeProvider>,
  );
}

describe("Public landing page (/)", () => {
  afterEach(() => {
    document.documentElement.classList.remove("dark");
    vi.restoreAllMocks();
  });

  it("renders hero, preview card, capabilities, and architecture without AppShell sidebar or backend calls", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    renderLanding();

    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(screen.getByText("BEYOND DATA. INTO INTELLIGENCE.")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", {
        name: "From raw tabular data to explainable ML intelligence.",
      }),
    ).toBeInTheDocument();

    // Workspace preview card
    expect(screen.getByText("Model Lab · customer_churn_demo.csv")).toBeInTheDocument();
    expect(screen.getAllByText("5-Fold CV").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("2D Cluster Projection (TruncatedSVD)")).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: "Preview of 2D SVD cluster projection scatter plot" }),
    ).toBeInTheDocument();

    // 6-card capability grid
    for (const title of [
      "Automated Profiling & Grounded AI EDA",
      "Leak-Free Preprocessing & Cleaned CSV Export",
      "8 Bounded ML Models + 3/5-Fold Cross-Validation",
      "Unsupervised Clustering (MiniBatchKMeans + 2D SVD)",
      "Live Playground (Single-Row & Batch CSV up to 5,000 rows)",
      "Explainability & Printable PDF Reports",
    ]) {
      expect(screen.getByRole("heading", { name: title })).toBeInTheDocument();
    }

    // 3-pillar engineering & privacy strip
    for (const pillar of ["Leak-Free by Default", "Privacy-First AI", "Owner-Scoped Isolation"]) {
      expect(screen.getByRole("heading", { name: pillar })).toBeInTheDocument();
    }

    // Signed-out CTAs point to /auth
    const signInLinks = screen.getAllByRole("link", { name: "Sign in" });
    expect(signInLinks.length).toBeGreaterThanOrEqual(1);
    for (const link of signInLinks) {
      expect(link).toHaveAttribute("href", "/auth");
    }

    const getStartedLinks = screen.getAllByRole("link", { name: "Get Started" });
    expect(getStartedLinks).toHaveLength(2);
    for (const link of getStartedLinks) {
      expect(link).toHaveAttribute("href", "/auth");
    }

    expect(screen.getByRole("link", { name: "Get Started Free" })).toHaveAttribute("href", "/auth");
    expect(screen.queryByRole("link", { name: "Open Workspace" })).not.toBeInTheDocument();

    const footer = screen.getByRole("contentinfo");
    expect(within(footer).queryByRole("link", { name: "Overview" })).not.toBeInTheDocument();
    expect(within(footer).getByRole("link", { name: "Pipeline" })).toHaveAttribute(
      "href",
      "#pipeline",
    );
    expect(within(footer).getByRole("link", { name: "Capabilities" })).toHaveAttribute(
      "href",
      "#capabilities",
    );
    expect(within(footer).getByRole("link", { name: "Architecture" })).toHaveAttribute(
      "href",
      "#architecture",
    );
    expect(within(footer).getByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/auth");

    // Compact theme control without verbose Settings description
    expect(screen.getByRole("radiogroup", { name: "Theme preference" })).toBeInTheDocument();
    expect(screen.queryByText(/Matches your device setting/i)).not.toBeInTheDocument();

    expect(fetchSpy).toHaveBeenCalledTimes(0);
  });

  it("switches primary CTAs to /overview when signed in without calling backend health", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    renderLanding({ user: MOCK_USER, accessToken: "jwt-alice" });

    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(
      within(screen.getByRole("banner")).getByRole("link", { name: "Open Workspace" }),
    ).toHaveAttribute("href", "/overview");
    expect(screen.getByRole("link", { name: "Launch Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );
    expect(screen.getByRole("link", { name: "Open Workspace Overview" })).toHaveAttribute(
      "href",
      "/overview",
    );
    expect(
      within(screen.getByRole("banner")).queryByRole("link", { name: "Sign in" }),
    ).not.toBeInTheDocument();
    const footer = screen.getByRole("contentinfo");
    expect(within(footer).getByRole("link", { name: "Open Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );
    expect(within(footer).queryByRole("link", { name: "Sign in" })).not.toBeInTheDocument();
    expect(within(footer).queryByRole("link", { name: "Overview" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Get Started" })).not.toBeInTheDocument();
    expect(fetchSpy).toHaveBeenCalledTimes(0);
  });

  it("toggles dark mode cleanly using the compact theme switcher", () => {
    renderLanding();

    const darkRadio = screen.getByRole("radio", { name: "Dark" });
    fireEvent.click(darkRadio);

    expect(darkRadio).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
  });
});
