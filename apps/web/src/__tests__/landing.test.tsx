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
    window.history.replaceState(null, "", "/");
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

  it("smoothly scrolls to section anchors and back to top on brand click", () => {
    const scrollIntoViewMock = vi.fn();
    const scrollToMock = vi.fn();
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {
      configurable: true,
      writable: true,
      value: scrollIntoViewMock,
    });
    Object.defineProperty(window, "scrollTo", {
      configurable: true,
      writable: true,
      value: scrollToMock,
    });

    renderLanding();

    const header = screen.getByRole("banner");
    fireEvent.click(within(header).getByRole("link", { name: "Pipeline" }));
    expect(scrollIntoViewMock).toHaveBeenCalledTimes(1);
    expect(scrollIntoViewMock.mock.instances[0]).toBe(document.getElementById("pipeline"));
    expect(scrollIntoViewMock).toHaveBeenLastCalledWith({ behavior: "smooth", block: "start" });
    expect(window.location.hash).toBe("#pipeline");

    fireEvent.click(screen.getByRole("link", { name: "Explore Capabilities" }));
    expect(scrollIntoViewMock).toHaveBeenCalledTimes(2);
    expect(scrollIntoViewMock.mock.instances[1]).toBe(document.getElementById("capabilities"));
    expect(scrollIntoViewMock).toHaveBeenLastCalledWith({ behavior: "smooth", block: "start" });
    expect(window.location.hash).toBe("#capabilities");

    fireEvent.click(within(header).getByRole("link", { name: "Architecture" }));
    expect(scrollIntoViewMock).toHaveBeenCalledTimes(3);
    expect(scrollIntoViewMock.mock.instances[2]).toBe(document.getElementById("architecture"));
    expect(scrollIntoViewMock).toHaveBeenLastCalledWith({ behavior: "smooth", block: "start" });
    expect(window.location.hash).toBe("#architecture");

    fireEvent.click(within(header).getByRole("link", { name: /Zelphi/i }));
    expect(scrollToMock).toHaveBeenCalledWith({ top: 0, behavior: "smooth" });
    expect(window.location.hash).toBe("");
  });
});
