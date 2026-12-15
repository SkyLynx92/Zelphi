import type { User } from "@supabase/supabase-js";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { type ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import ArchitectureRoutePage from "@/app/architecture/page";
import { generateStaticParams } from "@/app/features/[slug]/page";
import HomePage from "@/app/page";
import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";
import { FeatureDetailPage } from "@/components/FeatureDetailPage";
import { ThemeProvider } from "@/components/ThemeProvider";
import { LANDING_FEATURES, getLandingFeatureBySlug } from "@/lib/landingFeatures";

let mockPathname = "/";

vi.mock("next/navigation", () => ({
  usePathname: () => mockPathname,
}));

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

function renderWithPublicProviders(ui: ReactNode, authOverrides: Partial<AuthContextValue> = {}) {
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
      <AuthContext.Provider value={authValue}>{ui}</AuthContext.Provider>
    </ThemeProvider>,
  );
}

describe("Layered public landing architecture", () => {
  beforeEach(() => {
    mockPathname = "/";
  });

  afterEach(() => {
    document.documentElement.classList.remove("dark");
    window.history.replaceState(null, "", "/");
    vi.restoreAllMocks();
  });

  it("renders minimal homepage (/) with links to all 6 feature pages and /architecture without backend calls", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    renderWithPublicProviders(<HomePage />);

    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(screen.getByText("BEYOND DATA. INTO INTELLIGENCE.")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", {
        name: "From raw tabular data to explainable ML intelligence.",
      }),
    ).toBeInTheDocument();

    // Single-focus Model Lab preview card on /
    expect(screen.getByText("Model Lab · customer_churn_demo.csv")).toBeInTheDocument();
    expect(screen.getAllByText("5-Fold CV").length).toBeGreaterThanOrEqual(1);

    // All 6 feature routes linked cleanly from minimal index
    for (const feature of LANDING_FEATURES) {
      const link = screen.getByRole("link", { name: new RegExp(feature.title, "i") });
      expect(link).toHaveAttribute("href", `/features/${feature.slug}`);
    }

    // Minimal architecture strip
    expect(screen.getByRole("link", { name: /Read Architecture/i })).toHaveAttribute(
      "href",
      "/architecture",
    );

    // Signed-out header & footer CTAs
    const header = screen.getByRole("banner");
    expect(within(header).getByRole("link", { name: "Features" })).toHaveAttribute(
      "href",
      "/#features",
    );
    expect(within(header).getByRole("link", { name: "Architecture" })).toHaveAttribute(
      "href",
      "/architecture",
    );
    expect(within(header).getByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/auth");
    expect(within(header).getByRole("link", { name: "Get Started" })).toHaveAttribute(
      "href",
      "/auth",
    );
    expect(within(header).queryByRole("link", { name: "Open Workspace" })).not.toBeInTheDocument();

    const footer = screen.getByRole("contentinfo");
    expect(within(footer).queryByRole("link", { name: "Overview" })).not.toBeInTheDocument();
    expect(within(footer).getByRole("link", { name: "Features" })).toHaveAttribute(
      "href",
      "/#features",
    );
    expect(within(footer).getByRole("link", { name: "Architecture" })).toHaveAttribute(
      "href",
      "/architecture",
    );
    expect(within(footer).getByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/auth");

    // Compact theme control without verbose Settings description
    expect(screen.getByRole("radiogroup", { name: "Theme preference" })).toBeInTheDocument();
    expect(screen.queryByText(/Matches your device setting/i)).not.toBeInTheDocument();

    expect(fetchSpy).toHaveBeenCalledTimes(0);
  });

  it("switches homepage CTAs to /overview when signed in without calling backend health", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    renderWithPublicProviders(<HomePage />, { user: MOCK_USER, accessToken: "jwt-alice" });

    const header = screen.getByRole("banner");
    expect(within(header).getByRole("link", { name: "Open Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );
    expect(within(header).queryByRole("link", { name: "Sign in" })).not.toBeInTheDocument();
    expect(within(header).queryByRole("link", { name: "Get Started" })).not.toBeInTheDocument();

    const main = screen.getByRole("main");
    expect(within(main).getByRole("link", { name: "Open Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );

    const footer = screen.getByRole("contentinfo");
    expect(within(footer).getByRole("link", { name: "Open Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );
    expect(within(footer).queryByRole("link", { name: "Sign in" })).not.toBeInTheDocument();
    expect(within(footer).queryByRole("link", { name: "Overview" })).not.toBeInTheDocument();

    expect(fetchSpy).toHaveBeenCalledTimes(0);
  });

  it("toggles dark mode and smoothly scrolls to #features and top on /", () => {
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

    renderWithPublicProviders(<HomePage />);

    const darkRadio = screen.getByRole("radio", { name: "Dark" });
    fireEvent.click(darkRadio);
    expect(darkRadio).toHaveAttribute("aria-checked", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    const header = screen.getByRole("banner");
    fireEvent.click(within(header).getByRole("link", { name: "Features" }));
    expect(scrollIntoViewMock).toHaveBeenCalledTimes(1);
    expect(scrollIntoViewMock.mock.instances[0]).toBe(document.getElementById("features"));
    expect(scrollIntoViewMock).toHaveBeenLastCalledWith({ behavior: "smooth", block: "start" });
    expect(window.location.hash).toBe("#features");

    fireEvent.click(screen.getByRole("link", { name: "Explore Features" }));
    expect(scrollIntoViewMock).toHaveBeenCalledTimes(2);
    expect(scrollIntoViewMock.mock.instances[1]).toBe(document.getElementById("features"));

    fireEvent.click(within(header).getByRole("link", { name: /Zelphi/i }));
    expect(scrollToMock).toHaveBeenCalledWith({ top: 0, behavior: "smooth" });
    expect(window.location.hash).toBe("");
  });

  it("renders FeatureDetailPage with capabilities, back link, and Previous/Next navigation", () => {
    mockPathname = "/features/clustering";
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const clustering = getLandingFeatureBySlug("clustering");
    expect(clustering).toBeDefined();
    expect(generateStaticParams()).toHaveLength(6);
    expect(getLandingFeatureBySlug("does-not-exist")).toBeUndefined();

    renderWithPublicProviders(<FeatureDetailPage feature={clustering!} />);

    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Back to home/i })).toHaveAttribute("href", "/");
    expect(screen.getByText("STAGE 04 · UNSUPERVISED")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Unsupervised Clustering & 2D SVD" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Try in Workspace" })).toHaveAttribute("href", "/auth");
    expect(screen.getByText("2D Cluster Projection (TruncatedSVD)")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Key Capabilities" })).toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: "Engineering Guardrails" }),
    ).not.toBeInTheDocument();

    const pagination = screen.getByRole("navigation", { name: "Feature pagination" });
    expect(
      within(pagination).getByRole("link", { name: /Model Lab & K-Fold Cross-Validation/i }),
    ).toHaveAttribute("href", "/features/model-lab");
    expect(
      within(pagination).getByRole("link", { name: /Live Inference Playground/i }),
    ).toHaveAttribute("href", "/features/playground");

    expect(fetchSpy).toHaveBeenCalledTimes(0);
  });

  it("renders ArchitecturePage cleanly with 3 trust pillars and zero backend calls", () => {
    mockPathname = "/architecture";
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    renderWithPublicProviders(<ArchitectureRoutePage />, {
      user: MOCK_USER,
      accessToken: "jwt-alice",
    });

    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Back to home/i })).toHaveAttribute("href", "/");

    for (const pillar of ["Leak-Free by Default", "Privacy-First AI", "Owner-Scoped Isolation"]) {
      expect(screen.getByRole("heading", { name: pillar })).toBeInTheDocument();
    }

    const main = screen.getByRole("main");
    expect(within(main).getByRole("link", { name: "Open Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );

    expect(fetchSpy).toHaveBeenCalledTimes(0);
  });
});
