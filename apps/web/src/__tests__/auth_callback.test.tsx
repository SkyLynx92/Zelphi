import type { User } from "@supabase/supabase-js";
import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import AuthCallbackPage from "@/app/auth/callback/page";
import { AuthCallbackPanel } from "@/components/AuthCallbackPanel";
import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";

const mockReplace = vi.fn();

vi.mock("next/navigation", () => ({
  usePathname: () => "/auth/callback",
  useRouter: () => ({ replace: mockReplace }),
}));

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

function renderCallback(overrides: Partial<AuthContextValue> = {}) {
  const value: AuthContextValue = {
    user: null,
    accessToken: null,
    loading: false,
    configured: true,
    signIn: vi.fn().mockResolvedValue({ error: null }),
    signUp: vi.fn().mockResolvedValue({ error: null }),
    signInWithOAuth: vi.fn().mockResolvedValue({ error: null }),
    signOut: vi.fn().mockResolvedValue(undefined),
    ...overrides,
  };
  return render(
    <AuthContext.Provider value={value}>
      <AuthCallbackPanel />
    </AuthContext.Provider>,
  );
}

describe("AuthCallbackPanel", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    mockReplace.mockReset();
    window.history.replaceState({}, "", "/");
  });

  it("shows loading state while authLoading is true", () => {
    window.history.replaceState({}, "", "/auth/callback?code=oauth-pkce-code");
    renderCallback({ loading: true, user: null });
    expect(screen.getByText("Signing you in...")).toBeInTheDocument();
    expect(mockReplace).not.toHaveBeenCalled();
  });

  it("clears URL query params and redirects to /projects when session resolves", async () => {
    window.history.replaceState({}, "", "/auth/callback?code=oauth-pkce-code");
    const replaceStateSpy = vi.spyOn(window.history, "replaceState");

    renderCallback({ loading: false, user: MOCK_USER, accessToken: "jwt-alice" });

    await waitFor(() => {
      expect(replaceStateSpy).toHaveBeenCalledWith({}, "", "/auth/callback");
      expect(mockReplace).toHaveBeenCalledWith("/projects");
    });
  });

  it("renders error card and Return to Sign in link when OAuth returns error params", async () => {
    window.history.replaceState(
      {},
      "",
      "/auth/callback?error=access_denied&error_description=User+denied+access",
    );

    renderCallback({ loading: false, user: null });

    expect(await screen.findByRole("heading", { name: "Sign-in Failed" })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("User denied access");
    expect(screen.getByRole("link", { name: "Return to Sign in" })).toHaveAttribute("href", "/auth");
    expect(mockReplace).not.toHaveBeenCalled();
  });

  it("renders fallback error and Return to Sign in link when auth finishes without a session", async () => {
    window.history.replaceState({}, "", "/auth/callback");

    renderCallback({ loading: false, user: null });

    expect(await screen.findByRole("heading", { name: "Sign-in Incomplete" })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(/could not be completed/i);
    expect(screen.getByRole("link", { name: "Return to Sign in" })).toHaveAttribute("href", "/auth");
    expect(mockReplace).not.toHaveBeenCalled();
  });

  it("renders callback page standalone without AppShell sidebar and links back to home", () => {
    const value: AuthContextValue = {
      user: null,
      accessToken: null,
      loading: true,
      configured: true,
      signIn: vi.fn().mockResolvedValue({ error: null }),
      signUp: vi.fn().mockResolvedValue({ error: null }),
      signInWithOAuth: vi.fn().mockResolvedValue({ error: null }),
      signOut: vi.fn().mockResolvedValue(undefined),
    };
    render(
      <AuthContext.Provider value={value}>
        <AuthCallbackPage />
      </AuthContext.Provider>,
    );
    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Back to home/i })).toHaveAttribute("href", "/");
    expect(screen.getByText("Signing you in...")).toBeInTheDocument();
  });
});
