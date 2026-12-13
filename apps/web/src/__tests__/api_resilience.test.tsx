import { act, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AuthForm } from "@/components/AuthForm";
import { AuthProvider, useAuth } from "@/components/AuthProvider";
import {
  ApiError,
  SESSION_EXPIRED_MESSAGE,
  SERVER_WAKING_MESSAGE,
  listExperiments,
  listProjects,
  setOnAuthFailureHandler,
} from "@/lib/api";
import * as supabaseLib from "@/lib/supabase";

const mockAuthClient = {
  getSession: vi.fn(),
  refreshSession: vi.fn(),
  onAuthStateChange: vi.fn(),
  signInWithPassword: vi.fn(),
  signUp: vi.fn(),
  signInWithOAuth: vi.fn(),
  resend: vi.fn(),
  signOut: vi.fn(),
};

vi.mock("@supabase/supabase-js", () => ({
  createClient: vi.fn(() => ({ auth: mockAuthClient })),
}));

vi.mock("next/navigation", () => ({
  usePathname: () => "/auth",
  useRouter: () => ({ push: vi.fn() }),
}));

describe("API silent token refresh, 401 recovery, and transient server errors", () => {
  afterEach(() => {
    setOnAuthFailureHandler(null);
    supabaseLib.resetSupabaseBrowserClientForTest();
    vi.clearAllMocks();
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("deduplicates concurrent 401 refreshes into one refreshSession call and retries once", async () => {
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "anon-key");

    mockAuthClient.refreshSession.mockResolvedValue({
      data: { session: { access_token: "fresh-jwt-token" } },
      error: null,
    });

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (_input, init) => {
      const headers = init?.headers as Record<string, string> | undefined;
      if (headers?.Authorization === "Bearer stale-jwt-token") {
        return new Response(JSON.stringify({ message: "Token expired" }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (headers?.Authorization === "Bearer fresh-jwt-token") {
        return new Response(JSON.stringify({ items: [], limit: 50, offset: 0, count: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ message: "Unexpected auth header" }), { status: 403 });
    });

    const [projectsRes, experimentsRes] = await Promise.all([
      listProjects("stale-jwt-token"),
      listExperiments("stale-jwt-token"),
    ]);

    expect(projectsRes.count).toBe(0);
    expect(experimentsRes.count).toBe(0);
    // Single-flight guarantee: only 1 refreshSession despite 2 parallel 401 responses
    expect(mockAuthClient.refreshSession).toHaveBeenCalledTimes(1);
    expect(fetchSpy).toHaveBeenCalledTimes(4);
  });

  it("invokes auth-failure callback and throws SESSION_EXPIRED when refresh fails", async () => {
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "anon-key");

    mockAuthClient.refreshSession.mockResolvedValue({
      data: { session: null },
      error: { message: "Refresh token expired" },
    });

    const onAuthFailure = vi.fn();
    setOnAuthFailureHandler(onAuthFailure);

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ message: "Unauthorized" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(listProjects("stale-token")).rejects.toMatchObject({
      name: "ApiError",
      status: 401,
      code: "SESSION_EXPIRED",
      message: SESSION_EXPIRED_MESSAGE,
    });
    expect(mockAuthClient.refreshSession).toHaveBeenCalledTimes(1);
    expect(onAuthFailure).toHaveBeenCalledWith(SESSION_EXPIRED_MESSAGE);
  });

  it("maps transient TypeError and HTTP 503 gateway errors without JSON body to server wake-up message", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValueOnce(new Response("Service Unavailable", { status: 503 }));

    await expect(listProjects("valid-token")).rejects.toMatchObject({
      status: 503,
      code: "SERVER_WAKING",
      message: SERVER_WAKING_MESSAGE,
    });

    await expect(listProjects("valid-token")).rejects.toBeInstanceOf(ApiError);
    expect(fetchSpy).toHaveBeenCalledTimes(2);
  });

  it("syncs TOKEN_REFRESHED into AuthProvider and displays session-expired message on 401 failure", async () => {
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "anon-key");

    let authCallback: ((event: string, session: unknown) => void) | null = null;
    mockAuthClient.refreshSession.mockResolvedValue({
      data: { session: null },
      error: { message: "Expired" },
    });
    mockAuthClient.getSession.mockResolvedValue({
      data: {
        session: {
          access_token: "initial-token",
          user: { id: "u-1", email: "alice@example.com" },
        },
      },
    });
    mockAuthClient.onAuthStateChange.mockImplementation(
      (cb: (event: string, session: unknown) => void) => {
        authCallback = cb;
        return { data: { subscription: { unsubscribe: vi.fn() } } };
      },
    );

    function TokenProbe() {
      const { accessToken, user } = useAuth();
      return (
        <div>
          <span data-testid="token">{accessToken ?? "none"}</span>
          <span data-testid="email">{user?.email ?? "signed-out"}</span>
        </div>
      );
    }

    render(
      <AuthProvider>
        <TokenProbe />
        <AuthForm />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId("token")).toHaveTextContent("initial-token");
    });

    // TOKEN_REFRESHED pushes latest token into React state without calling refreshSession()
    act(() => {
      authCallback?.("TOKEN_REFRESHED", {
        access_token: "rotated-token",
        user: { id: "u-1", email: "alice@example.com" },
      });
    });
    expect(screen.getByTestId("token")).toHaveTextContent("rotated-token");
    expect(mockAuthClient.refreshSession).not.toHaveBeenCalled();

    // Unrecoverable 401 clears user state and shows clean session-expired prompt on AuthForm
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ message: "Unauthorized" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(listProjects("rotated-token")).rejects.toMatchObject({ code: "SESSION_EXPIRED" });

    await waitFor(() => {
      expect(screen.getByTestId("token")).toHaveTextContent("none");
      expect(screen.getByRole("alert")).toHaveTextContent(SESSION_EXPIRED_MESSAGE);
    });
  });
});
