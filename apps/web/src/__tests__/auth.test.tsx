import type { User } from "@supabase/supabase-js";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import AuthPage from "@/app/auth/page";
import ResetPasswordPage from "@/app/auth/reset-password/page";
import { AuthForm } from "@/components/AuthForm";
import { AuthContext, type AuthContextValue } from "@/components/AuthProvider";
import * as supabaseLib from "@/lib/supabase";

const MOCK_USER = {
  id: "11111111-1111-1111-1111-111111111111",
  email: "alice@example.com",
} as User;

vi.mock("next/navigation", () => ({
  usePathname: () => "/auth",
  useRouter: () => ({ push: vi.fn() }),
}));

function renderWithAuth(overrides: Partial<AuthContextValue> = {}) {
  const value: AuthContextValue = {
    user: null,
    accessToken: null,
    loading: false,
    configured: true,
    signIn: vi.fn().mockResolvedValue({ error: null }),
    signUp: vi.fn().mockResolvedValue({ error: null }),
    signOut: vi.fn().mockResolvedValue(undefined),
    ...overrides,
  };
  return render(
    <AuthContext.Provider value={value}>
      <AuthForm />
    </AuthContext.Provider>,
  );
}

describe("AuthForm", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.history.replaceState({}, "", "/auth");
  });

  it("toggles between Sign in and Sign up modes", () => {
    renderWithAuth();

    expect(screen.getByRole("heading", { name: /Sign in to Zelphi/i })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Zelphi logo" })).toHaveAttribute(
      "src",
      "/brand/zelphi-logo.png",
    );
    expect(screen.queryByLabelText(/Display name/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "Sign up" }));
    expect(
      screen.getByRole("heading", { name: /Create your Zelphi account/i }),
    ).toBeInTheDocument();
    expect(screen.getByLabelText(/Display name/i)).toBeInTheDocument();
  });

  it("validates email and minimum password length", () => {
    const signIn = vi.fn();
    renderWithAuth({ signIn });

    fireEvent.change(screen.getByLabelText(/^Email$/i), { target: { value: "alice@example.com" } });
    fireEvent.change(screen.getByLabelText(/^Password$/i), { target: { value: "123" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    expect(screen.getByRole("alert")).toHaveTextContent(/at least 6 characters/i);
    expect(signIn).not.toHaveBeenCalled();
  });

  it("displays configuration warning when Supabase env vars are missing", () => {
    renderWithAuth({ configured: false });

    expect(screen.getByRole("alert")).toHaveTextContent(
      /Supabase environment variables not configured/i,
    );
    expect(screen.getByRole("button", { name: "Sign in" })).toBeDisabled();
  });

  it("renders session panel without sign-in/sign-up form when opening /auth while authenticated", () => {
    renderWithAuth({ user: MOCK_USER, accessToken: "jwt-alice" });

    expect(screen.getByRole("heading", { name: "Account" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Zelphi logo" })).toHaveAttribute(
      "src",
      "/brand/zelphi-logo.png",
    );
    expect(screen.getByText("alice@example.com")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Return to Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );
    expect(screen.getByRole("button", { name: "Sign out" })).toBeInTheDocument();

    expect(screen.queryByRole("tab", { name: "Sign in" })).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Sign up" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/^Email$/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/^Password$/i)).not.toBeInTheDocument();
  });

  it("transitions /auth from authenticated session panel back to sign-in form on sign out", async () => {
    const signOutSpy = vi.fn().mockResolvedValue(undefined);

    function StatefulAuthHarness() {
      const [user, setUser] = useState<User | null>(MOCK_USER);
      const value: AuthContextValue = {
        user,
        accessToken: user ? "jwt-alice" : null,
        loading: false,
        configured: true,
        signIn: vi.fn().mockResolvedValue({ error: null }),
        signUp: vi.fn().mockResolvedValue({ error: null }),
        signOut: async () => {
          await signOutSpy();
          setUser(null);
        },
      };
      return (
        <AuthContext.Provider value={value}>
          <AuthPage />
        </AuthContext.Provider>
      );
    }

    render(<StatefulAuthHarness />);

    expect(screen.getByRole("heading", { name: "Account" })).toBeInTheDocument();
    for (const logo of screen.getAllByRole("img", { name: "Zelphi logo" })) {
      expect(logo).toHaveAttribute("src", "/brand/zelphi-logo.png");
    }
    expect(screen.getAllByText("alice@example.com").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole("link", { name: "Return to Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );

    const signOutButtons = screen.getAllByRole("button", { name: "Sign out" });
    fireEvent.click(signOutButtons[signOutButtons.length - 1]!);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Sign in to Zelphi/i })).toBeInTheDocument();
    });
    expect(signOutSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText(/^Email$/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/^Password$/i)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Return to Workspace" })).not.toBeInTheDocument();
  });

  it("shows confirmation status and resends confirmation email after signup", async () => {
    const signUp = vi.fn().mockResolvedValue({ error: null, requiresEmailConfirmation: true });
    const resendConfirmation = vi.fn().mockResolvedValue({ error: null });
    renderWithAuth({ signUp, resendConfirmation });

    fireEvent.click(screen.getByRole("tab", { name: "Sign up" }));
    fireEvent.change(screen.getByLabelText(/^Email$/i), { target: { value: "newuser@example.com" } });
    fireEvent.change(screen.getByLabelText(/^Password$/i), { target: { value: "secret123" } });
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));

    const statusBanner = await screen.findByRole("status");
    expect(statusBanner).toHaveTextContent(
      /Check your email to confirm your address before signing in\. If you already have a Zelphi account with this email, sign in instead\./i,
    );
    expect(statusBanner).not.toHaveTextContent(/Account created/i);
    expect(signUp).toHaveBeenCalledWith("newuser@example.com", "secret123", "");

    const resendBtn = screen.getByRole("button", { name: "Resend confirmation email" });
    fireEvent.click(resendBtn);
    await waitFor(() => {
      expect(resendConfirmation).toHaveBeenCalledWith("newuser@example.com");
    });
    expect(screen.getByRole("status")).toHaveTextContent(
      /Confirmation email sent to newuser@example.com/i,
    );

    fireEvent.click(screen.getByRole("button", { name: "Switch to sign in" }));
    expect(screen.getByRole("heading", { name: /Sign in to Zelphi/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/^Email$/i)).toHaveValue("newuser@example.com");
  });

  it("surfaces otp_expired errors from URL hash on /auth", () => {
    window.history.replaceState(
      {},
      "",
      "/auth#error=access_denied&error_code=otp_expired&error_description=Email+link+is+invalid+or+has+expired",
    );
    renderWithAuth();

    expect(screen.getByRole("alert")).toHaveTextContent(/expired or was already used/i);
    window.history.replaceState({}, "", "/auth");
  });

  it("renders GitHub OAuth button and surfaces OAuth errors", async () => {
    const signInWithOAuth = vi
      .fn()
      .mockResolvedValueOnce({ error: null })
      .mockResolvedValueOnce({ error: "OAuth provider error" });
    renderWithAuth({ signInWithOAuth });

    const githubBtn = screen.getByRole("button", { name: "Continue with GitHub" });
    expect(screen.queryByRole("button", { name: /Continue with Google/i })).not.toBeInTheDocument();
    expect(screen.getByText("or continue with email")).toBeInTheDocument();

    fireEvent.click(githubBtn);
    await waitFor(() => {
      expect(signInWithOAuth).toHaveBeenCalledWith("github");
    });

    fireEvent.click(githubBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("OAuth provider error");
  });

  it("disables OAuth buttons when Supabase is unconfigured", () => {
    renderWithAuth({ configured: false });
    expect(screen.getByRole("button", { name: "Continue with GitHub" })).toBeDisabled();
  });

  it("renders /auth standalone without the workspace sidebar and provides a Back to home link", () => {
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
        <AuthPage />
      </AuthContext.Provider>,
    );

    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Back to home/i })).toHaveAttribute("href", "/");
    expect(screen.getByRole("heading", { name: /Sign in to Zelphi/i })).toBeInTheDocument();
  });

  it("applies active emerald styling to the selected Sign in or Sign up tab", () => {
    renderWithAuth();

    const signInTab = screen.getByRole("tab", { name: "Sign in" });
    const signUpTab = screen.getByRole("tab", { name: "Sign up" });

    expect(signInTab.className).toContain("bg-[#006239]");
    expect(signInTab.className).toContain("text-white");
    expect(signUpTab.className).not.toContain("bg-[#006239]");

    fireEvent.click(signUpTab);

    expect(signUpTab.className).toContain("bg-[#006239]");
    expect(signUpTab.className).toContain("text-white");
    expect(signInTab.className).not.toContain("bg-[#006239]");
  });

  it("supports Forgot password? reset requests and returns cleanly to sign in", async () => {
    const resetPasswordForEmail = vi.fn().mockResolvedValue({ error: null });
    vi.spyOn(supabaseLib, "getSupabaseBrowserClient").mockReturnValue({
      auth: { resetPasswordForEmail },
    } as unknown as ReturnType<typeof supabaseLib.getSupabaseBrowserClient>);

    renderWithAuth();

    fireEvent.change(screen.getByLabelText(/^Email$/i), {
      target: { value: "alice@example.com" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Forgot password?" }));

    expect(screen.getByRole("heading", { name: "Reset your password" })).toBeInTheDocument();
    expect(screen.getByLabelText(/^Email$/i)).toHaveValue("alice@example.com");
    expect(screen.queryByLabelText(/^Password$/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Send reset link" }));

    await waitFor(() => {
      expect(resetPasswordForEmail).toHaveBeenCalledWith("alice@example.com", {
        redirectTo: expect.stringMatching(/\/auth\/reset-password$/),
      });
    });
    expect(screen.getByRole("status")).toHaveTextContent(
      /If an account exists for that email, a password reset link has been sent/i,
    );

    fireEvent.click(screen.getByRole("button", { name: /Back to sign in/i }));
    expect(screen.getByRole("heading", { name: "Sign in to Zelphi" })).toBeInTheDocument();
    expect(screen.getByLabelText(/^Password$/i)).toBeInTheDocument();
  });
});

describe("ResetPasswordPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.history.replaceState({}, "", "/auth");
  });

  it("renders standalone and shows an error card when the recovery link is missing or expired", async () => {
    window.history.replaceState({}, "", "/auth/reset-password");
    const getSession = vi.fn().mockResolvedValue({ data: { session: null } });
    const onAuthStateChange = vi.fn().mockReturnValue({
      data: { subscription: { unsubscribe: vi.fn() } },
    });
    vi.spyOn(supabaseLib, "getSupabaseBrowserClient").mockReturnValue({
      auth: { getSession, onAuthStateChange },
    } as unknown as ReturnType<typeof supabaseLib.getSupabaseBrowserClient>);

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
        <ResetPasswordPage />
      </AuthContext.Provider>,
    );

    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Back to sign in/i })).toHaveAttribute("href", "/auth");
    expect(await screen.findByRole("alert")).toHaveTextContent(/missing, invalid, or has expired/i);
    expect(screen.getByRole("link", { name: "Request a new reset link" })).toHaveAttribute(
      "href",
      "/auth",
    );
  });

  it("exchanges PKCE recovery code, validates password rules, and calls updateUser", async () => {
    window.history.replaceState({}, "", "/auth/reset-password?code=recovery-code-123");
    const getSession = vi.fn().mockResolvedValue({ data: { session: null } });
    const exchangeCodeForSession = vi.fn().mockResolvedValue({
      data: { session: { access_token: "recovery-jwt", user: MOCK_USER } },
      error: null,
    });
    const updateUser = vi.fn().mockResolvedValue({ data: { user: MOCK_USER }, error: null });
    const onAuthStateChange = vi.fn().mockReturnValue({
      data: { subscription: { unsubscribe: vi.fn() } },
    });
    vi.spyOn(supabaseLib, "getSupabaseBrowserClient").mockReturnValue({
      auth: { getSession, exchangeCodeForSession, updateUser, onAuthStateChange },
    } as unknown as ReturnType<typeof supabaseLib.getSupabaseBrowserClient>);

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
        <ResetPasswordPage />
      </AuthContext.Provider>,
    );

    expect(await screen.findByLabelText("New Password")).toBeInTheDocument();
    expect(exchangeCodeForSession).toHaveBeenCalledWith("recovery-code-123");

    fireEvent.change(screen.getByLabelText("New Password"), { target: { value: "short" } });
    fireEvent.change(screen.getByLabelText("Confirm New Password"), { target: { value: "short" } });
    fireEvent.click(screen.getByRole("button", { name: "Update password" }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Password must be at least 8 characters.",
    );
    expect(updateUser).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("New Password"), { target: { value: "NewPass123!" } });
    fireEvent.change(screen.getByLabelText("Confirm New Password"), {
      target: { value: "Mismatch123!" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Update password" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Passwords do not match.");
    expect(updateUser).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Confirm New Password"), {
      target: { value: "NewPass123!" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Update password" }));

    await waitFor(() => {
      expect(updateUser).toHaveBeenCalledWith({ password: "NewPass123!" });
    });
    expect(screen.getByRole("status")).toHaveTextContent(/Your password has been updated/i);
    expect(screen.getByRole("link", { name: "Continue to Workspace" })).toHaveAttribute(
      "href",
      "/overview",
    );
  });
});
