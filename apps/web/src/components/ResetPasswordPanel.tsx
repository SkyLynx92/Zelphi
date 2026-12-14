"use client";

import Link from "next/link";
import { useEffect, useState, type FormEvent } from "react";

import { useAuth } from "@/components/AuthProvider";
import { formatAuthConfirmError, parseAuthConfirmParams } from "@/lib/authRedirect";
import { getSupabaseBrowserClient } from "@/lib/supabase";

type ResetStatus = "verifying" | "ready" | "updating" | "updated" | "error";

export function ResetPasswordPanel() {
  const { user, configured } = useAuth();

  const [status, setStatus] = useState<ResetStatus>("verifying");
  const [hasSession, setHasSession] = useState(Boolean(user));
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    if (typeof window === "undefined") {
      return;
    }
    if (!configured) {
      setErrorMessage("Supabase authentication is not configured.");
      setStatus("error");
      return;
    }

    let active = true;
    const client = getSupabaseBrowserClient();

    const authSubscription =
      typeof client.auth.onAuthStateChange === "function"
        ? client.auth.onAuthStateChange((event, session) => {
            if (!active) {
              return;
            }
            if (event === "PASSWORD_RECOVERY" || (event === "SIGNED_IN" && session)) {
              setHasSession(true);
              setErrorMessage(null);
              setStatus((prev) => (prev === "updated" ? prev : "ready"));
            }
          })
        : null;

    async function verifyRecoveryLink() {
      const parsed = parseAuthConfirmParams(window.location.search, window.location.hash);

      if (parsed.mode === "error") {
        if (!active) return;
        setErrorMessage(parsed.friendlyMessage);
        setStatus("error");
        return;
      }

      try {
        if (parsed.mode === "token_hash") {
          const { data, error } = await client.auth.verifyOtp({
            token_hash: parsed.tokenHash,
            type: "recovery",
          });
          if (!active) return;
          if (error) {
            setErrorMessage(formatAuthConfirmError(error.code ?? null, error.message));
            setStatus("error");
            return;
          }
          setHasSession(Boolean(data.session));
          window.history.replaceState({}, "", "/auth/reset-password");
          setStatus("ready");
          return;
        }

        if (parsed.mode === "pkce_code") {
          const existing =
            typeof client.auth.getSession === "function"
              ? await client.auth.getSession()
              : { data: { session: null } };
          if (!active) return;
          if (existing.data.session) {
            setHasSession(true);
            window.history.replaceState({}, "", "/auth/reset-password");
            setStatus("ready");
            return;
          }

          const { data, error } = await client.auth.exchangeCodeForSession(parsed.code);
          if (!active) return;
          if (error) {
            setErrorMessage(formatAuthConfirmError(error.code ?? null, error.message));
            setStatus("error");
            return;
          }
          setHasSession(Boolean(data.session));
          window.history.replaceState({}, "", "/auth/reset-password");
          setStatus("ready");
          return;
        }

        const existing =
          typeof client.auth.getSession === "function"
            ? await client.auth.getSession()
            : { data: { session: null } };
        if (!active) return;
        if (existing.data.session || user) {
          setHasSession(true);
          setStatus("ready");
          return;
        }

        setErrorMessage(
          "This password reset link is missing, invalid, or has expired. Please request a new reset link.",
        );
        setStatus("error");
      } catch (err) {
        if (!active) return;
        const msg = err instanceof Error ? err.message : "Unable to verify password reset link.";
        setErrorMessage(formatAuthConfirmError(null, msg));
        setStatus("error");
      }
    }

    void verifyRecoveryLink();

    return () => {
      active = false;
      authSubscription?.data.subscription.unsubscribe();
    };
  }, [configured, user]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setErrorMessage(null);

    if (newPassword.length < 8) {
      setErrorMessage("Password must be at least 8 characters.");
      return;
    }
    if (newPassword !== confirmPassword) {
      setErrorMessage("Passwords do not match.");
      return;
    }
    if (!configured) {
      setErrorMessage("Supabase authentication is not configured.");
      return;
    }

    setStatus("updating");
    try {
      const client = getSupabaseBrowserClient();
      const { error } = await client.auth.updateUser({ password: newPassword });
      if (error) {
        setErrorMessage(error.message);
        setStatus("ready");
        return;
      }
      setStatus("updated");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Unable to update password.");
      setStatus("ready");
    }
  }

  const sessionReady = hasSession || Boolean(user);

  if (status === "verifying") {
    return (
      <section className="mx-auto max-w-md rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
        Verifying password reset link…
      </section>
    );
  }

  return (
    <section className="mx-auto max-w-md rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
      <div className="border-b border-[#E4DFD3] pb-4 dark:border-[#2A2A2A]">
        <div className="mb-3 flex items-center gap-2.5">
          <img
            src="/brand/zelphi-logo.png"
            alt="Zelphi logo"
            width={36}
            height={36}
            className="h-9 w-9 shrink-0 rounded-lg bg-black object-contain"
          />
          <div>
            <p className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">Zelphi</p>
            <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
              Beyond Data. Into Intelligence.
            </p>
          </div>
        </div>
        <h1 className="text-xl font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
          Set a new password
        </h1>
        <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
          Choose a strong password of at least 8 characters for your Zelphi account.
        </p>
      </div>

      {status === "error" ? (
        <div className="mt-5 space-y-4">
          <div
            role="alert"
            className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
          >
            {errorMessage ??
              "This password reset link is invalid or has expired. Please request a new reset link."}
          </div>
          <Link
            href="/auth"
            className="block w-full rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-center text-sm font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
          >
            Request a new reset link
          </Link>
        </div>
      ) : null}

      {status === "ready" || status === "updating" ? (
        <form onSubmit={(e) => void handleSubmit(e)} noValidate className="mt-5 space-y-4">
          <div>
            <label
              htmlFor="reset-new-password"
              className="block text-sm font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              New Password
            </label>
            <input
              id="reset-new-password"
              name="newPassword"
              type="password"
              autoComplete="new-password"
              required
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none focus:ring-1 focus:ring-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989] dark:focus:border-[#3ECF8E] dark:focus:ring-[#3ECF8E]"
            />
          </div>

          <div>
            <label
              htmlFor="reset-confirm-password"
              className="block text-sm font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Confirm New Password
            </label>
            <input
              id="reset-confirm-password"
              name="confirmPassword"
              type="password"
              autoComplete="new-password"
              required
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none focus:ring-1 focus:ring-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989] dark:focus:border-[#3ECF8E] dark:focus:ring-[#3ECF8E]"
            />
          </div>

          {errorMessage ? (
            <p
              role="alert"
              className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
            >
              {errorMessage}
            </p>
          ) : null}

          <button
            type="submit"
            disabled={status === "updating" || !configured}
            className="w-full rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
          >
            {status === "updating" ? "Updating password…" : "Update password"}
          </button>
        </form>
      ) : null}

      {status === "updated" ? (
        <div className="mt-5 space-y-4">
          <div
            role="status"
            className="rounded-lg border border-emerald-200 bg-[#E6F4EC] p-4 text-sm text-emerald-950 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
          >
            <p className="font-medium">Your password has been updated.</p>
            <p className="mt-1 text-xs text-emerald-800 dark:text-[#3ECF8E]">
              {sessionReady
                ? "Your Zelphi session is active and ready."
                : "You can now sign in with your new password."}
            </p>
          </div>
          <Link
            href={sessionReady ? "/overview" : "/auth"}
            className="block w-full rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-center text-sm font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
          >
            {sessionReady ? "Continue to Workspace" : "Return to Sign in"}
          </Link>
        </div>
      ) : null}
    </section>
  );
}
