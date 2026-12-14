"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent } from "react";

import { useAuth, type OAuthProvider } from "@/components/AuthProvider";
import { parseAuthConfirmParams } from "@/lib/authRedirect";
import { getPasswordResetRedirectUrl, getSupabaseBrowserClient } from "@/lib/supabase";

type AuthMode = "signin" | "signup" | "forgot";

export function AuthForm() {
  const router = useRouter();
  const {
    user,
    loading,
    configured,
    sessionMessage,
    clearSessionMessage,
    signIn,
    signUp,
    signInWithOAuth,
    resendConfirmation,
    signOut,
  } = useAuth();

  const [mode, setMode] = useState<AuthMode>("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [oauthLoading, setOauthLoading] = useState<OAuthProvider | null>(null);
  const [resending, setResending] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const [pendingConfirmationEmail, setPendingConfirmationEmail] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);

  useEffect(() => {
    if (typeof window === "undefined") {
      return;
    }
    const parsed = parseAuthConfirmParams(window.location.search, window.location.hash);
    if (parsed.mode === "error") {
      setErrorMessage(parsed.friendlyMessage);
    }
  }, []);

  async function handleSignOut() {
    setSigningOut(true);
    try {
      await signOut();
    } finally {
      setSigningOut(false);
    }
  }

  async function handleResendConfirmation() {
    const targetEmail = (pendingConfirmationEmail ?? email).trim();
    if (!targetEmail) {
      setErrorMessage("Please enter your email address first.");
      return;
    }
    if (!resendConfirmation) {
      setErrorMessage("Confirmation resend is unavailable right now.");
      return;
    }
    setErrorMessage(null);
    setInfoMessage(null);
    setResending(true);
    try {
      const result = await resendConfirmation(targetEmail);
      if (result.error) {
        setErrorMessage(result.error);
        return;
      }
      setInfoMessage(`Confirmation email sent to ${targetEmail}. Check your inbox and spam folder.`);
    } finally {
      setResending(false);
    }
  }

  async function handleOAuthSignIn(provider: OAuthProvider) {
    setErrorMessage(null);
    setInfoMessage(null);
    setPendingConfirmationEmail(null);
    if (!signInWithOAuth) {
      setErrorMessage("OAuth sign-in is unavailable right now.");
      return;
    }
    setOauthLoading(provider);
    try {
      const result = await signInWithOAuth(provider);
      if (result.error) {
        setErrorMessage(result.error);
      }
    } finally {
      setOauthLoading(null);
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setErrorMessage(null);
    setInfoMessage(null);
    setPendingConfirmationEmail(null);
    clearSessionMessage?.();

    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      setErrorMessage("Please enter your email address.");
      return;
    }

    if (mode === "forgot") {
      if (!configured) {
        setErrorMessage("Supabase authentication is not configured.");
        return;
      }
      setSubmitting(true);
      try {
        const client = getSupabaseBrowserClient();
        const { error } = await client.auth.resetPasswordForEmail(trimmedEmail, {
          redirectTo: getPasswordResetRedirectUrl(),
        });
        if (error) {
          setErrorMessage(error.message);
          return;
        }
        setInfoMessage(
          "If an account exists for that email, a password reset link has been sent. Check your inbox.",
        );
      } finally {
        setSubmitting(false);
      }
      return;
    }

    if (password.length < 6) {
      setErrorMessage("Password must be at least 6 characters.");
      return;
    }

    setSubmitting(true);
    try {
      if (mode === "signin") {
        const result = await signIn(trimmedEmail, password);
        if (result.error) {
          setErrorMessage(result.error);
          return;
        }
        router.push("/projects");
      } else {
        const result = await signUp(trimmedEmail, password, displayName);
        if (result.error) {
          setErrorMessage(result.error);
          return;
        }
        if (result.requiresEmailConfirmation) {
          setPendingConfirmationEmail(trimmedEmail);
          setInfoMessage(
            "Check your email to confirm your address before signing in. If you already have a Zelphi account with this email, sign in instead.",
          );
        } else {
          router.push("/projects");
        }
      }
    } finally {
      setSubmitting(false);
    }
  }

  if (loading) {
    return (
      <section className="mx-auto max-w-md rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 text-sm text-[#5E5A50] shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
        Checking session…
      </section>
    );
  }

  if (user) {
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
          <h1 className="text-xl font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">Account</h1>
          <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
            Your Zelphi session is active.
          </p>
        </div>

        <div className="mt-4 rounded-lg border border-emerald-200 bg-[#E6F4EC] p-4 text-sm text-emerald-950 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
          <p className="text-xs text-emerald-800 dark:text-[#3ECF8E]">Signed in as</p>
          <p className="mt-0.5 truncate font-medium">{user.email ?? user.id}</p>
        </div>

        <div className="mt-5 flex flex-wrap gap-3">
          <Link
            href="/overview"
            className="flex-1 rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-center text-sm font-medium text-white hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
          >
            Return to Workspace
          </Link>
          <button
            type="button"
            disabled={signingOut}
            onClick={() => void handleSignOut()}
            className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-4 py-2 text-sm font-medium text-[#5E5A50] hover:bg-[#F0ECE3] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C] dark:focus-visible:outline-[#3ECF8E]"
          >
            {signingOut ? "Signing out…" : "Sign out"}
          </button>
        </div>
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
          {mode === "signin"
            ? "Sign in to Zelphi"
            : mode === "signup"
              ? "Create your Zelphi account"
              : "Reset your password"}
        </h1>
        <p className="mt-1 text-sm text-[#5E5A50] dark:text-[#898989]">
          {mode === "forgot"
            ? "Enter your email address and we'll send you a link to set a new password."
            : "Access your private projects and analyses."}
        </p>
      </div>

      {!configured ? (
        <div
          role="alert"
          className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-950 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200"
        >
          <p className="font-medium">Supabase environment variables not configured</p>
          <p className="mt-1 text-xs text-amber-900 dark:text-amber-300">
            Set{" "}
            <code className="rounded bg-amber-100 px-1 py-0.5 dark:bg-amber-900/70 dark:text-amber-100">
              NEXT_PUBLIC_SUPABASE_URL
            </code>{" "}
            and{" "}
            <code className="rounded bg-amber-100 px-1 py-0.5 dark:bg-amber-900/70 dark:text-amber-100">
              NEXT_PUBLIC_SUPABASE_ANON_KEY
            </code>{" "}
            in your local environment file to enable authentication.
          </p>
        </div>
      ) : null}

      {mode !== "forgot" ? (
        <>
          <div
            className="mt-4 flex gap-1 rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-1 dark:border-[#2A2A2A] dark:bg-[#232323]"
            role="tablist"
            aria-label="Auth mode"
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === "signin"}
              onClick={() => {
                setMode("signin");
                setErrorMessage(null);
                setInfoMessage(null);
              }}
              className={`flex-1 rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:focus-visible:outline-[#3ECF8E] ${
                mode === "signin"
                  ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                  : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
              }`}
            >
              Sign in
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "signup"}
              onClick={() => {
                setMode("signup");
                setErrorMessage(null);
                setInfoMessage(null);
              }}
              className={`flex-1 rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:focus-visible:outline-[#3ECF8E] ${
                mode === "signup"
                  ? "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm"
                  : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
              }`}
            >
              Sign up
            </button>
          </div>

          <div className="mt-4 space-y-2.5">
            <button
              type="button"
              disabled={submitting || oauthLoading !== null || !configured}
              onClick={() => void handleOAuthSignIn("github")}
              className="flex w-full items-center justify-center gap-2.5 rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-4 py-2 text-sm font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C] dark:focus-visible:outline-[#3ECF8E]"
            >
              <svg
                aria-hidden="true"
                viewBox="0 0 24 24"
                fill="currentColor"
                className="h-4 w-4 shrink-0"
              >
                <path
                  fillRule="evenodd"
                  clipRule="evenodd"
                  d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z"
                />
              </svg>
              <span>
                {oauthLoading === "github" ? "Redirecting to GitHub…" : "Continue with GitHub"}
              </span>
            </button>
          </div>

          <div className="my-4 flex items-center gap-3">
            <div className="h-px flex-1 bg-[#E4DFD3] dark:bg-[#232323]" />
            <span className="text-xs font-medium text-[#5E5A50] dark:text-[#898989]">
              or continue with email
            </span>
            <div className="h-px flex-1 bg-[#E4DFD3] dark:bg-[#232323]" />
          </div>
        </>
      ) : null}

      <form
        onSubmit={(e) => void handleSubmit(e)}
        noValidate
        className={mode === "forgot" ? "mt-5 space-y-4" : "space-y-4"}
      >
        {mode === "signup" ? (
          <div>
            <label
              htmlFor="auth-display-name"
              className="block text-sm font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Display name (optional)
            </label>
            <input
              id="auth-display-name"
              name="displayName"
              type="text"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder="Ada Lovelace"
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none focus:ring-1 focus:ring-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989] dark:focus:border-[#3ECF8E] dark:focus:ring-[#3ECF8E]"
            />
          </div>
        ) : null}

        <div>
          <label
            htmlFor="auth-email"
            className="block text-sm font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
          >
            Email
          </label>
          <input
            id="auth-email"
            name="email"
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
            className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none focus:ring-1 focus:ring-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989] dark:focus:border-[#3ECF8E] dark:focus:ring-[#3ECF8E]"
          />
        </div>

        {mode !== "forgot" ? (
          <div>
            <div className="flex items-center justify-between">
              <label
                htmlFor="auth-password"
                className="block text-sm font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                Password
              </label>
              {mode === "signin" ? (
                <button
                  type="button"
                  onClick={() => {
                    setMode("forgot");
                    setErrorMessage(null);
                    setInfoMessage(null);
                    setPendingConfirmationEmail(null);
                    clearSessionMessage?.();
                  }}
                  className="text-xs font-medium text-[#006239] hover:underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:text-[#3ECF8E] dark:focus-visible:outline-[#3ECF8E]"
                >
                  Forgot password?
                </button>
              ) : null}
            </div>
            <input
              id="auth-password"
              name="password"
              type="password"
              autoComplete={mode === "signin" ? "current-password" : "new-password"}
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-2 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 focus:border-[#006239] focus:outline-none focus:ring-1 focus:ring-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989] dark:focus:border-[#3ECF8E] dark:focus:ring-[#3ECF8E]"
            />
          </div>
        ) : null}

        {errorMessage || sessionMessage ? (
          <p
            role="alert"
            className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
          >
            {errorMessage ?? sessionMessage}
          </p>
        ) : null}

        {infoMessage ? (
          <div
            role="status"
            className="rounded-lg border border-emerald-200 bg-[#E6F4EC] px-3 py-2 text-sm text-emerald-900 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
          >
            <p>{infoMessage}</p>
            {pendingConfirmationEmail ? (
              <div className="mt-2 flex flex-wrap items-center gap-3">
                {resendConfirmation ? (
                  <button
                    type="button"
                    disabled={resending || !configured}
                    onClick={() => void handleResendConfirmation()}
                    className="text-xs font-medium text-emerald-950 underline hover:no-underline disabled:cursor-not-allowed disabled:opacity-50 dark:text-[#3ECF8E]"
                  >
                    {resending ? "Sending confirmation email…" : "Resend confirmation email"}
                  </button>
                ) : null}
                <button
                  type="button"
                  onClick={() => {
                    setMode("signin");
                    setErrorMessage(null);
                    setInfoMessage(null);
                    setPendingConfirmationEmail(null);
                  }}
                  className="text-xs font-medium text-emerald-950 underline hover:no-underline dark:text-[#3ECF8E]"
                >
                  Switch to sign in
                </button>
              </div>
            ) : null}
          </div>
        ) : null}

        <button
          type="submit"
          disabled={submitting || oauthLoading !== null || !configured}
          className="w-full rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
        >
          {submitting
            ? mode === "signin"
              ? "Signing in…"
              : mode === "signup"
                ? "Creating account…"
                : "Sending reset link…"
            : mode === "signin"
              ? "Sign in"
              : mode === "signup"
                ? "Create account"
                : "Send reset link"}
        </button>

        {mode === "forgot" ? (
          <button
            type="button"
            onClick={() => {
              setMode("signin");
              setErrorMessage(null);
              setInfoMessage(null);
              clearSessionMessage?.();
            }}
            className="w-full rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-4 py-2 text-sm font-medium text-[#5E5A50] hover:bg-[#F0ECE3] hover:text-[#1F1E1B] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C] dark:focus-visible:outline-[#3ECF8E]"
          >
            ← Back to sign in
          </button>
        ) : null}
      </form>
    </section>
  );
}
