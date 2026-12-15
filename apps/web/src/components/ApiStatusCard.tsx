"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, fetchApiHealth, isTransientServerStatus } from "@/lib/api";

const HEALTH_TIMEOUT_MS = 10_000;
const WAKE_HINT_DELAY_MS = 3_000;
const WAKE_RETRY_INTERVAL_MS = 4_500;
const MAX_WAKE_WINDOW_MS = 75_000;

type HealthState = "loading" | "waking" | "connected" | "error";

function isTransientHealthError(error: unknown, timedOut: boolean): boolean {
  if (timedOut) {
    return true;
  }
  if (error instanceof DOMException && error.name === "AbortError") {
    return true;
  }
  if (error instanceof TypeError) {
    return true;
  }
  if (error instanceof ApiError && isTransientServerStatus(error.status)) {
    return true;
  }
  return false;
}

function sleepWithAbort(ms: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve(false);
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(true);
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve(false);
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export function ApiStatusCard({ compact = false }: { compact?: boolean } = {}) {
  const [state, setState] = useState<HealthState>("loading");
  const activeControllerRef = useRef<AbortController | null>(null);

  const checkHealth = useCallback(async (externalSignal?: AbortSignal) => {
    activeControllerRef.current?.abort();
    const loopController = new AbortController();
    activeControllerRef.current = loopController;

    const handleExternalAbort = () => {
      loopController.abort();
    };
    if (externalSignal) {
      if (externalSignal.aborted) {
        return;
      }
      externalSignal.addEventListener("abort", handleExternalAbort, { once: true });
    }

    const loopSignal = loopController.signal;
    const wakeStartedAt = Date.now();
    setState("loading");

    const wakeHintTimer = window.setTimeout(() => {
      if (!loopSignal.aborted) {
        setState((prev) => (prev === "loading" ? "waking" : prev));
      }
    }, WAKE_HINT_DELAY_MS);

    try {
      while (!loopSignal.aborted) {
        const attemptController = new AbortController();
        let timedOut = false;
        const timeoutId = window.setTimeout(() => {
          timedOut = true;
          attemptController.abort();
        }, HEALTH_TIMEOUT_MS);

        const handleLoopAbort = () => {
          attemptController.abort();
        };
        loopSignal.addEventListener("abort", handleLoopAbort, { once: true });

        try {
          await fetchApiHealth(attemptController.signal);
          if (loopSignal.aborted) {
            return;
          }
          window.clearTimeout(wakeHintTimer);
          setState("connected");
          return;
        } catch (error) {
          if (loopSignal.aborted) {
            return;
          }
          const elapsedMs = Date.now() - wakeStartedAt;
          if (isTransientHealthError(error, timedOut) && elapsedMs < MAX_WAKE_WINDOW_MS) {
            setState("waking");
            const remainingBudget = MAX_WAKE_WINDOW_MS - elapsedMs;
            const waitMs = Math.min(WAKE_RETRY_INTERVAL_MS, remainingBudget);
            if (waitMs > 0) {
              const continued = await sleepWithAbort(waitMs, loopSignal);
              if (!continued || loopSignal.aborted) {
                return;
              }
              continue;
            }
          }

          window.clearTimeout(wakeHintTimer);
          const reportedError = timedOut
            ? new Error(`API health check timed out after ${HEALTH_TIMEOUT_MS}ms.`)
            : error;
          console.error("[Zelphi] API health check failed:", reportedError);
          setState("error");
          return;
        } finally {
          window.clearTimeout(timeoutId);
          loopSignal.removeEventListener("abort", handleLoopAbort);
        }
      }
    } finally {
      window.clearTimeout(wakeHintTimer);
      externalSignal?.removeEventListener("abort", handleExternalAbort);
      if (activeControllerRef.current === loopController) {
        activeControllerRef.current = null;
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void checkHealth(controller.signal);
    return () => {
      controller.abort();
      activeControllerRef.current?.abort();
    };
  }, [checkHealth]);

  const unavailableMessage =
    process.env.NODE_ENV === "production"
      ? "Zelphi is temporarily unavailable. Please try again shortly."
      : "We're having trouble connecting to the Zelphi service right now. Please try again in a moment.";

  const statusPillClass =
    state === "connected"
      ? "border-emerald-200 bg-[#E6F4EC] text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
      : state === "loading" || state === "waking"
        ? "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-800/60 dark:bg-amber-950/40 dark:text-amber-300"
        : "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-800/70 dark:bg-rose-950/50 dark:text-rose-300";

  const statusDotClass =
    state === "connected"
      ? "bg-[#006239] dark:bg-[#3ECF8E]"
      : state === "waking"
        ? "animate-pulse bg-amber-500 dark:bg-amber-400"
        : state === "loading"
          ? "bg-amber-500 dark:bg-amber-400"
          : "bg-rose-600 dark:bg-rose-400";

  const statusLabel =
    state === "connected"
      ? "Connected"
      : state === "waking"
        ? "Waking up..."
        : state === "loading"
          ? "Connecting..."
          : "Disconnected";

  if (compact) {
    return (
      <div className="flex flex-col items-start gap-1.5 sm:items-end">
        <div
          aria-label="Backend connection status"
          className="inline-flex items-center gap-2 rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-1.5 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
        >
          <span
            aria-live="polite"
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${statusPillClass}`}
          >
            <span
              aria-hidden="true"
              className={`inline-block h-2 w-2 rounded-full ${statusDotClass}`}
            />
            <span>{statusLabel}</span>
          </span>
          <span aria-hidden="true" className="h-3.5 w-px bg-[#E4DFD3] dark:bg-[#2E2E2E]" />
          <button
            type="button"
            disabled={state === "loading"}
            onClick={() => void checkHealth()}
            className="text-xs font-medium text-[#5E5A50] transition-colors hover:text-[#1F1E1B] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] disabled:cursor-not-allowed disabled:opacity-60 dark:text-[#A1A1A1] dark:hover:text-[#EDEDED] dark:focus-visible:outline-[#3ECF8E]"
          >
            {state === "loading" ? "Refreshing..." : state === "waking" ? "Waking..." : "Refresh"}
          </button>
        </div>

        {state === "waking" ? (
          <p role="status" className="text-xs text-amber-800 dark:text-amber-300">
            Waking up analysis server...
          </p>
        ) : null}

        {state === "error" ? (
          <p role="alert" className="text-xs text-rose-700 dark:text-rose-300 sm:text-right">
            {unavailableMessage}
          </p>
        ) : null}
      </div>
    );
  }

  return (
    <section
      aria-labelledby="api-status-heading"
      className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] px-5 py-3.5 shadow-sm dark:border-[#232323] dark:bg-[#171717]"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-3">
            <h2
              id="api-status-heading"
              className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
            >
              Connection
            </h2>
            <span
              aria-live="polite"
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${statusPillClass}`}
            >
              <span
                aria-hidden="true"
                className={`inline-block h-2 w-2 rounded-full ${statusDotClass}`}
              />
              <span>{statusLabel}</span>
            </span>
          </div>

          {state === "waking" ? (
            <p role="status" className="mt-1.5 text-xs text-amber-800 dark:text-amber-300">
              Waking up analysis server...
            </p>
          ) : null}

          {state === "error" ? (
            <p role="alert" className="mt-1.5 text-xs text-rose-700 dark:text-rose-300">
              {unavailableMessage}
            </p>
          ) : null}
        </div>

        <button
          type="button"
          disabled={state === "loading"}
          onClick={() => void checkHealth()}
          className="shrink-0 rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] disabled:cursor-not-allowed disabled:opacity-60 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C] dark:focus-visible:outline-[#3ECF8E]"
        >
          {state === "loading" ? "Refreshing..." : state === "waking" ? "Waking..." : "Refresh"}
        </button>
      </div>
    </section>
  );
}
