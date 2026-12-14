"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { ApiStatusCard } from "@/components/ApiStatusCard";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import { QuickStartAccountLink } from "@/components/QuickStartAccountLink";

const WORKFLOW_STAGES = [
  {
    step: "1. Ingest & Validate",
    summary:
      "Upload CSV or Excel datasets into private, owner-scoped storage with automatic schema detection, type inference, and instant data previews.",
  },
  {
    step: "2. Profile & AI-Assisted EDA",
    summary:
      "Inspect distributions, correlations, quartiles, and time trends—paired with grounded AI insights generated strictly from computed summaries.",
  },
  {
    step: "3. Clean, Preprocess & Export",
    summary:
      "Configure deduplication, imputation, outlier handling, and feature selection, then stream human-readable Cleaned CSV exports on demand.",
  },
  {
    step: "4. Train & Explain Models",
    summary:
      "Benchmark classification and regression pipelines in Model Lab with held-out metrics, confusion matrices, and Top Feature Importances.",
  },
  {
    step: "5. Interactive Inference Playground",
    summary:
      "Test any trained model live with auto-generated inputs, class probability bars, and Top Prediction Drivers showing what pushed each prediction.",
  },
  {
    step: "6. Track, Compare & Report",
    summary:
      "Compare runs side by side in the Experiments Hub, inspect saved artifacts, and export structured PDF reports and metrics in CSV or JSON.",
  },
];

export default function OverviewPage() {
  const router = useRouter();
  const { user, loading } = useAuth();

  useEffect(() => {
    if (!loading && !user) {
      router.replace("/auth");
    }
  }, [loading, user, router]);

  if (loading || !user) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#F5F2EB] px-4 py-12 text-sm text-[#5E5A50] dark:bg-[#121212] dark:text-[#898989]">
        {loading ? "Checking session…" : "Redirecting to sign in…"}
      </div>
    );
  }

  return (
    <AppShell>
      <div className="space-y-8">
        <header className="border-b border-[#E4DFD3] pb-6 dark:border-[#2A2A2A]">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
              Beyond Data. Into Intelligence.
            </p>
            <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
              Zelphi Workspace
            </h1>
            <p className="mt-2 max-w-3xl text-sm text-[#5E5A50] dark:text-[#898989]">
              Turn raw data into meaningful insights. Explore datasets, uncover patterns, prepare
              your data, and build machine learning models through one unified workspace.
            </p>
          </div>
        </header>

        <ApiStatusCard />

        <section
          aria-labelledby="quickstart-heading"
          className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]"
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <h2
                id="quickstart-heading"
                className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
              >
                Quick-Start &amp; Sample Dataset
              </h2>
              <p className="mt-1 max-w-2xl text-sm text-[#5E5A50] dark:text-[#898989]">
                New to Zelphi? Download the 40-row synthetic customer churn CSV below, create a
                project, and follow the guided pipeline from profiling through live Playground
                inference and PDF reporting.
              </p>
            </div>
            <a
              href="/sample-datasets/customer_churn_demo.csv"
              download="customer_churn_demo.csv"
              className="rounded-lg border border-emerald-200 bg-[#E6F4EC] px-4 py-2 text-xs font-semibold text-emerald-900 hover:bg-[#D5ECDF] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#006239]/25"
            >
              Download Sample CSV (customer_churn_demo.csv)
            </a>
          </div>

          <div className="mt-4 flex flex-wrap gap-3">
            <Link
              href="/projects"
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
            >
              Open Projects
            </Link>
            <Link
              href="/datasets"
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
            >
              Browse Datasets
            </Link>
            <Link
              href="/experiments"
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
            >
              Experiments Hub
            </Link>
            <Link
              href="/reports"
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white hover:bg-[#004F2E] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
            >
              Open Reports &amp; Exports
            </Link>
            <QuickStartAccountLink />
          </div>
        </section>

        <section aria-labelledby="workflow-heading" className="space-y-4">
          <h2
            id="workflow-heading"
            className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
          >
            End-to-End Workflow
          </h2>
          <div className="grid gap-4 md:grid-cols-2">
            {WORKFLOW_STAGES.map((stage) => (
              <article
                key={stage.step}
                className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#232323] dark:bg-[#171717]"
              >
                <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                  {stage.step}
                </h3>
                <p className="mt-2 text-sm text-[#5E5A50] dark:text-[#898989]">{stage.summary}</p>
              </article>
            ))}
          </div>
        </section>
      </div>
    </AppShell>
  );
}
