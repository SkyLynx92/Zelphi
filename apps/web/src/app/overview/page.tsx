"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { ApiStatusCard } from "@/components/ApiStatusCard";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import { QuickStartAccountLink } from "@/components/QuickStartAccountLink";

type StageIconKey = "ingest" | "eda" | "clean" | "train" | "playground" | "report";

interface WorkflowStage {
  number: string;
  step: string;
  href: string;
  actionLabel: string;
  icon: StageIconKey;
  summary: string;
}

const WORKFLOW_STAGES: WorkflowStage[] = [
  {
    number: "01",
    step: "1. Ingest & Validate",
    href: "/projects",
    actionLabel: "Open Projects",
    icon: "ingest",
    summary:
      "Upload CSV or Excel datasets into private, owner-scoped storage with automatic schema detection, type inference, and instant data previews.",
  },
  {
    number: "02",
    step: "2. Profile & AI-Assisted EDA",
    href: "/datasets",
    actionLabel: "Browse Datasets",
    icon: "eda",
    summary:
      "Inspect distributions, correlations, quartiles, and time trends—paired with grounded AI insights generated strictly from computed summaries.",
  },
  {
    number: "03",
    step: "3. Clean, Preprocess & Export",
    href: "/datasets",
    actionLabel: "Configure Cleaning",
    icon: "clean",
    summary:
      "Configure deduplication, imputation, outlier handling, and feature selection, then stream human-readable Cleaned CSV exports on demand.",
  },
  {
    number: "04",
    step: "4. Train & Explain Models",
    href: "/experiments",
    actionLabel: "Open Experiments Hub",
    icon: "train",
    summary:
      "Benchmark classification and regression pipelines in Model Lab with held-out metrics, confusion matrices, and Top Feature Importances.",
  },
  {
    number: "05",
    step: "5. Interactive Inference Playground",
    href: "/playground",
    actionLabel: "Launch Playground",
    icon: "playground",
    summary:
      "Test any trained model live with auto-generated inputs, class probability bars, and Top Prediction Drivers showing what pushed each prediction.",
  },
  {
    number: "06",
    step: "6. Track, Compare & Report",
    href: "/reports",
    actionLabel: "Open Reports",
    icon: "report",
    summary:
      "Compare runs side by side in the Experiments Hub, inspect saved artifacts, and export structured PDF reports and metrics in CSV or JSON.",
  },
];

function StageIcon({ icon }: { icon: StageIconKey }) {
  const props = {
    "aria-hidden": true as const,
    viewBox: "0 0 20 20",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.75,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    className: "h-4 w-4 text-[#006239] dark:text-[#3ECF8E]",
  };

  switch (icon) {
    case "ingest":
      return (
        <svg {...props}>
          <path d="M10 13.5V4M6.5 7.5 10 4l3.5 3.5" />
          <path d="M3.75 13.5v1.75a1.5 1.5 0 0 0 1.5 1.5h9.5a1.5 1.5 0 0 0 1.5-1.5V13.5" />
        </svg>
      );
    case "eda":
      return (
        <svg {...props}>
          <path d="M3.5 15.5h13M5.5 12.5v-3M10 12.5v-6M14.5 12.5v-4.5" />
        </svg>
      );
    case "clean":
      return (
        <svg {...props}>
          <path d="M3.5 5h13l-4.75 5.6v4.65l-3.5-1.75v-2.9L3.5 5Z" />
        </svg>
      );
    case "train":
      return (
        <svg {...props}>
          <path d="M7.5 3.25h5M8.5 3.25v4.3l-4.2 6.8a1.25 1.25 0 0 0 1.07 1.9h9.26a1.25 1.25 0 0 0 1.07-1.9l-4.2-6.8v-4.3" />
          <path d="M6.3 12h7.4" />
        </svg>
      );
    case "playground":
      return (
        <svg {...props}>
          <polygon points="6.25 4.25 16 10 6.25 15.75 6.25 4.25" />
        </svg>
      );
    case "report":
      return (
        <svg {...props}>
          <path d="M5.5 2.75h6.25L15.75 6.75v10a1.5 1.5 0 0 1-1.5 1.5h-8.75a1.5 1.5 0 0 1-1.5-1.5v-12.5a1.5 1.5 0 0 1 1.5-1.5Z" />
          <path d="M11.75 2.75v4h4M7.25 10.5h5.5M7.25 13.75h4" />
        </svg>
      );
  }
}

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
        <header className="flex flex-col gap-5 border-b border-[#E4DFD3] pb-6 dark:border-[#262626] lg:flex-row lg:items-start lg:justify-between">
          <div className="min-w-0">
            <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
              Beyond Data. Into Intelligence.
            </p>
            <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
              Zelphi Workspace
            </h1>
            <p className="mt-2 max-w-2xl text-sm text-[#5E5A50] dark:text-[#898989]">
              Turn raw data into meaningful insights. Explore datasets, uncover patterns, prepare
              your data, and build machine learning models through one unified workspace.
            </p>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-3 lg:flex-col lg:items-end">
            <div className="flex items-center gap-3">
              <ApiStatusCard compact />
              <Link
                href="/projects"
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-xs font-medium text-white shadow-sm transition-colors hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
              >
                <span aria-hidden="true">+</span>
                <span>New Project</span>
              </Link>
            </div>
          </div>
        </header>

        <section aria-labelledby="workflow-heading" className="space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2
              id="workflow-heading"
              className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
            >
              End-to-End Workflow
            </h2>
            <span className="text-xs text-[#5E5A50] dark:text-[#898989]">
              Jump directly into any stage of the pipeline
            </span>
          </div>

          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {WORKFLOW_STAGES.map((stage) => (
              <Link
                key={stage.step}
                href={stage.href}
                className="group flex flex-col justify-between rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm transition-all duration-150 hover:-translate-y-0.5 hover:border-[#006239]/50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#262626] dark:bg-[#171717] dark:hover:border-[#3ECF8E]/45 dark:focus-visible:outline-[#3ECF8E]"
              >
                <div>
                  <div className="flex items-center justify-between gap-3">
                    <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] dark:border-[#2E2E2E] dark:bg-[#222222]">
                      <StageIcon icon={stage.icon} />
                    </span>
                    <span className="font-mono text-[11px] font-semibold text-[#5E5A50] dark:text-[#737373]">
                      STAGE {stage.number}
                    </span>
                  </div>
                  <h3 className="mt-3.5 text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                    {stage.step}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#5E5A50] dark:text-[#898989]">
                    {stage.summary}
                  </p>
                </div>

                <div className="mt-4 flex items-center justify-between border-t border-[#E4DFD3]/70 pt-3 text-xs font-medium text-[#006239] dark:border-[#262626] dark:text-[#3ECF8E]">
                  <span>{stage.actionLabel}</span>
                  <span
                    aria-hidden="true"
                    className="transition-transform duration-150 group-hover:translate-x-0.5"
                  >
                    →
                  </span>
                </div>
              </Link>
            ))}
          </div>
        </section>

        <section
          aria-labelledby="quickstart-heading"
          className="rounded-xl border border-[#E4DFD3] bg-[#F0ECE3]/75 p-5 dark:border-[#262626] dark:bg-[#171717]"
        >
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="max-w-2xl">
              <div className="flex items-center gap-2">
                <h2
                  id="quickstart-heading"
                  className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
                >
                  Quick-Start &amp; Sample Dataset
                </h2>
                <span className="rounded bg-[#FCFBF8] px-2 py-0.5 font-mono text-[11px] text-[#5E5A50] dark:bg-[#222222] dark:text-[#898989]">
                  40 rows · CSV
                </span>
              </div>
              <p className="mt-1 text-xs leading-relaxed text-[#5E5A50] dark:text-[#898989]">
                New to Zelphi? Download the synthetic customer churn CSV below, create a project,
                and follow the guided pipeline from profiling through live Playground inference and
                PDF reporting.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <a
                href="/sample-datasets/customer_churn_demo.csv"
                download="customer_churn_demo.csv"
                className="rounded-lg border border-emerald-200 bg-[#E6F4EC] px-3.5 py-2 text-xs font-semibold text-emerald-900 transition-colors hover:bg-[#D5ECDF] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#006239]/25"
              >
                Download Sample CSV (customer_churn_demo.csv)
              </a>
              <QuickStartAccountLink />
            </div>
          </div>
        </section>
      </div>
    </AppShell>
  );
}
