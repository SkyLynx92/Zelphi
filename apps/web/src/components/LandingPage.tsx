"use client";

import Link from "next/link";
import { type MouseEvent } from "react";

import { useAuth } from "@/components/AuthProvider";
import { ThemeSegmentedControl } from "@/components/ThemeSegmentedControl";

const PIPELINE_STEPS = [
  { step: "1. Ingest", detail: "CSV & Excel validation" },
  { step: "2. Profile & EDA", detail: "Stats & grounded AI" },
  { step: "3. Clean", detail: "Impute, clip & export" },
  { step: "4. Train & Cluster", detail: "CV models & 2D SVD" },
  { step: "5. Playground", detail: "Single-row & batch CSV" },
  { step: "6. Report", detail: "Drivers & PDF export" },
];

const CAPABILITIES = [
  {
    tag: "Profiling & EDA",
    title: "Automated Profiling & Grounded AI EDA",
    description:
      "Inspect column distributions, correlations, quartiles, and time trends automatically—paired with AI summaries grounded strictly in computed statistics.",
  },
  {
    tag: "Preprocessing",
    title: "Leak-Free Preprocessing & Cleaned CSV Export",
    description:
      "Configure deduplication, numeric and categorical imputation, IQR outlier handling, and feature selection, then stream human-readable Cleaned CSV files on demand.",
  },
  {
    tag: "Supervised ML",
    title: "8 Bounded ML Models + 3/5-Fold Cross-Validation",
    description:
      "Benchmark classification and regression estimators side by side with held-out evaluation metrics and optional 3-fold or 5-fold cross-validation.",
  },
  {
    tag: "Unsupervised",
    title: "Unsupervised Clustering (MiniBatchKMeans + 2D SVD)",
    description:
      "Discover latent customer or record segments with fixed or Auto (k=2–6) MiniBatchKMeans, silhouette scoring, and interactive 2D TruncatedSVD projections.",
  },
  {
    tag: "Inference",
    title: "Live Playground (Single-Row & Batch CSV up to 5,000 rows)",
    description:
      "Score individual records via auto-generated forms with probability bars, or upload batch CSV files up to 5,000 rows for chunked prediction downloads.",
  },
  {
    tag: "Explainability",
    title: "Explainability & Printable PDF Reports",
    description:
      "Surface Top Feature Importances and local Top Prediction Drivers for every prediction, and export structured PDF reports alongside CSV and JSON artifacts.",
  },
];

const ARCHITECTURE_PILLARS = [
  {
    label: "Methodology",
    title: "Leak-Free by Default",
    description:
      "All imputation, scaling, encoding, and cross-validation transformers are fitted strictly on training folds so held-out metrics stay honest.",
  },
  {
    label: "AI Guardrails",
    title: "Privacy-First AI",
    description:
      "Only compact computed summaries, schemas, and aggregate metrics are sent to LLM providers—never raw dataset rows.",
  },
  {
    label: "Security",
    title: "Owner-Scoped Isolation",
    description:
      "Every project, dataset, model artifact, and PDF report lives behind private storage buckets and per-user Supabase Row Level Security.",
  },
];

const PREVIEW_MODELS = [
  { name: "HistGradientBoosting", f1: "0.892", cv: "0.884 ± 0.018", best: true },
  { name: "Random Forest", f1: "0.874", cv: "0.869 ± 0.021", best: false },
  { name: "Extra Trees", f1: "0.861", cv: "0.855 ± 0.024", best: false },
  { name: "Logistic Regression", f1: "0.818", cv: "0.812 ± 0.019", best: false },
];

const CLUSTER_POINTS = [
  { cx: 52, cy: 102, color: "#10B981" },
  { cx: 68, cy: 90, color: "#10B981" },
  { cx: 44, cy: 84, color: "#10B981" },
  { cx: 76, cy: 108, color: "#10B981" },
  { cx: 61, cy: 112, color: "#10B981" },
  { cx: 146, cy: 38, color: "#EAB308" },
  { cx: 162, cy: 48, color: "#EAB308" },
  { cx: 138, cy: 54, color: "#EAB308" },
  { cx: 174, cy: 34, color: "#EAB308" },
  { cx: 155, cy: 28, color: "#EAB308" },
  { cx: 234, cy: 82, color: "#38BDF8" },
  { cx: 250, cy: 96, color: "#38BDF8" },
  { cx: 222, cy: 98, color: "#38BDF8" },
  { cx: 258, cy: 74, color: "#38BDF8" },
  { cx: 242, cy: 110, color: "#38BDF8" },
];

export function LandingPage() {
  const { user, loading } = useAuth();
  const isAuthenticated = !loading && Boolean(user);

  function getScrollBehavior(): ScrollBehavior {
    if (
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches
    ) {
      return "auto";
    }
    return "smooth";
  }

  function handleSectionScroll(event: MouseEvent<HTMLAnchorElement>, sectionId: string) {
    event.preventDefault();
    const target = document.getElementById(sectionId);
    if (target) {
      target.scrollIntoView({ behavior: getScrollBehavior(), block: "start" });
    }
    window.history.replaceState(null, "", `#${sectionId}`);
  }

  function handleBrandClick(event: MouseEvent<HTMLAnchorElement>) {
    event.preventDefault();
    window.scrollTo({ top: 0, behavior: getScrollBehavior() });
    window.history.replaceState(null, "", "/");
  }

  return (
    <div className="min-h-screen bg-[#F5F2EB] text-[#1F1E1B] dark:bg-[#121212] dark:text-[#EDEDED]">
      <header className="sticky top-0 z-30 border-b border-[#E4DFD3] bg-[#F5F2EB]/90 backdrop-blur dark:border-[#262626] dark:bg-[#121212]/90">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-6 py-3.5 lg:px-10">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              onClick={handleBrandClick}
              className="flex items-center gap-2.5 rounded-lg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:focus-visible:outline-[#3ECF8E]"
            >
              <img
                src="/brand/zelphi-logo.png"
                alt="Zelphi logo"
                width={32}
                height={32}
                className="h-8 w-8 shrink-0 rounded-lg bg-black object-contain"
              />
              <span className="text-base font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]">
                Zelphi
              </span>
            </Link>
            <span className="rounded-md bg-[#F0ECE3] px-2 py-0.5 text-xs font-medium text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
              v1.1.0
            </span>
          </div>

          <nav
            aria-label="Landing navigation"
            className="hidden items-center gap-6 text-sm font-medium text-[#5E5A50] dark:text-[#898989] md:flex"
          >
            <a
              href="#pipeline"
              onClick={(event) => handleSectionScroll(event, "pipeline")}
              className="transition-colors hover:text-[#1F1E1B] dark:hover:text-white"
            >
              Pipeline
            </a>
            <a
              href="#capabilities"
              onClick={(event) => handleSectionScroll(event, "capabilities")}
              className="transition-colors hover:text-[#1F1E1B] dark:hover:text-white"
            >
              Capabilities
            </a>
            <a
              href="#architecture"
              onClick={(event) => handleSectionScroll(event, "architecture")}
              className="transition-colors hover:text-[#1F1E1B] dark:hover:text-white"
            >
              Architecture
            </a>
          </nav>

          <div className="flex items-center gap-2.5">
            <ThemeSegmentedControl compact />
            {isAuthenticated ? (
              <Link
                href="/overview"
                className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
              >
                Open Workspace
              </Link>
            ) : (
              <>
                <Link
                  href="/auth"
                  className="hidden rounded-lg px-3 py-1.5 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] hover:text-[#1F1E1B] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:text-[#898989] dark:hover:bg-[#1F1F1F] dark:hover:text-white dark:focus-visible:outline-[#3ECF8E] sm:inline-block"
                >
                  Sign in
                </Link>
                <Link
                  href="/auth"
                  className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
                >
                  Get Started
                </Link>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-20 px-6 py-12 lg:px-10 lg:py-16">
        <section className="grid items-center gap-10 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-6">
            <p className="text-xs font-semibold uppercase tracking-widest text-[#006239] dark:text-[#3ECF8E]">
              BEYOND DATA. INTO INTELLIGENCE.
            </p>
            <h1 className="text-3xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED] sm:text-4xl lg:text-5xl">
              From raw tabular data to explainable ML intelligence.
            </h1>
            <p className="max-w-xl text-base leading-relaxed text-[#5E5A50] dark:text-[#898989]">
              Profile datasets, uncover correlations with grounded AI EDA, clean features without
              data leakage, benchmark models with cross-validation, cluster segments, and run live
              predictions in one unified workspace.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                href={isAuthenticated ? "/overview" : "/auth"}
                className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
              >
                {isAuthenticated ? "Launch Workspace" : "Get Started"}
              </Link>
              <a
                href="#capabilities"
                onClick={(event) => handleSectionScroll(event, "capabilities")}
                className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-5 py-2.5 text-sm font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C] dark:focus-visible:outline-[#3ECF8E]"
              >
                Explore Capabilities
              </a>
            </div>
          </div>

          <div className="lg:col-span-6">
            <div className="overflow-hidden rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <div className="flex items-center justify-between border-b border-[#E4DFD3] bg-[#F0ECE3] px-4 py-2.5 dark:border-[#262626] dark:bg-[#232323]">
                <div className="flex items-center gap-2 text-xs font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                  <span className="h-2 w-2 rounded-full bg-[#006239] dark:bg-[#3ECF8E]" />
                  <span>Model Lab · customer_churn_demo.csv</span>
                </div>
                <span className="rounded-full border border-emerald-200 bg-[#E6F4EC] px-2.5 py-0.5 text-[11px] font-semibold text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/25 dark:text-[#3ECF8E]">
                  5-Fold CV
                </span>
              </div>

              <div className="space-y-4 p-4 sm:p-5">
                <div className="overflow-hidden rounded-xl border border-[#E4DFD3] dark:border-[#262626]">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[#F0ECE3] text-[11px] uppercase tracking-wider text-[#5E5A50] dark:bg-[#232323] dark:text-[#898989]">
                      <tr>
                        <th className="px-3 py-2 font-medium">Estimator</th>
                        <th className="px-3 py-2 font-medium">Test F1</th>
                        <th className="px-3 py-2 font-medium">5-Fold CV</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E4DFD3] dark:divide-[#262626]">
                      {PREVIEW_MODELS.map((model) => (
                        <tr
                          key={model.name}
                          className={
                            model.best
                              ? "bg-[#E6F4EC]/70 dark:bg-[#006239]/15"
                              : "bg-[#FCFBF8] dark:bg-[#171717]"
                          }
                        >
                          <td className="px-3 py-2 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                            <span className="inline-flex items-center gap-2">
                              <span>{model.name}</span>
                              {model.best ? (
                                <span className="rounded bg-[#006239] px-1.5 py-0.5 text-[10px] font-semibold text-white dark:bg-[#3ECF8E] dark:text-[#121212]">
                                  Best
                                </span>
                              ) : null}
                            </span>
                          </td>
                          <td className="px-3 py-2 font-mono text-[#1F1E1B] dark:text-[#EDEDED]">
                            {model.f1}
                          </td>
                          <td className="px-3 py-2 font-mono text-[#5E5A50] dark:text-[#A1A1A1]">
                            {model.cv}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-3.5 dark:border-[#262626] dark:bg-[#121212]">
                  <div className="mb-2 flex items-center justify-between text-xs">
                    <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                      2D Cluster Projection (TruncatedSVD)
                    </span>
                    <span className="font-mono text-[11px] text-[#006239] dark:text-[#3ECF8E]">
                      k = 3 · Silhouette 0.64
                    </span>
                  </div>
                  <svg
                    viewBox="0 0 300 130"
                    role="img"
                    aria-label="Preview of 2D SVD cluster projection scatter plot"
                    className="h-32 w-full"
                  >
                    <line
                      x1="28"
                      y1="20"
                      x2="28"
                      y2="116"
                      stroke="currentColor"
                      className="text-[#D6D0C2] dark:text-[#2A2A2A]"
                      strokeWidth="1"
                    />
                    <line
                      x1="28"
                      y1="116"
                      x2="286"
                      y2="116"
                      stroke="currentColor"
                      className="text-[#D6D0C2] dark:text-[#2A2A2A]"
                      strokeWidth="1"
                    />
                    <line
                      x1="28"
                      y1="68"
                      x2="286"
                      y2="68"
                      stroke="currentColor"
                      strokeDasharray="3 3"
                      className="text-[#E4DFD3] dark:text-[#232323]"
                      strokeWidth="1"
                    />
                    <line
                      x1="157"
                      y1="20"
                      x2="157"
                      y2="116"
                      stroke="currentColor"
                      strokeDasharray="3 3"
                      className="text-[#E4DFD3] dark:text-[#232323]"
                      strokeWidth="1"
                    />
                    {CLUSTER_POINTS.map((point, index) => (
                      <circle
                        key={index}
                        cx={point.cx}
                        cy={point.cy}
                        r={4.5}
                        fill={point.color}
                        fillOpacity={0.9}
                      />
                    ))}
                    <text
                      x="157"
                      y="128"
                      textAnchor="middle"
                      fill="currentColor"
                      fontSize="9"
                      className="text-[#5E5A50] dark:text-[#898989]"
                    >
                      SVD 1
                    </text>
                    <text
                      x="14"
                      y="68"
                      textAnchor="middle"
                      fill="currentColor"
                      fontSize="9"
                      className="text-[#5E5A50] dark:text-[#898989]"
                      transform="rotate(-90 14 68)"
                    >
                      SVD 2
                    </text>
                  </svg>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section id="pipeline" aria-labelledby="pipeline-heading" className="scroll-mt-24 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2
              id="pipeline-heading"
              className="text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
            >
              End-to-End Tabular ML Pipeline
            </h2>
            <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
              Six integrated stages from raw file upload to explainable predictions
            </p>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
            {PIPELINE_STEPS.map((item) => (
              <div
                key={item.step}
                className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] px-4 py-3.5 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
              >
                <p className="text-xs font-semibold text-[#006239] dark:text-[#3ECF8E]">
                  {item.step}
                </p>
                <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">{item.detail}</p>
              </div>
            ))}
          </div>
        </section>

        <section
          id="capabilities"
          aria-labelledby="capabilities-heading"
          className="scroll-mt-24 space-y-6"
        >
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
              Capabilities
            </p>
            <h2
              id="capabilities-heading"
              className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]"
            >
              Everything needed for reproducible tabular machine learning
            </h2>
          </div>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {CAPABILITIES.map((capability) => (
              <article
                key={capability.title}
                className="flex flex-col justify-between rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
              >
                <div>
                  <span className="inline-block rounded-md bg-[#E6F4EC] px-2.5 py-0.5 text-[11px] font-semibold text-[#006239] dark:bg-[#006239]/25 dark:text-[#3ECF8E]">
                    {capability.tag}
                  </span>
                  <h3 className="mt-3 text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                    {capability.title}
                  </h3>
                  <p className="mt-2 text-sm leading-relaxed text-[#5E5A50] dark:text-[#898989]">
                    {capability.description}
                  </p>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section
          id="architecture"
          aria-labelledby="architecture-heading"
          className="scroll-mt-24 space-y-6"
        >
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
              Architecture &amp; Trust
            </p>
            <h2
              id="architecture-heading"
              className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]"
            >
              Engineered for methodological integrity and tenant isolation
            </h2>
          </div>

          <div className="grid gap-4 md:grid-cols-3">
            {ARCHITECTURE_PILLARS.map((pillar) => (
              <article
                key={pillar.title}
                className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
              >
                <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
                  {pillar.label}
                </p>
                <h3 className="mt-2 text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                  {pillar.title}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-[#5E5A50] dark:text-[#898989]">
                  {pillar.description}
                </p>
              </article>
            ))}
          </div>
        </section>

        <section
          aria-labelledby="final-cta-heading"
          className="rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] p-8 text-center shadow-sm dark:border-[#262626] dark:bg-[#171717] sm:p-10"
        >
          <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
            Ready to explore your datasets?
          </p>
          <h2
            id="final-cta-heading"
            className="mt-2 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]"
          >
            Start building models in minutes
          </h2>
          <p className="mx-auto mt-2 max-w-xl text-sm text-[#5E5A50] dark:text-[#898989]">
            Create a workspace, upload a CSV or Excel dataset, and go from automated profiling to
            live predictions and PDF reports.
          </p>
          <div className="mt-6 flex flex-wrap justify-center gap-3">
            <Link
              href={isAuthenticated ? "/overview" : "/auth"}
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
            >
              {isAuthenticated ? "Open Workspace Overview" : "Get Started Free"}
            </Link>
          </div>
        </section>
      </main>

      <footer className="border-t border-[#E4DFD3] bg-[#EFECE4] dark:border-[#262626] dark:bg-[#171717]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-6 text-xs text-[#5E5A50] dark:text-[#898989] lg:px-10">
          <div className="flex items-center gap-2.5">
            <span className="font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">Zelphi v1.1.0</span>
            <span>·</span>
            <span>Beyond Data. Into Intelligence.</span>
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <a
              href="#pipeline"
              onClick={(event) => handleSectionScroll(event, "pipeline")}
              className="hover:text-[#1F1E1B] dark:hover:text-white"
            >
              Pipeline
            </a>
            <a
              href="#capabilities"
              onClick={(event) => handleSectionScroll(event, "capabilities")}
              className="hover:text-[#1F1E1B] dark:hover:text-white"
            >
              Capabilities
            </a>
            <a
              href="#architecture"
              onClick={(event) => handleSectionScroll(event, "architecture")}
              className="hover:text-[#1F1E1B] dark:hover:text-white"
            >
              Architecture
            </a>
            {isAuthenticated ? (
              <Link href="/overview" className="hover:text-[#1F1E1B] dark:hover:text-white">
                Open Workspace
              </Link>
            ) : (
              <Link href="/auth" className="hover:text-[#1F1E1B] dark:hover:text-white">
                Sign in
              </Link>
            )}
          </div>
        </div>
      </footer>
    </div>
  );
}
