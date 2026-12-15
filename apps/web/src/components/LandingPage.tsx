"use client";

import Link from "next/link";
import { type MouseEvent } from "react";

import { useAuth } from "@/components/AuthProvider";
import { PublicFooter } from "@/components/PublicFooter";
import { PublicHeader, getPublicScrollBehavior } from "@/components/PublicHeader";
import { LANDING_FEATURES } from "@/lib/landingFeatures";

const HERO_PREVIEW_MODELS = [
  { name: "HistGradientBoosting", f1: "0.892", cv: "0.884 ± 0.018", best: true },
  { name: "Random Forest", f1: "0.874", cv: "0.869 ± 0.021", best: false },
  { name: "Extra Trees", f1: "0.861", cv: "0.855 ± 0.024", best: false },
  { name: "Logistic Regression", f1: "0.818", cv: "0.812 ± 0.019", best: false },
];

export function LandingPage() {
  const { user, loading } = useAuth();
  const isAuthenticated = !loading && Boolean(user);

  function handleExploreFeaturesClick(event: MouseEvent<HTMLAnchorElement>) {
    const target = document.getElementById("features");
    if (!target) {
      return;
    }
    event.preventDefault();
    target.scrollIntoView({ behavior: getPublicScrollBehavior(), block: "start" });
    window.history.replaceState(null, "", "#features");
  }

  return (
    <div className="flex min-h-screen flex-col bg-[#F5F2EB] text-[#1F1E1B] dark:bg-[#121212] dark:text-[#EDEDED]">
      <PublicHeader />

      <main className="mx-auto w-full max-w-6xl flex-1 space-y-24 px-6 py-14 lg:px-8 lg:py-20">
        <section className="grid items-center gap-12 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-6">
            <p className="text-xs font-semibold uppercase tracking-widest text-[#006239] dark:text-[#3ECF8E]">
              BEYOND DATA. INTO INTELLIGENCE.
            </p>
            <h1 className="text-3xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED] sm:text-4xl lg:text-5xl">
              From raw tabular data to explainable ML intelligence.
            </h1>
            <p className="max-w-lg text-base leading-relaxed text-[#5E5A50] dark:text-[#898989]">
              Profile CSV and Excel datasets, build leak-free models with cross-validation, discover
              segments, and test live predictions in one quiet workspace.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                href={isAuthenticated ? "/overview" : "/auth"}
                className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
              >
                {isAuthenticated ? "Open Workspace" : "Get Started"}
              </Link>
              <a
                href="#features"
                onClick={handleExploreFeaturesClick}
                className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-5 py-2.5 text-sm font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C] dark:focus-visible:outline-[#3ECF8E]"
              >
                Explore Features
              </a>
            </div>
          </div>

          <div className="lg:col-span-6">
            <div className="overflow-hidden rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
              <div className="flex items-center justify-between border-b border-[#E4DFD3] bg-[#F0ECE3] px-4 py-3 dark:border-[#262626] dark:bg-[#232323]">
                <div className="flex items-center gap-2 text-xs font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                  <span className="h-2 w-2 rounded-full bg-[#006239] dark:bg-[#3ECF8E]" />
                  <span>Model Lab · customer_churn_demo.csv</span>
                </div>
                <span className="rounded-full border border-emerald-200 bg-[#E6F4EC] px-2.5 py-0.5 text-[11px] font-semibold text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/25 dark:text-[#3ECF8E]">
                  5-Fold CV
                </span>
              </div>

              <div className="p-4 sm:p-5">
                <div className="overflow-hidden rounded-xl border border-[#E4DFD3] dark:border-[#262626]">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[#F0ECE3] text-[11px] uppercase tracking-wider text-[#5E5A50] dark:bg-[#232323] dark:text-[#898989]">
                      <tr>
                        <th className="px-3.5 py-2.5 font-medium">Estimator</th>
                        <th className="px-3.5 py-2.5 font-medium">Test F1</th>
                        <th className="px-3.5 py-2.5 font-medium">5-Fold CV</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E4DFD3] dark:divide-[#262626]">
                      {HERO_PREVIEW_MODELS.map((model) => (
                        <tr
                          key={model.name}
                          className={
                            model.best
                              ? "bg-[#E6F4EC]/70 dark:bg-[#006239]/15"
                              : "bg-[#FCFBF8] dark:bg-[#171717]"
                          }
                        >
                          <td className="px-3.5 py-2.5 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                            <span className="inline-flex items-center gap-2">
                              <span>{model.name}</span>
                              {model.best ? (
                                <span className="rounded bg-[#006239] px-1.5 py-0.5 text-[10px] font-semibold text-white dark:bg-[#3ECF8E] dark:text-[#121212]">
                                  Best
                                </span>
                              ) : null}
                            </span>
                          </td>
                          <td className="px-3.5 py-2.5 font-mono text-[#1F1E1B] dark:text-[#EDEDED]">
                            {model.f1}
                          </td>
                          <td className="px-3.5 py-2.5 font-mono text-[#5E5A50] dark:text-[#A1A1A1]">
                            {model.cv}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-xs text-[#5E5A50] dark:text-[#898989]">
                  <span>Target: churn · Train-only fit</span>
                  <span className="font-mono text-[#006239] dark:text-[#3ECF8E]">
                    Artifact serialized &amp; ready
                  </span>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section id="features" aria-labelledby="features-heading" className="scroll-mt-24 space-y-6">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
                Platform Pipeline
              </p>
              <h2
                id="features-heading"
                className="mt-1 text-2xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED]"
              >
                Six integrated stages, one workflow
              </h2>
            </div>
            <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
              Select any stage to inspect capabilities and interactive previews
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            {LANDING_FEATURES.map((feature) => (
              <Link
                key={feature.slug}
                href={`/features/${feature.slug}`}
                className="group flex items-start justify-between gap-4 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm transition-colors hover:border-[#006239]/50 dark:border-[#262626] dark:bg-[#171717] dark:hover:border-[#3ECF8E]/40"
              >
                <div className="space-y-1.5">
                  <div className="flex items-center gap-2.5">
                    <span className="font-mono text-xs font-semibold text-[#006239] dark:text-[#3ECF8E]">
                      {feature.stepNumber}
                    </span>
                    <h3 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                      {feature.title}
                    </h3>
                  </div>
                  <p className="text-sm text-[#5E5A50] dark:text-[#898989]">
                    {feature.shortSummary}
                  </p>
                </div>
                <span className="shrink-0 pt-0.5 text-xs font-medium text-[#5E5A50] transition-colors group-hover:text-[#006239] dark:text-[#898989] dark:group-hover:text-[#3ECF8E]">
                  Explore →
                </span>
              </Link>
            ))}
          </div>
        </section>

        <section aria-labelledby="architecture-strip-heading">
          <div className="flex flex-wrap items-center justify-between gap-6 rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#262626] dark:bg-[#171717] sm:p-8">
            <div className="max-w-xl space-y-1.5">
              <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
                Architecture &amp; Trust
              </p>
              <h2
                id="architecture-strip-heading"
                className="text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
              >
                Leak-free validation, privacy-first AI, and owner-scoped isolation
              </h2>
              <p className="text-sm text-[#5E5A50] dark:text-[#898989]">
                Read how Zelphi enforces fold-level preprocessing isolation, row-free AI prompts,
                and private per-user Supabase security.
              </p>
            </div>
            <Link
              href="/architecture"
              className="shrink-0 rounded-lg border border-[#D6D0C2] bg-[#F5F2EB] px-4 py-2 text-xs font-medium text-[#1F1E1B] transition-colors hover:border-[#006239]/50 hover:text-[#006239] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:border-[#3ECF8E]/40 dark:hover:text-[#3ECF8E]"
            >
              Read Architecture →
            </Link>
          </div>
        </section>
      </main>

      <PublicFooter />
    </div>
  );
}
