"use client";

import Link from "next/link";

import { useAuth } from "@/components/AuthProvider";
import { PublicFooter } from "@/components/PublicFooter";
import { PublicHeader } from "@/components/PublicHeader";

const ARCHITECTURE_PILLARS = [
  {
    label: "Methodology",
    title: "Leak-Free by Default",
    description:
      "All imputation, scaling, encoding, variance filtering, and K-Fold cross-validation steps are fitted strictly inside training folds. Held-out splits stay untouched until final evaluation.",
    details: [
      "Deterministic train/test stratification and fold-scoped transformer fitting",
      "Cardinality-capped sparse OneHotEncoder prevents feature explosion",
      "Serialized preprocessing pipelines ensure inference matches training parity",
    ],
  },
  {
    label: "AI Guardrails",
    title: "Privacy-First AI",
    description:
      "LLM-assisted EDA, dataset overviews, and experiment explanations receive only compact computed summary JSON—never raw dataset rows or unverified client prompts.",
    details: [
      "Only column metadata, quartiles, correlations, CV scores, and feature importances leave the server",
      "Deterministic citation formatting separates observed stats from hypotheses",
      "Strict response schema validation prevents truncated or ungrounded output",
    ],
  },
  {
    label: "Security",
    title: "Owner-Scoped Isolation",
    description:
      "Projects, datasets, preprocessing configs, models, and PDF reports live behind private Supabase Storage buckets, authenticated FastAPI routes, and PostgreSQL Row Level Security.",
    details: [
      "Every table enforces auth.uid() ownership across read, write, and delete paths",
      "Private storage objects validate file types, sizes, and project ownership",
      "Unified 5,000-row limits and bounded estimators keep runtime RAM predictable",
    ],
  },
];

export function ArchitecturePage() {
  const { user, loading } = useAuth();
  const isAuthenticated = !loading && Boolean(user);

  return (
    <div className="flex min-h-screen flex-col bg-[#F5F2EB] text-[#1F1E1B] dark:bg-[#121212] dark:text-[#EDEDED]">
      <PublicHeader />

      <main className="mx-auto w-full max-w-5xl flex-1 space-y-12 px-6 py-12 lg:px-8">
        <div>
          <Link
            href="/"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-[#5E5A50] transition-colors hover:text-[#1F1E1B] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:text-[#898989] dark:hover:text-white dark:focus-visible:outline-[#3ECF8E]"
          >
            ← Back to home
          </Link>
        </div>

        <header className="space-y-4">
          <p className="text-xs font-semibold uppercase tracking-widest text-[#006239] dark:text-[#3ECF8E]">
            Architecture &amp; Trust
          </p>
          <h1 className="text-3xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED] sm:text-4xl">
            Engineered for methodological integrity and tenant isolation
          </h1>
          <p className="max-w-3xl text-base leading-relaxed text-[#5E5A50] dark:text-[#898989]">
            Zelphi pairs reproducible scikit-learn pipelines with strict row-level ownership and
            grounded AI reporting—so teams can move fast without silent data leakage or privacy
            compromises.
          </p>
        </header>

        <section className="grid gap-6 md:grid-cols-3">
          {ARCHITECTURE_PILLARS.map((pillar) => (
            <article
              key={pillar.title}
              className="flex flex-col rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#262626] dark:bg-[#171717]"
            >
              <p className="text-xs font-semibold uppercase tracking-wider text-[#006239] dark:text-[#3ECF8E]">
                {pillar.label}
              </p>
              <h2 className="mt-2 text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {pillar.title}
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-[#5E5A50] dark:text-[#898989]">
                {pillar.description}
              </p>
              <ul className="mt-5 space-y-2 border-t border-[#E4DFD3] pt-4 text-xs leading-relaxed text-[#5E5A50] dark:border-[#262626] dark:text-[#A1A1A1]">
                {pillar.details.map((detail) => (
                  <li key={detail} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#006239] dark:bg-[#3ECF8E]" />
                    <span>{detail}</span>
                  </li>
                ))}
              </ul>
            </article>
          ))}
        </section>

        <section
          aria-labelledby="architecture-cta-heading"
          className="rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] p-8 text-center shadow-sm dark:border-[#262626] dark:bg-[#171717]"
        >
          <h2
            id="architecture-cta-heading"
            className="text-xl font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
          >
            Ready to test your first dataset?
          </h2>
          <p className="mx-auto mt-2 max-w-xl text-sm text-[#5E5A50] dark:text-[#898989]">
            Create a private workspace, upload a CSV or Excel dataset, and trace every transformation
            from schema detection through live inference.
          </p>
          <div className="mt-5">
            <Link
              href={isAuthenticated ? "/overview" : "/auth"}
              className="inline-block rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
            >
              {isAuthenticated ? "Open Workspace" : "Get Started"}
            </Link>
          </div>
        </section>
      </main>

      <PublicFooter />
    </div>
  );
}
