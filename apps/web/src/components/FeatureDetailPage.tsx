"use client";

import Link from "next/link";

import { useAuth } from "@/components/AuthProvider";
import { PublicFooter } from "@/components/PublicFooter";
import { PublicHeader } from "@/components/PublicHeader";
import {
  getAdjacentLandingFeatures,
  type LandingFeature,
  type LandingFeatureSlug,
} from "@/lib/landingFeatures";

const CLUSTER_POINTS = [
  { cx: 52, cy: 102, color: "#10B981" },
  { cx: 68, cy: 90, color: "#10B981" },
  { cx: 44, cy: 84, color: "#10B981" },
  { cx: 76, cy: 108, color: "#10B981" },
  { cx: 146, cy: 38, color: "#EAB308" },
  { cx: 162, cy: 48, color: "#EAB308" },
  { cx: 138, cy: 54, color: "#EAB308" },
  { cx: 174, cy: 34, color: "#EAB308" },
  { cx: 234, cy: 82, color: "#38BDF8" },
  { cx: 250, cy: 96, color: "#38BDF8" },
  { cx: 222, cy: 98, color: "#38BDF8" },
  { cx: 258, cy: 74, color: "#38BDF8" },
];

function FeaturePreviewCard({ previewType }: { previewType: LandingFeatureSlug }) {
  if (previewType === "eda") {
    return (
      <div className="overflow-hidden rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
        <div className="flex items-center justify-between border-b border-[#E4DFD3] bg-[#F0ECE3] px-4 py-2.5 text-xs dark:border-[#262626] dark:bg-[#232323]">
          <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
            Data Profile &amp; Grounded AI EDA
          </span>
          <span className="rounded bg-[#E6F4EC] px-2 py-0.5 text-[11px] font-semibold text-[#006239] dark:bg-[#006239]/25 dark:text-[#3ECF8E]">
            Zero raw rows to LLM
          </span>
        </div>
        <div className="grid gap-4 p-5 sm:grid-cols-2">
          <div className="rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-4 dark:border-[#262626] dark:bg-[#121212]">
            <p className="text-xs font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
              Distribution · monthly_charges
            </p>
            <svg
              viewBox="0 0 220 90"
              role="img"
              aria-label="Histogram distribution preview"
              className="mt-3 h-24 w-full"
            >
              {[24, 42, 68, 76, 54, 38, 22, 14].map((height, idx) => (
                <rect
                  key={idx}
                  x={10 + idx * 25}
                  y={82 - height}
                  width={18}
                  height={height}
                  rx={3}
                  fill="#006239"
                  className="dark:fill-[#3ECF8E]"
                  fillOpacity={0.85}
                />
              ))}
            </svg>
          </div>
          <div className="space-y-2 rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-4 dark:border-[#262626] dark:bg-[#121212]">
            <p className="text-xs font-semibold text-[#006239] dark:text-[#3ECF8E]">
              Grounded AI Insight
            </p>
            <p className="text-xs leading-relaxed text-[#5E5A50] dark:text-[#A1A1A1]">
              Median tenure is 24.0 months with mild right skew (skewness 0.41). Missingness is
              0.0% across all 12 inferred columns.
            </p>
          </div>
        </div>
      </div>
    );
  }

  if (previewType === "preprocessing") {
    return (
      <div className="overflow-hidden rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
        <div className="flex items-center justify-between border-b border-[#E4DFD3] bg-[#F0ECE3] px-4 py-2.5 text-xs dark:border-[#262626] dark:bg-[#232323]">
          <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
            Saved Preprocessing Recipe · churn_clean_v1
          </span>
          <span className="rounded bg-[#006239] px-2.5 py-0.5 text-[11px] font-medium text-white">
            Cleaned CSV Ready
          </span>
        </div>
        <div className="grid gap-3 p-5 sm:grid-cols-3">
          <div className="rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-3.5 dark:border-[#262626] dark:bg-[#121212]">
            <p className="text-[11px] uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
              Deduplication
            </p>
            <p className="mt-1 text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Drop exact duplicates
            </p>
          </div>
          <div className="rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-3.5 dark:border-[#262626] dark:bg-[#121212]">
            <p className="text-[11px] uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
              Imputation
            </p>
            <p className="mt-1 text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Median · Most Frequent
            </p>
          </div>
          <div className="rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-3.5 dark:border-[#262626] dark:bg-[#121212]">
            <p className="text-[11px] uppercase tracking-wider text-[#5E5A50] dark:text-[#898989]">
              Outliers
            </p>
            <p className="mt-1 text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              IQR Fence Clipping
            </p>
          </div>
        </div>
      </div>
    );
  }

  if (previewType === "model-lab") {
    return (
      <div className="overflow-hidden rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
        <div className="flex items-center justify-between border-b border-[#E4DFD3] bg-[#F0ECE3] px-4 py-2.5 text-xs dark:border-[#262626] dark:bg-[#232323]">
          <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
            Model Lab Benchmark
          </span>
          <span className="rounded-full bg-[#E6F4EC] px-2.5 py-0.5 text-[11px] font-semibold text-[#006239] dark:bg-[#006239]/25 dark:text-[#3ECF8E]">
            3-Fold &amp; 5-Fold CV
          </span>
        </div>
        <div className="p-5">
          <div className="grid gap-3 sm:grid-cols-3">
            {[
              { name: "HistGradientBoosting", score: "0.892", note: "Best · CV 0.884" },
              { name: "Extra Trees", score: "0.871", note: "CV 0.865 ± 0.019" },
              { name: "Logistic Regression", score: "0.818", note: "CV 0.812 ± 0.019" },
            ].map((item, idx) => (
              <div
                key={item.name}
                className={`rounded-xl border p-3.5 ${
                  idx === 0
                    ? "border-[#006239]/40 bg-[#E6F4EC]/70 dark:border-[#3ECF8E]/40 dark:bg-[#006239]/15"
                    : "border-[#E4DFD3] bg-[#F5F2EB] dark:border-[#262626] dark:bg-[#121212]"
                }`}
              >
                <p className="text-xs font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                  {item.name}
                </p>
                <p className="mt-1 font-mono text-lg font-semibold text-[#006239] dark:text-[#3ECF8E]">
                  {item.score}
                </p>
                <p className="mt-0.5 font-mono text-[11px] text-[#5E5A50] dark:text-[#898989]">
                  {item.note}
                </p>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  if (previewType === "clustering") {
    return (
      <div className="overflow-hidden rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
        <div className="flex items-center justify-between border-b border-[#E4DFD3] bg-[#F0ECE3] px-4 py-2.5 text-xs dark:border-[#262626] dark:bg-[#232323]">
          <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
            2D Cluster Projection (TruncatedSVD)
          </span>
          <span className="font-mono text-[11px] text-[#006239] dark:text-[#3ECF8E]">
            Auto k=3 · Silhouette 0.64
          </span>
        </div>
        <div className="p-5">
          <svg
            viewBox="0 0 300 130"
            role="img"
            aria-label="2D SVD cluster projection scatter preview"
            className="h-36 w-full rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-2 dark:border-[#262626] dark:bg-[#121212]"
          >
            <line
              x1="28"
              y1="20"
              x2="28"
              y2="114"
              stroke="currentColor"
              className="text-[#D6D0C2] dark:text-[#2A2A2A]"
            />
            <line
              x1="28"
              y1="114"
              x2="286"
              y2="114"
              stroke="currentColor"
              className="text-[#D6D0C2] dark:text-[#2A2A2A]"
            />
            {CLUSTER_POINTS.map((point, index) => (
              <circle key={index} cx={point.cx} cy={point.cy} r={4.5} fill={point.color} />
            ))}
          </svg>
        </div>
      </div>
    );
  }

  if (previewType === "playground") {
    return (
      <div className="overflow-hidden rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
        <div className="flex items-center justify-between border-b border-[#E4DFD3] bg-[#F0ECE3] px-4 py-2.5 text-xs dark:border-[#262626] dark:bg-[#232323]">
          <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
            Interactive Playground · Single-Row &amp; Batch CSV
          </span>
          <span className="font-mono text-[11px] text-[#006239] dark:text-[#3ECF8E]">
            Up to 5,000 rows
          </span>
        </div>
        <div className="grid gap-4 p-5 sm:grid-cols-2">
          <div className="space-y-2 rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-4 dark:border-[#262626] dark:bg-[#121212]">
            <p className="text-xs font-medium text-[#5E5A50] dark:text-[#898989]">
              Predicted Outcome
            </p>
            <p className="text-lg font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">No Churn</p>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[#E4DFD3] dark:bg-[#262626]">
              <div className="h-full w-[86%] bg-[#006239] dark:bg-[#3ECF8E]" />
            </div>
            <p className="font-mono text-[11px] text-[#006239] dark:text-[#3ECF8E]">
              Confidence 86.4%
            </p>
          </div>
          <div className="space-y-2 rounded-xl border border-[#E4DFD3] bg-[#F5F2EB] p-4 dark:border-[#262626] dark:bg-[#121212]">
            <p className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Top Prediction Drivers
            </p>
            <div className="space-y-1.5 font-mono text-[11px]">
              <div className="flex justify-between">
                <span className="text-[#5E5A50] dark:text-[#A1A1A1]">contract = Two year</span>
                <span className="text-[#006239] dark:text-[#3ECF8E]">-0.42</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#5E5A50] dark:text-[#A1A1A1]">tenure = 48</span>
                <span className="text-[#006239] dark:text-[#3ECF8E]">-0.31</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-2xl border border-[#E4DFD3] bg-[#FCFBF8] shadow-sm dark:border-[#262626] dark:bg-[#171717]">
      <div className="flex items-center justify-between border-b border-[#E4DFD3] bg-[#F0ECE3] px-4 py-2.5 text-xs dark:border-[#262626] dark:bg-[#232323]">
        <span className="font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
          Global Feature Importance &amp; PDF Report
        </span>
        <span className="font-mono text-[11px] text-[#006239] dark:text-[#3ECF8E]">
          PDF · CSV · JSON
        </span>
      </div>
      <div className="space-y-2.5 p-5">
        {[
          { label: "contract_type", pct: "88%" },
          { label: "tenure_months", pct: "64%" },
          { label: "monthly_charges", pct: "47%" },
        ].map((row) => (
          <div key={row.label} className="space-y-1">
            <div className="flex justify-between font-mono text-xs text-[#1F1E1B] dark:text-[#EDEDED]">
              <span>{row.label}</span>
              <span className="text-[#006239] dark:text-[#3ECF8E]">{row.pct}</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[#F0ECE3] dark:bg-[#232323]">
              <div
                className="h-full rounded-full bg-[#006239] dark:bg-[#3ECF8E]"
                style={{ width: row.pct }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export function FeatureDetailPage({ feature }: { feature: LandingFeature }) {
  const { user, loading } = useAuth();
  const isAuthenticated = !loading && Boolean(user);
  const { previous, next } = getAdjacentLandingFeatures(feature.slug);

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

        <header className="space-y-5">
          <p className="text-xs font-semibold uppercase tracking-widest text-[#006239] dark:text-[#3ECF8E]">
            STAGE {feature.stepNumber} · {feature.category}
          </p>
          <h1 className="text-3xl font-semibold tracking-tight text-[#1F1E1B] dark:text-[#EDEDED] sm:text-4xl">
            {feature.title}
          </h1>
          <p className="max-w-3xl text-base leading-relaxed text-[#5E5A50] dark:text-[#898989]">
            {feature.description}
          </p>
          <div className="pt-1">
            <Link
              href={isAuthenticated ? "/overview" : "/auth"}
              className="inline-block rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-[#004F2E] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#006239] dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746] dark:focus-visible:outline-[#3ECF8E]"
            >
              Try in Workspace
            </Link>
          </div>
        </header>

        <FeaturePreviewCard previewType={feature.previewType} />

        <section>
          <article className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-6 shadow-sm dark:border-[#262626] dark:bg-[#171717]">
            <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Key Capabilities
            </h2>
            <ul className="mt-4 space-y-3 text-sm leading-relaxed text-[#5E5A50] dark:text-[#A1A1A1]">
              {feature.highlights.map((item) => (
                <li key={item} className="flex items-start gap-2.5">
                  <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#006239] dark:bg-[#3ECF8E]" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </article>
        </section>

        <nav
          aria-label="Feature pagination"
          className="flex flex-wrap items-center justify-between gap-4 border-t border-[#E4DFD3] pt-6 dark:border-[#262626]"
        >
          {previous ? (
            <Link
              href={`/features/${previous.slug}`}
              className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-4 py-2.5 text-left transition-colors hover:border-[#006239]/50 dark:border-[#262626] dark:bg-[#171717] dark:hover:border-[#3ECF8E]/40"
            >
              <span className="block text-[11px] text-[#5E5A50] dark:text-[#898989]">
                ← Previous Feature
              </span>
              <span className="mt-0.5 block text-sm font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                {previous.title}
              </span>
            </Link>
          ) : (
            <div />
          )}

          {next ? (
            <Link
              href={`/features/${next.slug}`}
              className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-4 py-2.5 text-right transition-colors hover:border-[#006239]/50 dark:border-[#262626] dark:bg-[#171717] dark:hover:border-[#3ECF8E]/40"
            >
              <span className="block text-[11px] text-[#5E5A50] dark:text-[#898989]">
                Next Feature →
              </span>
              <span className="mt-0.5 block text-sm font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                {next.title}
              </span>
            </Link>
          ) : (
            <Link
              href="/architecture"
              className="rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-4 py-2.5 text-right transition-colors hover:border-[#006239]/50 dark:border-[#262626] dark:bg-[#171717] dark:hover:border-[#3ECF8E]/40"
            >
              <span className="block text-[11px] text-[#5E5A50] dark:text-[#898989]">
                Continue →
              </span>
              <span className="mt-0.5 block text-sm font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                Architecture &amp; Trust
              </span>
            </Link>
          )}
        </nav>
      </main>

      <PublicFooter />
    </div>
  );
}
