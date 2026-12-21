export type LandingFeatureSlug =
  | "eda"
  | "preprocessing"
  | "model-lab"
  | "clustering"
  | "playground"
  | "reports";

export interface LandingFeature {
  slug: LandingFeatureSlug;
  stepNumber: string;
  category: string;
  title: string;
  shortSummary: string;
  headline: string;
  description: string;
  highlights: string[];
  previewType: LandingFeatureSlug;
}

export const LANDING_FEATURES: LandingFeature[] = [
  {
    slug: "eda",
    stepNumber: "01",
    category: "PROFILING & EDA",
    title: "Profiling & Grounded AI EDA",
    shortSummary:
      "Automated distributions, correlations, PII auto-detection, and grounded AI summaries.",
    headline: "Inspect every column, pattern, and privacy risk before writing modeling code.",
    description:
      "Upload CSV or Excel datasets into private storage for automatic schema inference, quantile profiling, correlation heatmaps, Privacy & PII auto-detection, and grounded AI interpretations built exclusively from redacted aggregate summaries.",
    highlights: [
      "Automatic numeric, categorical, boolean, and datetime schema detection with instant paged previews.",
      "Interactive histograms, category bar charts, Pearson correlation matrices, and time trends.",
      "Privacy & PII Auto-Detection flags email, phone, IP, SSN, and Luhn card columns with masked profile previews.",
    ],
    previewType: "eda",
  },
  {
    slug: "preprocessing",
    stepNumber: "02",
    category: "PREPROCESSING",
    title: "Leak-Free Preprocessing & Cleaned CSV",
    shortSummary:
      "Reusable deduplication, imputation, PII guardrails (Drop/Mask/Hash), and Cleaned CSV export.",
    headline: "Clean raw tabular files once, enforce PII guardrails, and reuse safely in training.",
    description:
      "Define repeatable preprocessing configurations—column drops, missing-row policies, imputation, IQR outlier handling, and per-column PII guardrails (Drop, Mask, or SHA-256 Hash)—then stream human-readable Cleaned CSV exports on demand.",
    highlights: [
      "Save named preprocessing recipes scoped per dataset and replay PII Mask/Hash guardrails automatically at inference.",
      "Stream human-readable Cleaned CSV files directly from raw storage without expanding sparse dummy columns.",
      "Preserve numeric, categorical, datetime, and target columns cleanly during export.",
    ],
    previewType: "preprocessing",
  },
  {
    slug: "model-lab",
    stepNumber: "03",
    category: "SUPERVISED ML",
    title: "Model Lab & K-Fold Cross-Validation",
    shortSummary:
      "Benchmark 8 estimators with K-Fold CV, chronological forecasting, and deep diagnostics.",
    headline: "Compare tabular and time-series pipelines with honest validation and deep diagnostics.",
    description:
      "Train bounded classification, regression, or leak-free chronological forecasting pipelines with optional 3-/5-Fold CV or TimeSeriesSplit, inspect binary threshold/cost-matrix optimization, calibration curves, and top held-out errors, and compare experiment deltas side by side.",
    highlights: [
      "Leak-Free Time-Series & Chronological Forecasting builds calendar encodings, causal lags, Naive skill, and 95% horizon intervals.",
      "Deep Diagnostics surface binary threshold/cost-matrix optimization, probability calibration, top held-out errors, and experiment diff deltas.",
      "Cross-project Experiments Hub filters, sorts, and compares metrics across tabular and forecasting runs.",
    ],
    previewType: "model-lab",
  },
  {
    slug: "clustering",
    stepNumber: "04",
    category: "UNSUPERVISED",
    title: "Unsupervised Clustering & 2D SVD",
    shortSummary:
      "Segment records with MiniBatchKMeans or flag outliers with IsolationForest and 2D SVD.",
    headline: "Discover natural cohorts and isolate anomalies in unlabeled tabular data.",
    description:
      "Inside the Unsupervised tab, run on-demand MiniBatchKMeans clustering (fixed k or Auto k=2–6 scan) or IsolationForest anomaly detection with 2D TruncatedSVD scatter projections, feature deviation shifts, and CSV exports.",
    highlights: [
      "Clustering: fixed k (2–8) or Auto (2–6) scan comparing inertia and sampled silhouette scores with cluster profiles.",
      "Anomaly Detection: sparse IsolationForest scoring with top-anomaly rows and standardized feature deviations.",
      "Interactive 2D TruncatedSVD scatter projections and one-click labeled CSV exports.",
    ],
    previewType: "clustering",
  },
  {
    slug: "playground",
    stepNumber: "05",
    category: "INFERENCE",
    title: "Live Inference Playground",
    shortSummary:
      "Interactive What-If & Counterfactual Lab, batch CSV scoring, and Data & Prediction Drift checks.",
    headline: "Test live predictions, explore sensitivity & counterfactuals, and monitor batch drift.",
    description:
      "Pick any succeeded experiment to auto-generate typed forms for Single-Row inference and Interactive What-If Sensitivity & Counterfactual exploration, or score up to 5,000 CSV rows paired with automatic Baseline vs. Batch drift checks.",
    highlights: [
      "Single-Row mode and What-If Sensitivity / Counterfactual Lab explore prediction shifts against saved pipeline defaults.",
      "Batch CSV mode scores up to 5,000 rows, previews the first 20 rows in-app, and exports full predictions.",
      "Sequential Data & Prediction Drift Observability computes PSI, asymptotic KS-tests, unseen categories, and Baseline vs. Batch charts.",
    ],
    previewType: "playground",
  },
  {
    slug: "reports",
    stepNumber: "06",
    category: "EXPLAINABILITY",
    title: "Explainability & Printable PDF Reports",
    shortSummary:
      "Audit subgroup fairness (4/5 rule), feature importances, and PII-redacted PDF reports.",
    headline: "Turn experiments into fair, privacy-safe insights and tailored PDF reports.",
    description:
      "Audit subgroup fairness (Disparate Impact 4/5 rule, Demographic Parity, Equal Opportunity) even across dropped sensitive columns, inspect global feature importances, and generate PII-redacted styled PDF reports.",
    highlights: [
      "Subgroup Slicing & Fairness Auditing measures Disparate Impact 4/5 rule compliance, Demographic Parity, and Equal Opportunity gaps.",
      "Automatic PII redaction scrubs sensitive values across grounded AI narratives, deterministic fallbacks, and PDF/CSV exports.",
      "Executive, Technical, Concise, and Stakeholder PDF style presets plus optional grounded custom prompt instructions.",
    ],
    previewType: "reports",
  },
];

export function getLandingFeatureBySlug(slug: string): LandingFeature | undefined {
  return LANDING_FEATURES.find((feature) => feature.slug === slug);
}

export function getAdjacentLandingFeatures(slug: LandingFeatureSlug): {
  previous: LandingFeature | null;
  next: LandingFeature | null;
} {
  const index = LANDING_FEATURES.findIndex((feature) => feature.slug === slug);
  if (index === -1) {
    return { previous: null, next: null };
  }
  return {
    previous: index > 0 ? LANDING_FEATURES[index - 1]! : null,
    next: index < LANDING_FEATURES.length - 1 ? LANDING_FEATURES[index + 1]! : null,
  };
}
