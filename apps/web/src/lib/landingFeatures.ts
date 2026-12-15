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
      "Automated distributions, correlations, and AI summaries grounded strictly in computed stats.",
    headline: "Inspect every column and pattern before writing a line of modeling code.",
    description:
      "Upload CSV or Excel datasets into private storage for automatic schema inference, quantile profiling, correlation heatmaps, and grounded AI interpretations built exclusively from aggregate summaries.",
    highlights: [
      "Automatic numeric, categorical, boolean, and datetime schema detection with instant paged previews.",
      "Interactive histograms, category bar charts, Pearson/Spearman correlation matrices, and time trends.",
      "AI-assisted EDA and dataset overviews that explain anomalies and skewness from computed statistics alone.",
    ],
    previewType: "eda",
  },
  {
    slug: "preprocessing",
    stepNumber: "02",
    category: "PREPROCESSING",
    title: "Leak-Free Preprocessing & Cleaned CSV",
    shortSummary:
      "Reusable deduplication, imputation, IQR clipping, and on-demand Cleaned CSV export.",
    headline: "Clean raw tabular files once, export immediately, and reuse safely in training.",
    description:
      "Define repeatable preprocessing configurations—column drops, missing-row policies, median/mode/constant imputation, IQR outlier handling, and feature selection—then stream cleaned CSV exports on demand.",
    highlights: [
      "Save named preprocessing recipes scoped cleanly to each dataset and versioned alongside experiments.",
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
      "Benchmark 8 bounded estimators with held-out splits and optional 3- or 5-fold cross-validation.",
    headline: "Compare classification and regression pipelines with honest validation metrics.",
    description:
      "Select a target column, pick from 8 bounded scikit-learn estimators, optionally enable 3-Fold or 5-Fold CV, and inspect held-out metrics, confusion matrices, residual plots, and CV variance side by side.",
    highlights: [
      "Classification suite: Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting, and SGD Classifier.",
      "Regression suite: Ridge, Random Forest, Extra Trees, HistGradientBoosting, and ElasticNet Regression.",
      "Cross-project Experiments Hub lets you filter, sort, and compare metrics across training runs.",
    ],
    previewType: "model-lab",
  },
  {
    slug: "clustering",
    stepNumber: "04",
    category: "UNSUPERVISED",
    title: "Unsupervised Clustering & 2D SVD",
    shortSummary:
      "Segment unlabeled records with MiniBatchKMeans, Auto k=2–6 scan, and 2D projections.",
    headline: "Discover natural cohorts in unlabeled tabular data with zero database friction.",
    description:
      "Run on-demand MiniBatchKMeans clustering across any cleaned or raw feature set with fixed k or automated silhouette-based k selection (2–6), inspect per-cluster centroids, and download cluster-labeled CSVs.",
    highlights: [
      "Fixed k (2–8) or Auto (2–6) cluster scan comparing inertia and sampled silhouette scores.",
      "Interactive 2D TruncatedSVD scatter projection with dark/light-aware tooltips and cluster filtering.",
      "Readable per-cluster numeric means, top categorical modes, and one-click CSV export with cluster assignments.",
    ],
    previewType: "clustering",
  },
  {
    slug: "playground",
    stepNumber: "05",
    category: "INFERENCE",
    title: "Live Inference Playground",
    shortSummary:
      "Score single records with class probability bars or preview batch CSV predictions up to 5,000 rows.",
    headline: "Put any trained pipeline into interactive testing immediately after training completes.",
    description:
      "Pick any succeeded experiment to auto-generate typed input forms from the saved preprocessing pipeline, inspect local prediction drivers and class probabilities, or score up to 5,000 CSV rows at once.",
    highlights: [
      "Single-Row mode builds numeric and dropdown inputs directly from saved imputer defaults and encoder categories.",
      "Per-prediction Top Prediction Drivers explain which feature pushed each score up or down.",
      "Batch CSV mode scores up to 5,000 rows, previews the first 20 scored rows in-app, and exports full predictions.",
    ],
    previewType: "playground",
  },
  {
    slug: "reports",
    stepNumber: "06",
    category: "EXPLAINABILITY",
    title: "Explainability & Printable PDF Reports",
    shortSummary:
      "Surface top feature importances, local prediction drivers, and structured PDF/CSV/JSON exports.",
    headline: "Turn experiments into transparent, shareable evidence for stakeholders.",
    description:
      "Inspect global Top Feature Importances across tree, linear, and boosted estimators, generate grounded AI experiment summaries, and compile structured multi-section PDF reports with CSV and JSON downloads.",
    highlights: [
      "Unified global feature importance extraction (impurity, coefficients, or held-out permutation importance).",
      "Inline PDF report preview, one-click download, and owner-scoped report management across projects.",
      "Safe CSV and JSON metric exports with spreadsheet formula-injection sanitization.",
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
