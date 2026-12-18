<p align="center">
  <img src="apps/web/public/brand/zelphi-logo.png" alt="Zelphi logo" width="96" />
</p>

# Zelphi — AI-Powered Data Analysis & Machine Learning Platform

> **Beyond Data. Into Intelligence.**

Zelphi is a web-first data science and baseline AutoML workspace that turns uploaded tabular datasets (`.csv` and `.xlsx`) into reproducible, inspectable data profiling, exploratory data analysis (EDA), leak-free scikit-learn preprocessing, baseline model comparison, grounded Groq AI explanations, and deterministic PDF/CSV/JSON/model exports.

- **Live App:** [https://zelphi-workspace.vercel.app](https://zelphi-workspace.vercel.app)
- **Architecture Notes:** [`docs/architecture.md`](docs/architecture.md)
- **Deployment Guide:** [`docs/deployment.md`](docs/deployment.md)

## Core Principles

- **Python is the source of truth:** Statistics, profiling, EDA aggregations, preprocessing, and evaluation metrics are computed deterministically by backend Python code (`services/` and `ml/`).
- **Grounded AI assistance:** AI explanations run strictly server-side via the provider-abstracted `ExplanationService` (`AI_PROVIDER=groq`, OpenAI-compatible `https://api.groq.com/openai/v1`, model `openai/gpt-oss-20b`) over compact computed summaries (`raw_rows_included: false`)—never directly from the browser and never on raw dataset rows by default—with automatic deterministic fallback if the provider key is missing, rate-limited, or unreachable.
- **Reproducibility & privacy:** Original uploaded files remain immutable in private Supabase Storage, preprocessing fits strictly on training splits inside `scikit-learn` `Pipeline`/`ColumnTransformer`, random seeds and package versions are persisted, and secrets stay out of source control.

## High-Level Architecture

```text
[Next.js Web UI (Vercel)]
          |  HTTPS (Bearer JWT, public NEXT_PUBLIC_* env only)
          v
[FastAPI API + Worker (Render / Docker)]
   |-- Auth & ACL (Supabase JWT + RLS forwarding)
   |-- Pluggable Rate Limiter (single-instance in-memory / Redis RateLimitBackend)
   |-- Deterministic ML Pipeline (ml/: IO, Profiling, EDA, Preprocessing, Clustering, Anomaly, Drift, Training, PDF/CSV)
   |-- Server-Side AI Explanations (ai_explanations.py -> Groq API + deterministic fallback)
          |
          +--> [Supabase PostgreSQL (RLS) + Private Storage ('datasets', 'dataforge-artifacts')]
```

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | Next.js 15, React 19, TypeScript, Tailwind CSS, Recharts | Workspace UI, interactive charts, reports & exports |
| Backend API | FastAPI, Pydantic v2, httpx, Uvicorn | Auth, validation, rate limiting, orchestration, AI explanation client |
| Data & ML | Pandas, NumPy, SciPy, scikit-learn, openpyxl, joblib | Validation, profiling, EDA, ColumnTransformer pipelines, clustering, anomaly & drift, training |
| Reporting | Pure-Python PDF 1.4 renderer (`ml/reporting/pdf.py`) | Deterministic multi-page PDF reports & CSV/JSON exports |
| Auth, DB & Storage | Supabase (PostgreSQL + RLS + Auth + Storage) | Owner-scoped persistence and private file/artifact buckets |
| AI Explanations | Groq OpenAI-compatible API (`openai/gpt-oss-20b`) | Server-side grounded explanations via `ExplanationService` with non-AI fallback |
| Quality & CI | Ruff, mypy (strict), Pytest, ESLint, TypeScript, Vitest | Linting, typing, unit/API/live-RLS/E2E testing |

## Implemented Features

- **Projects & Auth:** Supabase Auth sign-in/sign-up with email verification (`/auth/confirm`, PKCE flow, resend confirmation, anti-enumeration signup handling), GitHub OAuth (`/auth/callback`), standalone `/auth` screen with password reset (`/auth/reset-password`), silent single-flight token refresh with automatic `401` retry, project create/list/rename/archive/delete (with cascading Supabase Storage cleanup), and strict per-user PostgreSQL Row Level Security.
- **Dataset Ingestion & Schema Inspection:** Bounded `.csv`/`.xlsx` validation (up to 5,000 rows, max 10 MB, extension, binary/ZIP checks, macro `vbaProject.bin` rejection), immutable private storage, paginated preview, and semantic type overrides.
- **Profiling & Guided EDA:** Background jobs (`queued`/`running`/`succeeded`/`failed`) computing missingness, duplicates, quantiles, IQR outliers, histograms, box plots, categorical bars, Pearson correlation matrices, scatter plots, and time trends.
- **Cleaning, Preprocessing & On-Demand Cleaned CSV Export:** Reproducible `ColumnTransformer` pipelines fitted strictly on training data (drop columns/duplicates, numeric/categorical imputation, scaling, one-hot/ordinal encoding, IQR outlier handling), train/test preview, versioned config persistence, and streaming Cleaned CSV exports preserving human-readable columns.
- **Unsupervised Learning (`Unsupervised` tab):** On-demand Unsupervised Clustering (`MiniBatchKMeans` with fixed `k` or Auto `k=2–6` silhouette scan, 2D `TruncatedSVD` scatter projection, per-cluster profiles, and labeled CSV export) alongside Anomaly Detection (`IsolationForest` + 2D `TruncatedSVD`, standardized feature deviations, top-anomalies inspection, and anomaly CSV export).
- **Model Lab, K-Fold CV & Experiments Hub:** Target suitability and leakage inspection, supervised classification & regression training (`Dummy`, `LogisticRegression`/`Ridge`, `SGDClassifier`, `ElasticNet`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`), optional sequential K-Fold Cross-Validation (`3-Fold CV` / `5-Fold CV`), held-out metrics, Global Feature Importances, confusion matrix/residual plots, stale-experiment recovery, and cross-project comparison in the Experiments Hub (`/experiments`).
- **Interactive Inference Playground (`/playground`) & Batch Drift Observability:** Live Single-Row inference with auto-generated defaults and local Prediction Drivers, plus Batch CSV scoring (up to 5,000 rows via chunked streaming with 20-row in-app preview) paired with sequential Data & Prediction Drift Observability (10-bin quantile PSI, asymptotic KS-test, unseen-category detection, missingness spikes, and expandable Baseline vs. Batch charts).
- **Groq AI Insights, Styled PDF Reports & Exports:** Server-side grounded explanations via `AI_PROVIDER=groq` (including CV metrics and top feature importances) with deterministic fallback, multi-page PDF reports with style presets (`Executive`, `Technical`, `Concise`, `Stakeholder`) and delimited optional custom prompt instructions in private Storage, CSV/JSON exports, and `.joblib` model export.
- **Public Site, Dual Theme & Hardening:** Layered public landing site (`/`, `/features/[slug]`, `/architecture`), redesigned Matte Dark (`#121212`/`#171717`) and Warm Alabaster (`#F5F2EB`/`#FCFBF8`) workspace shell, Render cold-start wake-up UX with automatic `/health` retry, per-user and public IP rate limiting, security headers, restricted CORS, and a downloadable demo dataset (`customer_churn_demo.csv`).

## Repository Structure

```text
Zelphi/
├── apps/web/                     # Next.js + TypeScript frontend, vercel.json, .env.example
├── services/
│   ├── api/                      # FastAPI routes, repositories, rate limiter, AI service, tests
│   └── worker/                   # Background job runner
├── ml/                           # Deterministic IO, profiling, EDA, preprocessing, clustering, anomaly, drift, training, reporting
├── supabase/migrations/          # 7 versioned SQL schema, Storage, and RLS migrations
├── tests/
│   ├── integration/              # Live Supabase RLS & storage integration tests
│   └── e2e/                      # Hermetic & live end-to-end Milestone 0–6 workflow tests
├── docs/                         # architecture.md, deployment.md
├── Dockerfile & render.yaml      # Production backend container & Render Blueprint
├── .github/workflows/ci.yml      # Backend and frontend CI checks
├── .env.example                  # Root environment variable template (no secrets)
└── pyproject.toml                # Python dependencies, Ruff, mypy, and Pytest config
```

## Prerequisites

- **Python:** 3.12+
- **uv:** 0.13+
- **Node.js & npm:** Node.js 20+ / 22+ LTS

## Local Setup

1. **Create environment files** from templates (never commit `.env` or `apps/web/.env.local`):
   ```powershell
   Copy-Item .env.example .env
   Copy-Item apps/web/.env.example apps/web/.env.local
   ```
   - Root `.env`: set `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and optionally `AI_PROVIDER=groq`, `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-20b`, `GROQ_BASE_URL=https://api.groq.com/openai/v1`.
   - `apps/web/.env.local`: set `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`, `NEXT_PUBLIC_SITE_URL=http://localhost:3000` (set to `https://zelphi-workspace.vercel.app` in production), `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000`, and `NEXT_PUBLIC_MAX_UPLOAD_MB=10`.
   - **Never add `SUPABASE_SERVICE_ROLE_KEY`, `GROQ_API_KEY`, or `DATABASE_URL` to `apps/web/.env.local` or any `NEXT_PUBLIC_*` variable.**

2. **Install dependencies:**
   ```bash
   uv sync
   npm --prefix apps/web install
   ```

3. **Apply Supabase SQL migrations in order:**
   1. [`supabase/migrations/20261204000001_create_profiles_and_projects.sql`](supabase/migrations/20261204000001_create_profiles_and_projects.sql)
   2. [`supabase/migrations/20261204000002_create_datasets_and_storage.sql`](supabase/migrations/20261204000002_create_datasets_and_storage.sql)
   3. [`supabase/migrations/20261204000003_create_analysis_jobs_and_profiles.sql`](supabase/migrations/20261204000003_create_analysis_jobs_and_profiles.sql)
   4. [`supabase/migrations/20261204000004_create_preprocessing_configs.sql`](supabase/migrations/20261204000004_create_preprocessing_configs.sql)
   5. [`supabase/migrations/20261204000005_create_experiments_and_artifacts.sql`](supabase/migrations/20261204000005_create_experiments_and_artifacts.sql)
   6. [`supabase/migrations/20261204000006_create_reports.sql`](supabase/migrations/20261204000006_create_reports.sql)
   7. [`supabase/migrations/20261208000007_harden_storage_and_rls.sql`](supabase/migrations/20261208000007_harden_storage_and_rls.sql)

## Running Locally & Walkthrough

1. **Start the FastAPI backend** (`http://localhost:8000`):
   ```bash
   uv run uvicorn services.api.app.main:app --reload --port 8000
   ```
2. **Start the Next.js frontend** (`http://localhost:3000`):
   ```bash
   npm --prefix apps/web run dev
   ```
3. **Sample walkthrough:** Open `http://localhost:3000/`, download [`customer_churn_demo.csv`](apps/web/public/sample-datasets/customer_churn_demo.csv), sign in at `/auth`, create a project, upload the CSV, and run **Data Profile → EDA Workspace → Cleaning & Preprocessing → Model Lab → AI Insights → Reports**.

## Lint, Typecheck, and Tests

```bash
# Backend & ML lint, typecheck, unit/API/E2E tests
uv run ruff check .
uv run ruff format --check .
uv run mypy services ml tests
uv run pytest -v services/api/tests ml/tests tests/e2e/test_happy_path_e2e.py

# Frontend lint, typecheck, tests, and production build
npm --prefix apps/web run lint
npm --prefix apps/web run typecheck
npm --prefix apps/web test
npm --prefix apps/web run build
```

To also run the live Supabase integration & E2E tests (`tests/integration/test_*_live.py`, `tests/e2e/test_live_supabase_e2e.py`), set `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `TEST_USER_A_EMAIL`, `TEST_USER_A_PASSWORD`, `TEST_USER_B_EMAIL`, and `TEST_USER_B_PASSWORD` in `.env` and run `uv run pytest -v`.

## Deployment

See [`docs/deployment.md`](docs/deployment.md) for step-by-step instructions covering:
- **Backend on Render:** [`Dockerfile`](Dockerfile) + [`render.yaml`](render.yaml) (`APP_ENV=production`, `/health` probe, explicit `CORS_ORIGINS`, single-instance vs. Redis `RateLimitBackend` guidance).
- **Frontend on Vercel:** [`apps/web/vercel.json`](apps/web/vercel.json) + [`apps/web/.env.example`](apps/web/.env.example).

## Live Demo

Explore the live production deployment at **[https://zelphi-workspace.vercel.app](https://zelphi-workspace.vercel.app)** using your own tabular data or the bundled [`customer_churn_demo.csv`](apps/web/public/sample-datasets/customer_churn_demo.csv) sample dataset.

## Known Limitations & Resource Limits

- **Single-instance rate limiting & worker:** Default `InMemorySlidingWindowRateLimiter` and `ThreadPoolExecutor` worker run in-process; scale horizontally by plugging a Redis-backed `RateLimitBackend` and an external job queue.
- **Scale bounds:** Default `10 MB` upload cap (`MAX_UPLOAD_MB`), `5,000` max rows (`MAX_DATASET_ROWS`) / `200` max columns (`MAX_DATASET_COLUMNS`), and bounded 5,000-row batch inference/unsupervised/drift caps (`RANDOM_SEED`) so single-instance Free-tier deployments stay within memory limits.
- **PDF visualization scope:** Pure-Python PDF reports embed exact computed metrics, correlation summaries, and AI/fallback narrative without external C libraries; chart image rasterization is deferred.

## Milestone Status

| Milestone | Scope | Status |
|---|---|---|
| Milestone 0 | Repository and engineering foundation | Complete |
| Milestone 1 | Authentication, projects, and database | Complete |
| Milestone 2 | Dataset upload and inspection | Complete |
| Milestone 3 | Profiling and EDA | Complete |
| Milestone 4 | Cleaning and preprocessing | Complete |
| Milestone 5 | Model training and evaluation | Complete |
| Milestone 6 | AI explanations and reporting | Complete |
| Milestone 7 | Hardening, deployment, and portfolio release | Complete |
| Milestone 8 | Security Hardening, Rate Limiting & Storage Integrity | Complete |
| Production Release | Production Deployment & Live Verification | Complete |
