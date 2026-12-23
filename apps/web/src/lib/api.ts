import { isSupabaseConfigured, refreshAccessToken } from "@/lib/supabase";

export interface HealthResponse {
  status: "ok";
  service: string;
  version: string;
  environment: string;
  timestamp: string;
}

export interface Project {
  id: string;
  owner_id: string;
  name: string;
  description: string | null;
  created_at: string;
  updated_at: string;
  archived_at: string | null;
}

export interface ProjectListResponse {
  items: Project[];
  limit: number;
  offset: number;
  count: number;
}

export interface ProjectCreateInput {
  name: string;
  description?: string | null;
}

export interface ProjectUpdateInput {
  name?: string;
  description?: string | null;
  archived?: boolean;
}

export type SemanticDataType = "numeric" | "categorical" | "boolean" | "datetime" | "text";
export type SupportedFileType = "csv" | "xlsx";

export interface ColumnSchemaItem {
  name: string;
  safe_name: string;
  index: number;
  inferred_type: SemanticDataType;
  override_type: SemanticDataType | null;
  effective_type: SemanticDataType;
  null_count: number;
}

export interface DatasetSchemaPayload {
  memory_estimate_bytes: number;
  columns: ColumnSchemaItem[];
}

export interface Dataset {
  id: string;
  project_id: string;
  owner_id: string;
  name: string;
  storage_path: string;
  file_type: SupportedFileType;
  file_size_bytes: number;
  row_count: number | null;
  column_count: number | null;
  schema_json: DatasetSchemaPayload | null;
  status: "uploading" | "ready" | "failed";
  created_at: string;
}

export interface DatasetListResponse {
  items: Dataset[];
  limit: number;
  offset: number;
  count: number;
}

export interface DatasetPreviewResponse {
  dataset_id: string;
  name: string;
  file_type: SupportedFileType;
  row_count: number | null;
  column_count: number | null;
  offset: number;
  limit: number;
  columns: ColumnSchemaItem[];
  rows: Record<string, unknown>[];
}

interface ErrorEnvelopePayload {
  code?: string;
  message?: string;
  request_id?: string;
}

export class ApiError extends Error {
  status: number;
  code: string;
  requestId?: string;

  constructor(message: string, status: number, code = "API_ERROR", requestId?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export const SERVER_WAKING_MESSAGE =
  "Analysis server is waking up or temporarily unreachable. Please try again in a moment.";
export const SESSION_EXPIRED_MESSAGE = "Session expired — please sign in again.";

export function isTransientServerStatus(status: number): boolean {
  return status === 502 || status === 503 || status === 504;
}

let onAuthFailureHandler: ((message: string) => void) | null = null;

export function setOnAuthFailureHandler(handler: ((message: string) => void) | null): void {
  onAuthFailureHandler = handler;
}

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (configured && configured.length > 0) {
    return configured.replace(/\/+$/, "");
  }
  return "http://localhost:8000";
}

function mergeAuthHeaders(
  headers: HeadersInit | undefined,
  accessToken: string,
): Record<string, string> {
  const merged: Record<string, string> = {};
  if (headers instanceof Headers) {
    headers.forEach((value, key) => {
      merged[key] = value;
    });
  } else if (Array.isArray(headers)) {
    for (const [key, value] of headers) {
      merged[key] = value;
    }
  } else if (headers) {
    Object.assign(merged, headers);
  }
  merged.Authorization = `Bearer ${accessToken}`;
  return merged;
}

function isAbortLikeError(error: unknown, signal?: AbortSignal | null): boolean {
  if (signal?.aborted) {
    return true;
  }
  return error instanceof DOMException && error.name === "AbortError";
}

async function authorizedFetch(
  url: string,
  accessToken: string,
  init: RequestInit = {},
): Promise<Response> {
  const runFetch = async (token: string): Promise<Response> => {
    try {
      return await fetch(url, {
        ...init,
        headers: mergeAuthHeaders(init.headers, token),
      });
    } catch (error) {
      if (isAbortLikeError(error, init.signal)) {
        throw error;
      }
      if (error instanceof TypeError) {
        throw new ApiError(SERVER_WAKING_MESSAGE, 503, "SERVER_WAKING");
      }
      throw error;
    }
  };

  const response = await runFetch(accessToken);
  if (response.status !== 401 || init.signal?.aborted || !isSupabaseConfigured()) {
    return response;
  }

  const freshToken = await refreshAccessToken();
  if (!freshToken) {
    onAuthFailureHandler?.(SESSION_EXPIRED_MESSAGE);
    throw new ApiError(SESSION_EXPIRED_MESSAGE, 401, "SESSION_EXPIRED");
  }

  const retryResponse = await runFetch(freshToken);
  if (retryResponse.status === 401) {
    onAuthFailureHandler?.(SESSION_EXPIRED_MESSAGE);
    throw new ApiError(SESSION_EXPIRED_MESSAGE, 401, "SESSION_EXPIRED");
  }
  return retryResponse;
}

async function parseError(response: Response, fallbackMessage: string): Promise<ApiError> {
  try {
    const body = (await response.json()) as ErrorEnvelopePayload;
    if (body.message) {
      return new ApiError(
        body.message,
        response.status,
        body.code ?? `HTTP_${response.status}`,
        body.request_id,
      );
    }
    if (isTransientServerStatus(response.status)) {
      return new ApiError(SERVER_WAKING_MESSAGE, response.status, "SERVER_WAKING", body.request_id);
    }
    return new ApiError(
      fallbackMessage,
      response.status,
      body.code ?? `HTTP_${response.status}`,
      body.request_id,
    );
  } catch {
    if (isTransientServerStatus(response.status)) {
      return new ApiError(SERVER_WAKING_MESSAGE, response.status, "SERVER_WAKING");
    }
    return new ApiError(fallbackMessage, response.status, `HTTP_${response.status}`);
  }
}

export async function fetchApiHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const baseUrl = getApiBaseUrl();
  const response = await fetch(`${baseUrl}/api/v1/health`, {
    method: "GET",
    headers: { Accept: "application/json" },
    cache: "no-store",
    signal,
  });

  if (!response.ok) {
    throw new ApiError(
      `Health check failed with HTTP ${response.status}`,
      response.status,
      `HTTP_${response.status}`,
    );
  }

  const data = (await response.json()) as unknown;
  if (
    !data ||
    typeof data !== "object" ||
    (data as Partial<HealthResponse>).status !== "ok" ||
    typeof (data as Partial<HealthResponse>).service !== "string" ||
    typeof (data as Partial<HealthResponse>).version !== "string"
  ) {
    throw new Error("Unexpected health response payload.");
  }

  return data as HealthResponse;
}

export async function listProjects(
  accessToken: string,
  options?: { includeArchived?: boolean; limit?: number; offset?: number; signal?: AbortSignal },
): Promise<ProjectListResponse> {
  const params = new URLSearchParams();
  if (options?.includeArchived) {
    params.set("include_archived", "true");
  }
  if (options?.limit !== undefined) {
    params.set("limit", String(options.limit));
  }
  if (options?.offset !== undefined) {
    params.set("offset", String(options.offset));
  }
  const query = params.toString();
  const url = `${getApiBaseUrl()}/api/v1/projects${query ? `?${query}` : ""}`;
  const response = await authorizedFetch(url, accessToken, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
    cache: "no-store",
    signal: options?.signal,
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to load projects (HTTP ${response.status}).`);
  }

  return (await response.json()) as ProjectListResponse;
}

export async function createProject(
  accessToken: string,
  input: ProjectCreateInput,
): Promise<Project> {
  const response = await authorizedFetch(`${getApiBaseUrl()}/api/v1/projects`, accessToken, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
    },
    body: JSON.stringify(input),
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to create project (HTTP ${response.status}).`);
  }

  return (await response.json()) as Project;
}

export async function updateProject(
  accessToken: string,
  projectId: string,
  input: ProjectUpdateInput,
): Promise<Project> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/projects/${projectId}`,
    accessToken,
    {
      method: "PATCH",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(input),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to update project (HTTP ${response.status}).`);
  }

  return (await response.json()) as Project;
}

export async function getProject(
  accessToken: string,
  projectId: string,
  signal?: AbortSignal,
): Promise<Project> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/projects/${projectId}`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to load project (HTTP ${response.status}).`);
  }

  return (await response.json()) as Project;
}

export async function deleteProject(accessToken: string, projectId: string): Promise<void> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/projects/${projectId}`,
    accessToken,
    {
      method: "DELETE",
      headers: {
        Accept: "application/json",
      },
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to delete project (HTTP ${response.status}).`);
  }
}

export async function uploadDataset(
  accessToken: string,
  projectId: string,
  file: File,
): Promise<Dataset> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/projects/${projectId}/datasets`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
      },
      body: formData,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to upload dataset (HTTP ${response.status}).`);
  }

  return (await response.json()) as Dataset;
}

export async function listProjectDatasets(
  accessToken: string,
  projectId: string,
  options?: { limit?: number; offset?: number; signal?: AbortSignal },
): Promise<DatasetListResponse> {
  const params = new URLSearchParams();
  if (options?.limit !== undefined) {
    params.set("limit", String(options.limit));
  }
  if (options?.offset !== undefined) {
    params.set("offset", String(options.offset));
  }
  const query = params.toString();
  const url = `${getApiBaseUrl()}/api/v1/projects/${projectId}/datasets${query ? `?${query}` : ""}`;
  const response = await authorizedFetch(url, accessToken, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
    cache: "no-store",
    signal: options?.signal,
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to load project datasets (HTTP ${response.status}).`);
  }

  return (await response.json()) as DatasetListResponse;
}

export async function listDatasets(
  accessToken: string,
  options?: { projectId?: string; limit?: number; offset?: number; signal?: AbortSignal },
): Promise<DatasetListResponse> {
  const params = new URLSearchParams();
  if (options?.projectId) {
    params.set("project_id", options.projectId);
  }
  if (options?.limit !== undefined) {
    params.set("limit", String(options.limit));
  }
  if (options?.offset !== undefined) {
    params.set("offset", String(options.offset));
  }
  const query = params.toString();
  const url = `${getApiBaseUrl()}/api/v1/datasets${query ? `?${query}` : ""}`;
  const response = await authorizedFetch(url, accessToken, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
    cache: "no-store",
    signal: options?.signal,
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to load datasets (HTTP ${response.status}).`);
  }

  return (await response.json()) as DatasetListResponse;
}

export async function getDataset(
  accessToken: string,
  datasetId: string,
  signal?: AbortSignal,
): Promise<Dataset> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to load dataset (HTTP ${response.status}).`);
  }

  return (await response.json()) as Dataset;
}

export async function getDatasetPreview(
  accessToken: string,
  datasetId: string,
  options?: { limit?: number; offset?: number; signal?: AbortSignal },
): Promise<DatasetPreviewResponse> {
  const params = new URLSearchParams();
  if (options?.limit !== undefined) {
    params.set("limit", String(options.limit));
  }
  if (options?.offset !== undefined) {
    params.set("offset", String(options.offset));
  }
  const query = params.toString();
  const url = `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/preview${query ? `?${query}` : ""}`;
  const response = await authorizedFetch(url, accessToken, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
    cache: "no-store",
    signal: options?.signal,
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to load dataset preview (HTTP ${response.status}).`);
  }

  return (await response.json()) as DatasetPreviewResponse;
}

export async function updateDatasetSchema(
  accessToken: string,
  datasetId: string,
  overrides: Record<string, SemanticDataType | null>,
): Promise<Dataset> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/schema`,
    accessToken,
    {
      method: "PATCH",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ overrides }),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to update schema (HTTP ${response.status}).`);
  }

  return (await response.json()) as Dataset;
}

export type JobType = "profile" | "eda" | "train" | "report";
export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface AnalysisJob {
  id: string;
  dataset_id: string;
  owner_id: string;
  job_type: JobType;
  status: JobStatus;
  progress: number;
  error_code: string | null;
  error_message_safe: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface ProfileNumericStats {
  mean: number | null;
  median: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  q25: number | null;
  q50: number | null;
  q75: number | null;
  iqr: number | null;
  outlier_count: number;
  outlier_pct: number;
  skewness: number | null;
}

export interface ProfileCategoricalValue {
  value: string;
  count: number;
  pct: number;
}

export type PiiAction = "drop" | "mask" | "hash";

export type DerivedFeatureOp =
  | "ratio"
  | "difference"
  | "sum"
  | "product"
  | "log1p"
  | "square"
  | "abs"
  | "date_year"
  | "date_month"
  | "date_dayofweek"
  | "date_is_weekend";

export interface DerivedFeatureSpec {
  name: string;
  op: DerivedFeatureOp;
  source_col: string;
  secondary_col?: string | null;
}

export type PiiFinding = {
  column: string;
  pii_type: string;
  confidence: "high" | "medium" | "low";
  match_ratio: number;
  sample_count: number;
  recommended_action: PiiAction;
};

export interface ProfileColumnItem {
  name: string;
  safe_name: string;
  effective_type: SemanticDataType;
  non_null_count: number;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  cardinality_ratio: number;
  is_constant: boolean;
  is_potential_id: boolean;
  pii_finding?: PiiFinding | null;
  numeric_stats: ProfileNumericStats | null;
  categorical_stats: { top_values: ProfileCategoricalValue[]; other_count: number } | null;
  datetime_stats: { min_date: string | null; max_date: string | null; span_days: number | null } | null;
}

export interface DatasetProfilePayload {
  summary: {
    row_count: number;
    column_count: number;
    duplicate_row_count: number;
    duplicate_row_pct: number;
    total_missing_cells: number;
    total_missing_pct: number;
    memory_estimate_bytes: number;
    iqr_multiplier: number;
    constant_columns: string[];
    potential_id_columns: string[];
    high_missing_columns: string[];
    pii_findings?: PiiFinding[];
  };
  columns: ProfileColumnItem[];
}

export interface DatasetProfileResult {
  dataset_id: string;
  job_id: string;
  computed_at: string;
  profile: DatasetProfilePayload;
}

export interface EdaHistogramChart {
  column: string;
  bins: { label: string; bin_start: number; bin_end: number; count: number }[];
}

export interface EdaBoxPlot {
  column: string;
  min: number | null;
  whisker_low: number | null;
  q25: number | null;
  median: number | null;
  q75: number | null;
  whisker_high: number | null;
  max: number | null;
  outlier_count: number;
}

export interface EdaCategoricalChart {
  column: string;
  unique_count: number;
  bars: { category: string; count: number; pct: number }[];
}

export interface EdaCorrelationMatrix {
  columns: string[];
  matrix: (number | null)[][];
  top_pairs: { x: string; y: string; correlation: number }[];
  note: string;
}

export interface EdaScatterPlot {
  x_column: string;
  y_column: string;
  total_valid_points: number;
  sampled_points: number;
  points: { x: number | null; y: number | null }[];
}

export interface EdaTimeTrend {
  datetime_column: string;
  value_column: string | null;
  granularity: string;
  points: { period: string; count: number; mean_value: number | null }[];
}

export interface DatasetEdaPayload {
  total_row_count: number;
  analyzed_row_count: number;
  sampled: boolean;
  numeric_columns: string[];
  categorical_columns: string[];
  datetime_columns: string[];
  histograms: EdaHistogramChart[];
  box_plots: EdaBoxPlot[];
  categorical_bars: EdaCategoricalChart[];
  correlation_matrix: EdaCorrelationMatrix | null;
  scatter_plots: EdaScatterPlot[];
  time_trends: EdaTimeTrend[];
}

export interface DatasetEdaResult {
  dataset_id: string;
  job_id: string;
  computed_at: string;
  eda: DatasetEdaPayload;
}

export async function startDatasetProfile(
  accessToken: string,
  datasetId: string,
  iqrMultiplier = 1.5,
): Promise<AnalysisJob> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/profile`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ iqr_multiplier: iqrMultiplier }),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to start profiling (HTTP ${response.status}).`);
  }

  return (await response.json()) as AnalysisJob;
}

export async function getDatasetProfile(
  accessToken: string,
  datasetId: string,
  signal?: AbortSignal,
): Promise<DatasetProfileResult> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/profile`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to load profile (HTTP ${response.status}).`);
  }

  return (await response.json()) as DatasetProfileResult;
}

export async function startDatasetEda(
  accessToken: string,
  datasetId: string,
  options?: { selectedX?: string; selectedY?: string },
): Promise<AnalysisJob> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/eda`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        selected_x: options?.selectedX ?? null,
        selected_y: options?.selectedY ?? null,
      }),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to start EDA (HTTP ${response.status}).`);
  }

  return (await response.json()) as AnalysisJob;
}

export async function getDatasetEda(
  accessToken: string,
  datasetId: string,
  signal?: AbortSignal,
): Promise<DatasetEdaResult> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/eda`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to load EDA results (HTTP ${response.status}).`);
  }

  return (await response.json()) as DatasetEdaResult;
}

export async function getAnalysisJob(
  accessToken: string,
  jobId: string,
  signal?: AbortSignal,
): Promise<AnalysisJob> {
  const response = await authorizedFetch(`${getApiBaseUrl()}/api/v1/jobs/${jobId}`, accessToken, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
    cache: "no-store",
    signal,
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to fetch job status (HTTP ${response.status}).`);
  }

  return (await response.json()) as AnalysisJob;
}

export type MissingRowPolicy = "keep" | "drop_any" | "drop_target_only";
export type NumericImputationStrategy = "median" | "mean" | "constant" | "none";
export type CategoricalImputationStrategy = "most_frequent" | "constant" | "none";
export type NumericScalingStrategy = "standard" | "minmax" | "robust" | "none";
export type CategoricalEncodingStrategy = "onehot" | "ordinal" | "none";
export type OutlierMethod = "none" | "iqr_clip" | "iqr_drop_train";

export type PreprocessingConfig = {
  target_column: string | null;
  drop_columns: string[];
  selected_features: string[] | null;
  drop_duplicates: boolean;
  missing_row_policy: MissingRowPolicy;
  numeric_imputation: NumericImputationStrategy;
  numeric_fill_value: number;
  categorical_imputation: CategoricalImputationStrategy;
  categorical_fill_value: string;
  numeric_scaling: NumericScalingStrategy;
  categorical_encoding: CategoricalEncodingStrategy;
  outlier_method: OutlierMethod;
  outlier_iqr_multiplier: number;
  variance_threshold: number | null;
  test_size: number;
  random_seed: number;
  pii_actions?: Record<string, PiiAction>;
  derived_features?: DerivedFeatureSpec[];
};

export type PreprocessingConfigRecord = {
  id: string;
  dataset_id: string;
  owner_id: string;
  name: string;
  version: number;
  config_json: PreprocessingConfig;
  summary_json: Record<string, unknown> | null;
  is_default: boolean;
  created_at: string;
  updated_at: string;
};

export type PreprocessingConfigListResponse = {
  items: PreprocessingConfigRecord[];
  limit: number;
  offset: number;
  count: number;
};

export type PreprocessingOutlierSummaryItem = {
  column: string;
  lower_bound: number | null;
  upper_bound: number | null;
  train_outliers: number;
  test_outliers: number;
};

export type PreprocessingPreviewSummary = {
  rows_before: number;
  rows_after_cleaning: number;
  duplicates_removed: number;
  missing_rows_removed: number;
  train_rows: number;
  test_rows: number;
  train_outliers_removed: number;
  input_feature_count: number;
  output_feature_count: number;
  numeric_features: string[];
  categorical_features: string[];
  target_column: string | null;
  random_seed: number;
  test_size: number;
  fitted_on_train_only: boolean;
  derived_features_added?: number;
};

export type PreprocessingPreviewResponse = {
  dataset_id: string;
  summary: PreprocessingPreviewSummary;
  outlier_summary: PreprocessingOutlierSummaryItem[];
  output_columns: string[];
  train_preview_rows: Record<string, unknown>[];
  test_preview_rows: Record<string, unknown>[];
  warnings: string[];
  pipeline_steps: string[];
};

export async function previewPreprocessing(
  accessToken: string,
  datasetId: string,
  config: PreprocessingConfig,
  previewLimit = 25,
): Promise<PreprocessingPreviewResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/preprocessing/preview`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ config, preview_limit: previewLimit }),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to preview preprocessing (HTTP ${response.status}).`);
  }

  return (await response.json()) as PreprocessingPreviewResponse;
}

export async function listPreprocessingConfigs(
  accessToken: string,
  datasetId: string,
  signal?: AbortSignal,
): Promise<PreprocessingConfigListResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/preprocessing`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to load saved configurations (HTTP ${response.status}).`,
    );
  }

  return (await response.json()) as PreprocessingConfigListResponse;
}

export async function createPreprocessingConfig(
  accessToken: string,
  datasetId: string,
  payload: { name: string; config: PreprocessingConfig; is_default?: boolean },
): Promise<PreprocessingConfigRecord> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/preprocessing`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: payload.name,
        config: payload.config,
        is_default: payload.is_default ?? false,
      }),
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to save preprocessing configuration (HTTP ${response.status}).`,
    );
  }

  return (await response.json()) as PreprocessingConfigRecord;
}

export async function updatePreprocessingConfig(
  accessToken: string,
  configId: string,
  payload: { name?: string; config?: PreprocessingConfig; is_default?: boolean },
): Promise<PreprocessingConfigRecord> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/preprocessing/${configId}`,
    accessToken,
    {
      method: "PATCH",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to update preprocessing configuration (HTTP ${response.status}).`,
    );
  }

  return (await response.json()) as PreprocessingConfigRecord;
}

export async function deletePreprocessingConfig(
  accessToken: string,
  configId: string,
): Promise<void> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/preprocessing/${configId}`,
    accessToken,
    {
      method: "DELETE",
      headers: {
        Accept: "application/json",
      },
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to delete preprocessing configuration (HTTP ${response.status}).`,
    );
  }
}

function parseContentDispositionFilename(header: string | null, fallback: string): string {
  if (!header) {
    return fallback;
  }
  const quotedMatch = /filename="([^"]+)"/i.exec(header);
  const rawName = quotedMatch?.[1] ?? /filename=([^;]+)/i.exec(header)?.[1];
  if (!rawName) {
    return fallback;
  }
  const sanitized = rawName.trim().replaceAll(/["\\/]/g, "");
  return sanitized || fallback;
}

export async function exportCleanedDatasetCsv(
  accessToken: string,
  datasetId: string,
  configId: string,
): Promise<{ blob: Blob; filename: string }> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/preprocessing/${configId}/export-csv`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "text/csv",
      },
      cache: "no-store",
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to export cleaned CSV (HTTP ${response.status}).`,
    );
  }

  return {
    blob: await response.blob(),
    filename: parseContentDispositionFilename(
      response.headers.get("Content-Disposition"),
      `dataset_${datasetId}_cleaned.csv`,
    ),
  };
}

export async function exportCleanedDatasetCsvFromConfig(
  accessToken: string,
  datasetId: string,
  config: PreprocessingConfig,
): Promise<{ blob: Blob; filename: string }> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/preprocessing/export-csv`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "text/csv",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(config),
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to export cleaned CSV (HTTP ${response.status}).`,
    );
  }

  return {
    blob: await response.blob(),
    filename: parseContentDispositionFilename(
      response.headers.get("Content-Disposition"),
      `dataset_${datasetId}_cleaned.csv`,
    ),
  };
}

export type ClusteringRunRequestInput = {
  preprocessing_config_id?: string | null;
  selected_features?: string[] | null;
  n_clusters?: number;
  auto_k?: boolean;
  numeric_scaling?: "standard" | "minmax" | "robust";
  random_seed?: number;
};

export type ClusterKScanItem = {
  k: number;
  inertia: number;
  silhouette: number | null;
};

export type ClusterProfileItem = {
  cluster_id: number;
  label: string;
  count: number;
  percentage: number;
  numeric_means: Record<string, number | null>;
  categorical_modes: Record<string, string | null>;
};

export type ClusterPointItem = {
  x: number;
  y: number;
  cluster_id: number;
  row_index: number;
};

export type ClusteringRunResponse = {
  dataset_id: string;
  n_clusters: number;
  auto_k_used: boolean;
  k_scan: ClusterKScanItem[];
  row_count: number;
  sampled_for_scatter: boolean;
  scatter_point_count: number;
  feature_count: number;
  numeric_features: string[];
  categorical_features: string[];
  silhouette_score: number | null;
  inertia: number;
  explained_variance_ratio: number[];
  clusters: ClusterProfileItem[];
  points: ClusterPointItem[];
  warnings: string[];
  random_seed: number;
};

export async function runDatasetClustering(
  accessToken: string,
  datasetId: string,
  input: ClusteringRunRequestInput,
): Promise<ClusteringRunResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/clustering/run`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(input),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to run clustering (HTTP ${response.status}).`);
  }

  return (await response.json()) as ClusteringRunResponse;
}

export async function exportClusteredCsv(
  accessToken: string,
  datasetId: string,
  input: ClusteringRunRequestInput,
): Promise<{ blob: Blob; filename: string }> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/clustering/export-csv`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "text/csv",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(input),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to export clustered CSV (HTTP ${response.status}).`);
  }

  return {
    blob: await response.blob(),
    filename: parseContentDispositionFilename(
      response.headers.get("Content-Disposition"),
      `dataset_${datasetId}_clustered.csv`,
    ),
  };
}

export type AnomalyContamination = "auto" | number;

export type AnomalyRunRequestInput = {
  preprocessing_config_id?: string | null;
  selected_features?: string[] | null;
  contamination?: AnomalyContamination;
  numeric_scaling?: "standard" | "minmax" | "robust";
  random_seed?: number;
};

export type AnomalyPointItem = {
  x: number;
  y: number;
  is_anomaly: boolean;
  anomaly_score: number;
  row_index: number;
};

export type AnomalyFeatureDeviationItem = {
  feature: string;
  anomaly_mean: number;
  inlier_mean: number;
  z_shift: number;
  direction: "higher" | "lower";
};

export type AnomalyTopRowItem = {
  rank: number;
  row_index: number;
  anomaly_score: number;
  values: Record<string, string | number | boolean | null>;
};

export type AnomalyRunResponse = {
  dataset_id: string;
  contamination: AnomalyContamination;
  row_count: number;
  anomaly_count: number;
  anomaly_rate_pct: number;
  score_threshold: number;
  max_anomaly_score: number;
  min_anomaly_score: number;
  sampled_for_scatter: boolean;
  scatter_point_count: number;
  feature_count: number;
  numeric_features: string[];
  categorical_features: string[];
  display_columns: string[];
  explained_variance_ratio: number[];
  feature_deviations: AnomalyFeatureDeviationItem[];
  top_anomalies: AnomalyTopRowItem[];
  points: AnomalyPointItem[];
  warnings: string[];
  random_seed: number;
};

export async function runDatasetAnomalyDetection(
  accessToken: string,
  datasetId: string,
  input: AnomalyRunRequestInput,
): Promise<AnomalyRunResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/anomaly/run`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(input),
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to run anomaly detection (HTTP ${response.status}).`,
    );
  }

  return (await response.json()) as AnomalyRunResponse;
}

export async function exportAnomalyCsv(
  accessToken: string,
  datasetId: string,
  input: AnomalyRunRequestInput,
): Promise<{ blob: Blob; filename: string }> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/anomaly/export-csv`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "text/csv",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(input),
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to export anomaly CSV (HTTP ${response.status}).`,
    );
  }

  return {
    blob: await response.blob(),
    filename: parseContentDispositionFilename(
      response.headers.get("Content-Disposition"),
      `dataset_${datasetId}_anomalies.csv`,
    ),
  };
}

export type TaskType = "classification" | "regression";
export type SplitStrategy = "random" | "chronological";

export type TimeCandidateInfo = {
  column: string;
  valid_ratio: number;
  unique_timestamps: number;
  min_timestamp: string;
  max_timestamp: string;
  inferred_frequency: string;
  median_step_seconds: number;
  regularity_ratio: number;
  has_duplicates: boolean;
  duplicate_count: number;
  panel_warning: string | null;
};

export type TargetInspectResponse = {
  dataset_id: string;
  target_column: string;
  inferred_target_type: SemanticDataType;
  suggested_task: TaskType;
  rationale: string;
  row_count: number;
  non_null_count: number;
  null_count: number;
  unique_count: number;
  class_distribution: { label: string; count: number; ratio: number }[];
  numeric_summary: Record<string, number | null> | null;
  imbalance_warning: string | null;
  leakage_warnings: string[];
  time_candidates?: TimeCandidateInfo[];
  recommended_time_column?: string | null;
};

export type TrainedModelResult = {
  model_name: string;
  display_name: string;
  is_baseline: boolean;
  cv_mean?: number | null;
  cv_std?: number | null;
  metrics: {
    accuracy?: number | null;
    precision_macro?: number | null;
    precision_weighted?: number | null;
    recall_macro?: number | null;
    recall_weighted?: number | null;
    f1_macro?: number | null;
    f1_weighted?: number | null;
    roc_auc?: number | null;
    roc_auc_note?: string | null;
    positive_class?: string | null;
    averaging_notes?: string;
    confusion_matrix?: { labels: string[]; matrix: number[][] };
    per_class_metrics?: {
      label: string;
      precision: number | null;
      recall: number | null;
      f1: number | null;
      support: number;
    }[];
    mae?: number | null;
    mse?: number | null;
    rmse?: number | null;
    r2?: number | null;
    r2_note?: string | null;
    smape?: number | null;
    skill_vs_naive_pct?: number | null;
    actual_vs_predicted?: { actual: number | null; predicted: number | null }[];
    residuals?: { predicted: number | null; residual: number | null }[];
  };
};

export type ForecastMetricsPayload = {
  time_column: string;
  inferred_frequency: string;
  median_step_seconds: number;
  regularity_ratio: number;
  has_duplicates: boolean;
  duplicate_count: number;
  forecast_horizon: number;
  enable_lag_features: boolean;
  include_hour?: boolean;
  lag_columns: string[];
  calendar_columns: string[];
  expected_ts_features?: string[];
  exogenous_columns: string[];
  exogenous_strategy: "carry_forward_last_observed" | "pure_autoregressive_calendar" | string;
  split_timestamp: string;
  forecast_start_timestamp: string;
  residual_std: number | null;
  best_smape: number | null;
  skill_vs_naive_pct: number | null;
  naive_baseline: {
    rmse: number | null;
    mae: number | null;
    smape: number | null;
  };
  next_step_defaults?: Record<string, string | number | null>;
  train_tail: { timestamp: string; actual: number | null }[];
  held_out: {
    timestamp: string;
    actual: number | null;
    predicted: number | null;
    naive?: number | null;
  }[];
  future: {
    step: number;
    timestamp: string;
    forecast: number | null;
    lower_95: number | null;
    upper_95: number | null;
  }[];
};

export type FeatureImportanceItem = {
  feature: string;
  importance: number;
  normalized_importance: number;
};

export type PermutationImportanceItem = {
  feature: string;
  importance_mean: number;
  importance_std: number;
};

export type PermutationImportancePayload = {
  metric: string;
  n_repeats: number;
  sample_size: number;
  total_features: number;
  items: PermutationImportanceItem[];
};

export type PredictionContributionItem = {
  feature: string;
  value: string | number | null;
  baseline_value: string | number | null;
  impact: number;
  direction: "positive" | "negative" | "neutral";
};

export type ThresholdCurvePoint = {
  threshold: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  positive_rate: number;
};

export type BinaryThresholdCurve = {
  positive_label: string;
  negative_label: string;
  optimal_f1_threshold: number;
  points: ThresholdCurvePoint[];
};

export type CalibrationBin = {
  mean_predicted: number;
  fraction_positive: number;
};

export type BinaryCalibration = {
  brier_score: number;
  n_bins: number;
  strategy: string;
  bins: CalibrationBin[];
};

export type TopErrorRow = {
  row_index: number;
  actual: string | number;
  predicted: string | number;
  confidence?: number | null;
  residual?: number | null;
  abs_error?: number | null;
  features: Record<string, string | number | boolean | null>;
};

export type FeatureBoundItem =
  | {
      type: "numeric";
      min: number | null;
      p05: number | null;
      median: number | null;
      p95: number | null;
      max: number | null;
      std: number | null;
      is_integer: boolean;
    }
  | {
      type: "categorical";
      top_values: string[];
    };

export type ConformalConfidenceLevel = 0.8 | 0.9 | 0.95;
export type ConformalLevelKey = "0.80" | "0.90" | "0.95";

export type ConformalLevelSummary = {
  level: number;
  available: boolean;
  min_samples_required: number;
  q_hat?: number | null;
  avg_interval_width?: number | null;
  calibration_coverage?: number | null;
  relative_width_pct?: number | null;
  prob_threshold?: number | null;
  avg_set_size?: number | null;
  singleton_rate?: number | null;
  ambiguous_rate?: number | null;
  empty_set_rate?: number | null;
};

export type ConformalCalibrationPayload = {
  method: "split_conformal_residual" | "split_conformal_lac";
  task_type: TaskType;
  available: boolean;
  unavailable_reason?: string | null;
  calibration_n: number;
  scale_reference?: "iqr" | "std" | null;
  non_exchangeable_warning: boolean;
  warning?: string | null;
  levels: Record<ConformalLevelKey, ConformalLevelSummary>;
};

export type ConformalPredictionOutput = {
  confidence_level: number;
  available: boolean;
  calibration_n: number;
  non_exchangeable_warning: boolean;
  warning?: string | null;
  lower?: number | null;
  upper?: number | null;
  half_width?: number | null;
  prediction_set?: string[] | null;
  set_size?: number | null;
  is_singleton?: boolean | null;
  needs_review?: boolean | null;
  prob_threshold?: number | null;
};

export type ExperimentMetricsPayload = {
  task_type: TaskType;
  target_column: string;
  primary_metric: string;
  cv_folds?: number | null;
  cv_metric?: string | null;
  best_model_name: string;
  best_model_display_name: string;
  baseline_model_name: string;
  split: {
    split_strategy?: SplitStrategy;
    rows_before_cleaning: number;
    rows_after_cleaning: number;
    train_rows: number;
    test_rows: number;
    train_outliers_removed: number;
    test_size: number;
    random_seed: number;
    stratified: boolean;
    fitted_on_train_only: boolean;
  };
  class_distribution: { label: string; count: number; ratio: number }[];
  models: TrainedModelResult[];
  feature_importances?: FeatureImportanceItem[];
  feature_importance_method?: string | null;
  permutation_importance?: PermutationImportancePayload | null;
  threshold_curve?: BinaryThresholdCurve | null;
  calibration?: BinaryCalibration | null;
  top_errors?: TopErrorRow[] | null;
  feature_bounds?: Record<string, FeatureBoundItem> | null;
  conformal?: ConformalCalibrationPayload | null;
  forecast?: ForecastMetricsPayload | null;
  warnings: string[];
  disclosure: string;
};

export type ExperimentRecord = {
  id: string;
  project_id: string;
  dataset_id: string;
  preprocessing_config_id: string | null;
  job_id: string | null;
  owner_id: string;
  name: string;
  task_type: TaskType;
  target_column: string;
  status: JobStatus;
  config_json: {
    task_type: TaskType;
    target_column: string;
    models: string[];
    test_size: number;
    random_seed: number;
    stratify: boolean;
    cv_folds?: 3 | 5 | null;
    split_strategy?: SplitStrategy;
    time_column?: string | null;
    forecast_horizon?: number;
    enable_lag_features?: boolean;
    preprocessing: PreprocessingConfig;
  };
  metrics_json: ExperimentMetricsPayload | null;
  best_model_name: string | null;
  artifact_path: string | null;
  error_code: string | null;
  error_message_safe: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
};

export type ExperimentListResponse = {
  items: ExperimentRecord[];
  limit: number;
  offset: number;
  count: number;
};

export type ExperimentComparisonEntry = {
  experiment_id: string;
  name: string;
  dataset_id: string;
  target_column: string;
  task_type: TaskType;
  status: JobStatus;
  best_model_name: string | null;
  best_metrics: Record<string, unknown>;
  baseline_model_name: string | null;
  baseline_metrics: Record<string, unknown>;
  config_summary?: Record<string, unknown>;
  created_at: string;
};

export type ExperimentCompareResponse = {
  task_type: TaskType;
  primary_metric: string;
  items: ExperimentComparisonEntry[];
};

export async function inspectDatasetTarget(
  accessToken: string,
  datasetId: string,
  targetColumn: string,
): Promise<TargetInspectResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/target-inspect`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ target_column: targetColumn }),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to inspect target column (HTTP ${response.status}).`);
  }

  return (await response.json()) as TargetInspectResponse;
}

export async function createExperiment(
  accessToken: string,
  datasetId: string,
  payload: {
    name?: string;
    task_type: TaskType;
    target_column: string;
    models: string[];
    test_size?: number;
    random_seed?: number;
    stratify?: boolean;
    cv_folds?: 3 | 5 | null;
    split_strategy?: SplitStrategy;
    time_column?: string | null;
    forecast_horizon?: number;
    enable_lag_features?: boolean;
    preprocessing_config_id?: string | null;
    preprocessing?: PreprocessingConfig | null;
  },
): Promise<ExperimentRecord> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/experiments`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to start training experiment (HTTP ${response.status}).`);
  }

  return (await response.json()) as ExperimentRecord;
}

export async function listExperiments(
  accessToken: string,
  options?: {
    projectId?: string;
    datasetId?: string;
    taskType?: TaskType;
    status?: JobStatus;
    limit?: number;
    offset?: number;
    signal?: AbortSignal;
  },
): Promise<ExperimentListResponse> {
  const params = new URLSearchParams();
  if (options?.projectId) {
    params.set("project_id", options.projectId);
  }
  if (options?.datasetId) {
    params.set("dataset_id", options.datasetId);
  }
  if (options?.taskType) {
    params.set("task_type", options.taskType);
  }
  if (options?.status) {
    params.set("status", options.status);
  }
  if (options?.limit !== undefined) {
    params.set("limit", String(options.limit));
  }
  if (options?.offset !== undefined) {
    params.set("offset", String(options.offset));
  }
  const query = params.toString();
  const url = `${getApiBaseUrl()}/api/v1/experiments${query ? `?${query}` : ""}`;
  const response = await authorizedFetch(url, accessToken, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
    cache: "no-store",
    signal: options?.signal,
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to load experiments (HTTP ${response.status}).`);
  }

  return (await response.json()) as ExperimentListResponse;
}

export async function listDatasetExperiments(
  accessToken: string,
  datasetId: string,
  signal?: AbortSignal,
): Promise<ExperimentListResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/experiments`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to load experiments (HTTP ${response.status}).`);
  }

  return (await response.json()) as ExperimentListResponse;
}

export async function listProjectExperiments(
  accessToken: string,
  projectId: string,
  signal?: AbortSignal,
): Promise<ExperimentListResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/projects/${projectId}/experiments`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to load project experiments (HTTP ${response.status}).`,
    );
  }

  return (await response.json()) as ExperimentListResponse;
}

export async function getExperiment(
  accessToken: string,
  experimentId: string,
  signal?: AbortSignal,
): Promise<ExperimentRecord> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to load experiment (HTTP ${response.status}).`);
  }

  return (await response.json()) as ExperimentRecord;
}

export async function compareExperiments(
  accessToken: string,
  experimentIds: string[],
): Promise<ExperimentCompareResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/compare`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ experiment_ids: experimentIds }),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to compare experiments (HTTP ${response.status}).`);
  }

  return (await response.json()) as ExperimentCompareResponse;
}

export async function deleteExperiment(accessToken: string, experimentId: string): Promise<void> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}`,
    accessToken,
    {
      method: "DELETE",
      headers: {
        Accept: "application/json",
      },
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to delete experiment (HTTP ${response.status}).`);
  }
}

export type InferenceFeatureSchema = {
  name: string;
  kind: "numeric" | "categorical";
  default_value: number | string | null;
  options: string[] | null;
};

export type InferenceSchemaResponse = {
  experiment_id: string;
  experiment_name: string;
  task_type: TaskType;
  target_column: string;
  best_model_name: string | null;
  features: InferenceFeatureSchema[];
  classes: string[] | null;
  feature_importances?: FeatureImportanceItem[];
  feature_importance_method?: string | null;
  conformal?: ConformalCalibrationPayload | null;
  derived_features?: DerivedFeatureSpec[];
};

export type PredictionProbability = {
  label: string;
  probability: number;
};

export type PredictResponse = {
  experiment_id: string;
  task_type: TaskType;
  target_column: string;
  best_model_name: string | null;
  predicted_value: string | number;
  probabilities: PredictionProbability[] | null;
  contributions?: PredictionContributionItem[];
  conformal?: ConformalPredictionOutput | null;
  warnings: string[];
};

export async function getExperimentInferenceSchema(
  accessToken: string,
  experimentId: string,
  signal?: AbortSignal,
): Promise<InferenceSchemaResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}/inference-schema`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to load inference schema (HTTP ${response.status}).`,
    );
  }

  return (await response.json()) as InferenceSchemaResponse;
}

export async function predictWithExperiment(
  accessToken: string,
  experimentId: string,
  inputs: Record<string, string | number | null>,
  confidenceLevel?: ConformalConfidenceLevel,
): Promise<PredictResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}/predict`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(
        confidenceLevel !== undefined ? { inputs, confidence_level: confidenceLevel } : { inputs },
      ),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to run prediction (HTTP ${response.status}).`);
  }

  return (await response.json()) as PredictResponse;
}

export async function predictBatchWithExperiment(
  accessToken: string,
  experimentId: string,
  file: File,
  options?: {
    includeConformal?: boolean;
    confidenceLevel?: ConformalConfidenceLevel;
  },
): Promise<{ blob: Blob; filename: string }> {
  const formData = new FormData();
  formData.append("file", file);

  const queryParams = options?.includeConformal
    ? `?include_conformal=true&confidence_level=${options.confidenceLevel ?? 0.9}`
    : "";

  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}/predict-batch${queryParams}`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "text/csv",
      },
      body: formData,
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to score batch CSV predictions (HTTP ${response.status}).`,
    );
  }

  return {
    blob: await response.blob(),
    filename: parseContentDispositionFilename(
      response.headers.get("Content-Disposition"),
      `predictions_${experimentId}.csv`,
    ),
  };
}

export type DriftStatus = "stable" | "moderate" | "significant";

export type DriftBinItem = {
  label: string;
  baseline_pct: number;
  batch_pct: number;
};

export type FeatureDriftItem = {
  feature: string;
  kind: "numeric" | "categorical";
  psi: number | null;
  status: DriftStatus;
  ks_stat: number | null;
  ks_pvalue: number | null;
  missing_rate_baseline: number;
  missing_rate_batch: number;
  missing_rate_delta: number;
  baseline_mean: number | null;
  batch_mean: number | null;
  baseline_std: number | null;
  batch_std: number | null;
  unseen_count: number;
  unseen_row_pct: number;
  unseen_values: string[];
  bins: DriftBinItem[];
};

export type PredictionDriftSummary = {
  task_type: TaskType;
  target_column: string;
  psi: number | null;
  status: DriftStatus;
  ks_stat: number | null;
  ks_pvalue: number | null;
  baseline_mean: number | null;
  batch_mean: number | null;
  baseline_std: number | null;
  batch_std: number | null;
  unseen_count: number;
  unseen_values: string[];
  bins: DriftBinItem[];
};

export type DriftReportResponse = {
  experiment_id: string;
  dataset_id: string;
  task_type: TaskType;
  target_column: string;
  overall_status: DriftStatus;
  baseline_row_count: number;
  batch_row_count: number;
  baseline_sampled: boolean;
  features_evaluated: number;
  drifted_features_count: number;
  moderate_features_count: number;
  unseen_category_features_count: number;
  missing_spike_features_count: number;
  prediction_drift: PredictionDriftSummary | null;
  features: FeatureDriftItem[];
  warnings: string[];
};

export async function analyzeBatchDrift(
  accessToken: string,
  experimentId: string,
  file: File,
  signal?: AbortSignal,
): Promise<DriftReportResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}/drift`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
      },
      body: formData,
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(
      response,
      `Failed to analyze batch drift (HTTP ${response.status}).`,
    );
  }

  return (await response.json()) as DriftReportResponse;
}

export type ExplanationScope = "profile" | "eda" | "experiment" | "dataset_overview";
export type ReportType = "full" | "profile_eda" | "experiment";
export type ReportStyle = "executive" | "technical" | "concise" | "stakeholder";

export interface ExplanationRequestInput {
  scope: ExplanationScope;
  experiment_id?: string | null;
  focus_columns?: string[];
  question?: string | null;
}

export interface ExplanationResponse {
  dataset_id: string;
  scope: ExplanationScope;
  experiment_id: string | null;
  is_ai_assisted: boolean;
  label: string;
  model_name: string | null;
  prompt_version: string;
  narrative: string;
  key_points: string[];
  caveats: string[];
  fallback_used: boolean;
  fallback_reason: string | null;
  grounded_summary: Record<string, unknown>;
  generated_at: string;
}

export interface ReportCreateInput {
  dataset_id: string;
  experiment_id?: string | null;
  title?: string | null;
  report_type: ReportType;
  include_profile?: boolean;
  include_eda?: boolean;
  include_experiment?: boolean;
  include_ai_summary?: boolean;
  report_style?: ReportStyle;
  custom_prompt?: string | null;
}

export interface ReportRecord {
  id: string;
  project_id: string;
  dataset_id: string;
  experiment_id: string | null;
  owner_id: string;
  title: string;
  report_type: ReportType;
  sections_json: {
    include_profile?: boolean;
    include_eda?: boolean;
    include_experiment?: boolean;
    include_ai_summary?: boolean;
    ai_assisted_used?: boolean;
    report_style?: ReportStyle | null;
    has_custom_prompt?: boolean;
    custom_prompt?: string | null;
    package_versions?: Record<string, string>;
  };
  storage_path: string;
  content_type: string;
  file_size_bytes: number;
  include_ai_summary: boolean;
  ai_model: string | null;
  prompt_version: string | null;
  created_at: string;
}

export interface ReportListResponse {
  items: ReportRecord[];
  limit: number;
  offset: number;
  count: number;
}

export async function explainDataset(
  accessToken: string,
  datasetId: string,
  input: ExplanationRequestInput,
): Promise<ExplanationResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/explanations`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(input),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to generate explanation (HTTP ${response.status}).`);
  }

  return (await response.json()) as ExplanationResponse;
}

export async function createProjectReport(
  accessToken: string,
  projectId: string,
  input: ReportCreateInput,
): Promise<ReportRecord> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/projects/${projectId}/reports`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(input),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to generate report (HTTP ${response.status}).`);
  }

  return (await response.json()) as ReportRecord;
}

export async function listReports(
  accessToken: string,
  signal?: AbortSignal,
): Promise<ReportListResponse> {
  const response = await authorizedFetch(`${getApiBaseUrl()}/api/v1/reports`, accessToken, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
    cache: "no-store",
    signal,
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to load reports (HTTP ${response.status}).`);
  }

  return (await response.json()) as ReportListResponse;
}

export async function listProjectReports(
  accessToken: string,
  projectId: string,
  signal?: AbortSignal,
): Promise<ReportListResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/projects/${projectId}/reports`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to load project reports (HTTP ${response.status}).`);
  }

  return (await response.json()) as ReportListResponse;
}

export async function previewReportPdf(
  accessToken: string,
  reportId: string,
  signal?: AbortSignal,
): Promise<Blob> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/reports/${reportId}/preview`,
    accessToken,
    {
      method: "GET",
      headers: {
        Accept: "application/pdf",
      },
      cache: "no-store",
      signal,
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to load PDF preview (HTTP ${response.status}).`);
  }

  const contentType = response.headers.get("content-type")?.toLowerCase() ?? "";
  if (contentType && !contentType.includes("application/pdf")) {
    throw new Error("The report PDF could not be displayed because the response was invalid.");
  }

  const blob = await response.blob();
  if (blob.size === 0) {
    throw new Error("The report PDF could not be displayed because the file is empty.");
  }

  return blob;
}

export async function downloadReportPdf(accessToken: string, reportId: string): Promise<Blob> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/reports/${reportId}/download`,
    accessToken,
    {
      method: "GET",
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to download PDF report (HTTP ${response.status}).`);
  }

  return await response.blob();
}

export async function deleteReport(accessToken: string, reportId: string): Promise<void> {
  const response = await authorizedFetch(`${getApiBaseUrl()}/api/v1/reports/${reportId}`, accessToken, {
    method: "DELETE",
    headers: {
      Accept: "application/json",
    },
  });

  if (!response.ok) {
    throw await parseError(response, `Failed to delete report (HTTP ${response.status}).`);
  }
}

export async function exportDatasetAnalysis(
  accessToken: string,
  datasetId: string,
  format: "json" | "csv",
  section: "profile" | "eda" | "all",
): Promise<Blob> {
  const params = new URLSearchParams({ format, section });
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/datasets/${datasetId}/exports/analysis?${params.toString()}`,
    accessToken,
    {
      method: "GET",
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to export analysis (HTTP ${response.status}).`);
  }

  return await response.blob();
}

export async function exportExperimentMetrics(
  accessToken: string,
  experimentId: string,
  format: "json" | "csv",
): Promise<Blob> {
  const params = new URLSearchParams({ format });
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}/exports/metrics?${params.toString()}`,
    accessToken,
    {
      method: "GET",
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to export experiment metrics (HTTP ${response.status}).`);
  }

  return await response.blob();
}

export async function exportExperimentModel(
  accessToken: string,
  experimentId: string,
  acknowledgeSecurityWarning: boolean,
): Promise<Blob> {
  const params = new URLSearchParams({
    acknowledge_security_warning: acknowledgeSecurityWarning ? "true" : "false",
  });
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}/exports/model?${params.toString()}`,
    accessToken,
    {
      method: "GET",
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to export model artifact (HTTP ${response.status}).`);
  }

  return await response.blob();
}

const MODEL_DISPLAY_OVERRIDES: Record<string, string> = {
  sgd_classifier: "SGD Classifier",
  elastic_net: "ElasticNet Regression",
  extra_trees_classifier: "Extra Trees Classifier",
  extra_trees_regressor: "Extra Trees Regressor",
};

export function formatModelName(name: string | null | undefined): string {
  if (!name) return "—";
  const override = MODEL_DISPLAY_OVERRIDES[name];
  if (override) return override;
  return name
    .split("_")
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

export type FairnessEvaluationScope = "auto" | "held_out" | "full_dataset";
export type FairnessEvaluatedOn = "held_out" | "full_dataset";

export type FairnessAuditRequest = {
  slice_column: string;
  positive_label?: string | null;
  reference_group?: string | null;
  num_bins?: number;
  evaluation_scope?: FairnessEvaluationScope;
};

export type FairnessSubgroupMetric = {
  group: string;
  count: number;
  low_sample: boolean;
  positive_rate?: number | null;
  actual_positive_rate?: number | null;
  accuracy?: number | null;
  precision?: number | null;
  recall?: number | null;
  fpr?: number | null;
  f1?: number | null;
  mean_actual?: number | null;
  mean_predicted?: number | null;
  rmse?: number | null;
  mae?: number | null;
  mean_residual?: number | null;
};

export type FairnessSummary = {
  headline_group_count: number;
  low_sample_excluded_count: number;
  demographic_parity_diff?: number | null;
  disparate_impact_ratio?: number | null;
  passes_four_fifths_rule?: boolean | null;
  equal_opportunity_gap?: number | null;
  equalized_odds_gap?: number | null;
  worst_group_rmse?: number | null;
  best_group_rmse?: number | null;
  worst_group_rmse_ratio?: number | null;
  max_abs_mean_residual?: number | null;
};

export type FairnessAuditResponse = {
  experiment_id: string;
  dataset_id: string;
  task_type: TaskType;
  target_column: string;
  slice_column: string;
  slice_kind: "numeric_binned" | "categorical";
  evaluated_on: FairnessEvaluatedOn;
  evaluated_rows: number;
  reference_group: string;
  positive_label?: string | null;
  available_classes: string[];
  scope_disclosure: string;
  summary: FairnessSummary;
  subgroups: FairnessSubgroupMetric[];
  warnings: string[];
};

export async function runExperimentFairnessAudit(
  accessToken: string,
  experimentId: string,
  payload: FairnessAuditRequest,
): Promise<FairnessAuditResponse> {
  const response = await authorizedFetch(
    `${getApiBaseUrl()}/api/v1/experiments/${experimentId}/fairness-audit`,
    accessToken,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    },
  );

  if (!response.ok) {
    throw await parseError(response, `Failed to run fairness audit (HTTP ${response.status}).`);
  }

  return (await response.json()) as FairnessAuditResponse;
}
