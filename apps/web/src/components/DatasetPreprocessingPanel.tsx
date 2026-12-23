"use client";

import { useCallback, useEffect, useMemo, useState } from "react";

import {
  createPreprocessingConfig,
  deletePreprocessingConfig,
  exportCleanedDatasetCsv,
  exportCleanedDatasetCsvFromConfig,
  getDatasetProfile,
  listPreprocessingConfigs,
  previewPreprocessing,
  type CategoricalEncodingStrategy,
  type CategoricalImputationStrategy,
  type ColumnSchemaItem,
  type DerivedFeatureOp,
  type DerivedFeatureSpec,
  type MissingRowPolicy,
  type NumericImputationStrategy,
  type NumericScalingStrategy,
  type OutlierMethod,
  type PiiAction,
  type PiiFinding,
  type PreprocessingConfig,
  type PreprocessingConfigRecord,
  type PreprocessingPreviewResponse,
} from "@/lib/api";

const NON_PERSON_NAME_ALLOWLIST = new Set([
  "product_name",
  "company_name",
  "org_name",
  "organization_name",
  "file_name",
  "filename",
  "dataset_name",
  "model_name",
  "project_name",
  "store_name",
  "city_name",
  "country_name",
  "state_name",
  "category_name",
  "brand_name",
  "plan_name",
  "item_name",
]);

const PERSON_NAME_EXACT = new Set([
  "full_name",
  "first_name",
  "last_name",
  "fname",
  "lname",
  "customer_name",
  "patient_name",
  "employee_name",
  "person_name",
  "client_name",
  "contact_name",
  "applicant_name",
]);

function inferClientPiiHints(columns: ColumnSchemaItem[]): PiiFinding[] {
  const hints: PiiFinding[] = [];
  for (const col of columns) {
    if (col.effective_type === "boolean" || col.effective_type === "datetime") continue;
    const norm = col.name
      .trim()
      .toLowerCase()
      .replaceAll(/[^a-z0-9]+/g, "_")
      .replaceAll(/^_+|_+$/g, "");
    if (!norm) continue;
    const tokens = new Set(norm.split("_").filter(Boolean));
    if (tokens.has("email") || tokens.has("mail")) {
      hints.push({
        column: col.name,
        pii_type: "email",
        confidence: "medium",
        match_ratio: 0,
        sample_count: 0,
        recommended_action: "mask",
      });
    } else if (
      tokens.has("ssn") ||
      tokens.has("tin") ||
      tokens.has("passport") ||
      norm.includes("social_security") ||
      norm.includes("tax_id") ||
      norm.includes("national_id")
    ) {
      hints.push({
        column: col.name,
        pii_type: "ssn_or_gov_id_like",
        confidence: "medium",
        match_ratio: 0,
        sample_count: 0,
        recommended_action: "drop",
      });
    } else if (
      norm.includes("credit_card") ||
      norm.includes("payment_card") ||
      tokens.has("card") ||
      tokens.has("pan")
    ) {
      hints.push({
        column: col.name,
        pii_type: "credit_card_like",
        confidence: "medium",
        match_ratio: 0,
        sample_count: 0,
        recommended_action: "drop",
      });
    } else if (
      norm === "ip" ||
      norm === "ip_address" ||
      norm === "ip_addr" ||
      norm === "client_ip" ||
      norm === "remote_ip"
    ) {
      hints.push({
        column: col.name,
        pii_type: "ip_address",
        confidence: "medium",
        match_ratio: 0,
        sample_count: 0,
        recommended_action: "mask",
      });
    } else if (
      tokens.has("phone") ||
      tokens.has("mobile") ||
      tokens.has("tel") ||
      tokens.has("telephone") ||
      tokens.has("cell") ||
      tokens.has("whatsapp")
    ) {
      hints.push({
        column: col.name,
        pii_type: "phone",
        confidence: "medium",
        match_ratio: 0,
        sample_count: 0,
        recommended_action: "mask",
      });
    } else if (
      col.effective_type !== "numeric" &&
      !NON_PERSON_NAME_ALLOWLIST.has(norm) &&
      (PERSON_NAME_EXACT.has(norm) ||
        norm.endsWith("_first_name") ||
        norm.endsWith("_last_name") ||
        norm.endsWith("_full_name") ||
        norm.endsWith("_person_name"))
    ) {
      hints.push({
        column: col.name,
        pii_type: "name_hint",
        confidence: "low",
        match_ratio: 0,
        sample_count: 0,
        recommended_action: "drop",
      });
    }
  }
  return hints;
}

const MAX_DERIVED_FEATURES = 15;
const DERIVED_NAME_PATTERN = /^[a-zA-Z_][a-zA-Z0-9_]{0,63}$/;
const RESERVED_DERIVED_PREFIXES = ["ts_", "predicted_", "conformal_"];

type DerivedOpMeta = {
  op: DerivedFeatureOp;
  label: string;
  binary: boolean;
  datetime: boolean;
  suffix: string;
  joiner?: string;
};

const DERIVED_OP_OPTIONS: DerivedOpMeta[] = [
  { op: "ratio", label: "Ratio (A / B)", binary: true, datetime: false, suffix: "", joiner: "over" },
  {
    op: "difference",
    label: "Difference (A - B)",
    binary: true,
    datetime: false,
    suffix: "",
    joiner: "minus",
  },
  { op: "sum", label: "Sum (A + B)", binary: true, datetime: false, suffix: "", joiner: "plus" },
  {
    op: "product",
    label: "Product (A × B)",
    binary: true,
    datetime: false,
    suffix: "",
    joiner: "times",
  },
  { op: "log1p", label: "Log1p", binary: false, datetime: false, suffix: "log1p" },
  { op: "square", label: "Square", binary: false, datetime: false, suffix: "sq" },
  { op: "abs", label: "Absolute Value", binary: false, datetime: false, suffix: "abs" },
  { op: "date_year", label: "Date: Year", binary: false, datetime: true, suffix: "year" },
  { op: "date_month", label: "Date: Month", binary: false, datetime: true, suffix: "month" },
  {
    op: "date_dayofweek",
    label: "Date: Day of Week",
    binary: false,
    datetime: true,
    suffix: "dayofweek",
  },
  {
    op: "date_is_weekend",
    label: "Date: Is Weekend",
    binary: false,
    datetime: true,
    suffix: "is_weekend",
  },
];

function getDerivedOpMeta(op: DerivedFeatureOp): DerivedOpMeta {
  return DERIVED_OP_OPTIONS.find((item) => item.op === op) ?? DERIVED_OP_OPTIONS[0]!;
}

function sanitizeIdentifierPart(raw: string): string {
  const cleaned = raw
    .trim()
    .toLowerCase()
    .replaceAll(/[^a-z0-9_]+/g, "_")
    .replaceAll(/^_+|_+$/g, "");
  return cleaned || "col";
}

function suggestDerivedFeatureName(
  op: DerivedFeatureOp,
  sourceCol: string,
  secondaryCol: string,
): string {
  const meta = getDerivedOpMeta(op);
  const left = sanitizeIdentifierPart(sourceCol);
  let candidate =
    meta.binary && secondaryCol
      ? `${left}_${meta.joiner ?? meta.op}_${sanitizeIdentifierPart(secondaryCol)}`
      : `${left}_${meta.suffix || meta.op}`;
  if (!/^[a-zA-Z_]/.test(candidate)) {
    candidate = `feat_${candidate}`;
  }
  const lower = candidate.toLowerCase();
  if (RESERVED_DERIVED_PREFIXES.some((prefix) => lower.startsWith(prefix))) {
    candidate = `feat_${candidate}`;
  }
  return candidate.slice(0, 64);
}

function formatDerivedFormula(spec: DerivedFeatureSpec): string {
  if (spec.op === "ratio") return `${spec.source_col} / ${spec.secondary_col ?? ""}`;
  if (spec.op === "difference") return `${spec.source_col} - ${spec.secondary_col ?? ""}`;
  if (spec.op === "sum") return `${spec.source_col} + ${spec.secondary_col ?? ""}`;
  if (spec.op === "product") return `${spec.source_col} × ${spec.secondary_col ?? ""}`;
  if (spec.op === "log1p") return `log1p(${spec.source_col})`;
  if (spec.op === "square") return `(${spec.source_col})²`;
  if (spec.op === "abs") return `abs(${spec.source_col})`;
  if (spec.op === "date_year") return `year(${spec.source_col})`;
  if (spec.op === "date_month") return `month(${spec.source_col})`;
  if (spec.op === "date_dayofweek") return `dayofweek(${spec.source_col})`;
  return `is_weekend(${spec.source_col})`;
}

const DEFAULT_CONFIG: PreprocessingConfig = {
  target_column: null,
  drop_columns: [],
  selected_features: null,
  drop_duplicates: false,
  missing_row_policy: "keep",
  numeric_imputation: "median",
  numeric_fill_value: 0,
  categorical_imputation: "most_frequent",
  categorical_fill_value: "missing",
  numeric_scaling: "standard",
  categorical_encoding: "onehot",
  outlier_method: "none",
  outlier_iqr_multiplier: 1.5,
  variance_threshold: null,
  test_size: 0.2,
  random_seed: 42,
  pii_actions: {},
  derived_features: [],
};

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

export function DatasetPreprocessingPanel({
  datasetId,
  accessToken,
  columns,
}: {
  datasetId: string;
  accessToken: string;
  columns: ColumnSchemaItem[];
}) {
  const [config, setConfig] = useState<PreprocessingConfig>(DEFAULT_CONFIG);
  const [configName, setConfigName] = useState("Baseline Preprocessing");
  const [isDefault, setIsDefault] = useState(true);
  const [varianceInput, setVarianceInput] = useState("");

  const [savedConfigs, setSavedConfigs] = useState<PreprocessingConfigRecord[]>([]);
  const [loadingConfigs, setLoadingConfigs] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [exportingForm, setExportingForm] = useState(false);
  const [exportingId, setExportingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [preview, setPreview] = useState<PreprocessingPreviewResponse | null>(null);
  const [splitTab, setSplitTab] = useState<"train" | "test">("train");
  const [profilePiiFindings, setProfilePiiFindings] = useState<PiiFinding[] | null>(null);

  const [derivedOp, setDerivedOp] = useState<DerivedFeatureOp>("ratio");
  const [derivedSourceCol, setDerivedSourceCol] = useState("");
  const [derivedSecondaryCol, setDerivedSecondaryCol] = useState("");
  const [derivedName, setDerivedName] = useState("");
  const [derivedNameEdited, setDerivedNameEdited] = useState(false);
  const [derivedError, setDerivedError] = useState<string | null>(null);

  const loadSavedConfigs = useCallback(
    async (signal?: AbortSignal) => {
      setLoadingConfigs(true);
      try {
        const res = await listPreprocessingConfigs(accessToken, datasetId, signal);
        setSavedConfigs(res.items);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorMessage(
          error instanceof Error ? error.message : "Failed to load saved configurations.",
        );
      } finally {
        setLoadingConfigs(false);
      }
    },
    [accessToken, datasetId],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadSavedConfigs(controller.signal);
    void getDatasetProfile(accessToken, datasetId, controller.signal)
      .then((res) => {
        setProfilePiiFindings(res.profile.summary.pii_findings ?? []);
      })
      .catch(() => {
        // Silently ignore missing (404) profile so unprofiled datasets stay clean.
      });
    return () => controller.abort();
  }, [accessToken, datasetId, loadSavedConfigs]);

  const effectivePiiFindings = useMemo<PiiFinding[]>(() => {
    const byCol = new Map<string, PiiFinding>();
    for (const hint of inferClientPiiHints(columns)) {
      byCol.set(hint.column, hint);
    }
    for (const finding of profilePiiFindings ?? []) {
      byCol.set(finding.column, finding);
    }
    for (const colName of Object.keys(config.pii_actions ?? {})) {
      if (!byCol.has(colName)) {
        byCol.set(colName, {
          column: colName,
          pii_type: "configured_guardrail",
          confidence: "low",
          match_ratio: 0,
          sample_count: 0,
          recommended_action: "drop",
        });
      }
    }
    return Array.from(byCol.values());
  }, [columns, config.pii_actions, profilePiiFindings]);

  const activeDerivedOpMeta = useMemo(() => getDerivedOpMeta(derivedOp), [derivedOp]);

  const eligibleDerivedColumns = useMemo(() => {
    const blocked = new Set<string>([
      ...config.drop_columns,
      ...Object.keys(config.pii_actions ?? {}),
    ]);
    if (config.target_column) {
      blocked.add(config.target_column);
    }
    if (activeDerivedOpMeta.datetime) {
      const nonNumeric = columns.filter(
        (col) =>
          !blocked.has(col.name) &&
          col.effective_type !== "numeric" &&
          col.effective_type !== "boolean",
      );
      return [...nonNumeric].sort((a, b) => {
        if (a.effective_type === "datetime" && b.effective_type !== "datetime") return -1;
        if (a.effective_type !== "datetime" && b.effective_type === "datetime") return 1;
        return 0;
      });
    }
    return columns.filter((col) => !blocked.has(col.name) && col.effective_type === "numeric");
  }, [activeDerivedOpMeta.datetime, columns, config.drop_columns, config.pii_actions, config.target_column]);

  useEffect(() => {
    const validNames = new Set(eligibleDerivedColumns.map((col) => col.name));
    const nextPrimary = validNames.has(derivedSourceCol)
      ? derivedSourceCol
      : (eligibleDerivedColumns[0]?.name ?? "");
    if (nextPrimary !== derivedSourceCol) {
      setDerivedSourceCol(nextPrimary);
    }

    let nextSecondary = derivedSecondaryCol;
    if (activeDerivedOpMeta.binary) {
      if (!validNames.has(derivedSecondaryCol)) {
        const alternate = eligibleDerivedColumns.find((c) => c.name !== nextPrimary);
        nextSecondary = alternate?.name ?? eligibleDerivedColumns[0]?.name ?? "";
      }
    } else {
      nextSecondary = "";
    }
    if (nextSecondary !== derivedSecondaryCol) {
      setDerivedSecondaryCol(nextSecondary);
    }

    if (!derivedNameEdited) {
      setDerivedName(
        nextPrimary ? suggestDerivedFeatureName(derivedOp, nextPrimary, nextSecondary) : "",
      );
    }
  }, [
    activeDerivedOpMeta.binary,
    derivedNameEdited,
    derivedOp,
    derivedSecondaryCol,
    derivedSourceCol,
    eligibleDerivedColumns,
  ]);

  function resolveConfigForSubmit(): PreprocessingConfig {
    const trimmedVariance = varianceInput.trim();
    const parsedVariance = trimmedVariance ? Number(trimmedVariance) : null;
    return {
      ...config,
      pii_actions: config.pii_actions ?? {},
      derived_features: config.derived_features ?? [],
      variance_threshold:
        parsedVariance !== null && !Number.isNaN(parsedVariance) ? parsedVariance : null,
    };
  }

  function handleTargetChange(nextTarget: string) {
    const targetVal = nextTarget === "__none__" ? null : nextTarget;
    setConfig((prev) => {
      const nextPii = { ...(prev.pii_actions ?? {}) };
      if (targetVal && targetVal in nextPii) {
        delete nextPii[targetVal];
      }
      const nextDerived = targetVal
        ? (prev.derived_features ?? []).filter(
            (spec) =>
              spec.name !== targetVal &&
              spec.source_col !== targetVal &&
              spec.secondary_col !== targetVal,
          )
        : (prev.derived_features ?? []);
      return {
        ...prev,
        target_column: targetVal,
        drop_columns: targetVal
          ? prev.drop_columns.filter((col) => col !== targetVal)
          : prev.drop_columns,
        pii_actions: nextPii,
        derived_features: nextDerived,
        missing_row_policy:
          targetVal === null && prev.missing_row_policy === "drop_target_only"
            ? "keep"
            : prev.missing_row_policy,
      };
    });
  }

  function handleSetPiiAction(colName: string, action: "keep" | PiiAction) {
    if (colName === config.target_column) return;
    setConfig((prev) => {
      const nextPii = { ...(prev.pii_actions ?? {}) };
      if (action === "keep") {
        delete nextPii[colName];
      } else {
        nextPii[colName] = action;
      }
      const nextDerived =
        action === "keep"
          ? (prev.derived_features ?? [])
          : (prev.derived_features ?? []).filter(
              (spec) =>
                spec.name !== colName &&
                spec.source_col !== colName &&
                spec.secondary_col !== colName,
            );
      return {
        ...prev,
        pii_actions: nextPii,
        derived_features: nextDerived,
        drop_columns: prev.drop_columns.filter((c) => c !== colName),
      };
    });
  }

  function handleApplyRecommendedPiiActions() {
    setConfig((prev) => {
      const nextPii = { ...(prev.pii_actions ?? {}) };
      const droppedByRecommended = new Set<string>();
      for (const item of effectivePiiFindings) {
        if (item.column === prev.target_column) continue;
        nextPii[item.column] = item.recommended_action;
        droppedByRecommended.add(item.column);
      }
      const nextDerived = (prev.derived_features ?? []).filter(
        (spec) =>
          !droppedByRecommended.has(spec.name) &&
          !droppedByRecommended.has(spec.source_col) &&
          !(spec.secondary_col && droppedByRecommended.has(spec.secondary_col)),
      );
      return {
        ...prev,
        pii_actions: nextPii,
        derived_features: nextDerived,
        drop_columns: prev.drop_columns.filter((c) => !droppedByRecommended.has(c)),
      };
    });
  }

  function handleToggleDropColumn(colName: string) {
    if (colName === config.target_column) return;
    setConfig((prev) => {
      const exists = prev.drop_columns.includes(colName);
      const nextDrops = exists
        ? prev.drop_columns.filter((c) => c !== colName)
        : [...prev.drop_columns, colName];
      const nextDerived = exists
        ? (prev.derived_features ?? [])
        : (prev.derived_features ?? []).filter(
            (spec) =>
              spec.name !== colName &&
              spec.source_col !== colName &&
              spec.secondary_col !== colName,
          );
      return {
        ...prev,
        drop_columns: nextDrops,
        derived_features: nextDerived,
      };
    });
  }

  function handleAddDerivedFeature() {
    setDerivedError(null);
    const existingList = config.derived_features ?? [];
    if (existingList.length >= MAX_DERIVED_FEATURES) {
      setDerivedError(`Maximum of ${MAX_DERIVED_FEATURES} derived features reached.`);
      return;
    }
    const source = derivedSourceCol.trim();
    const secondary = activeDerivedOpMeta.binary ? derivedSecondaryCol.trim() : null;
    if (!source) {
      setDerivedError("Select an eligible primary source column first.");
      return;
    }
    if (activeDerivedOpMeta.binary && !secondary) {
      setDerivedError("Select a secondary numeric column for this binary operation.");
      return;
    }
    const candidateName = derivedName.trim();
    if (!DERIVED_NAME_PATTERN.test(candidateName)) {
      setDerivedError(
        "Feature name must start with a letter or underscore and use only letters, digits, or underscores.",
      );
      return;
    }
    if (
      RESERVED_DERIVED_PREFIXES.some((prefix) => candidateName.toLowerCase().startsWith(prefix))
    ) {
      setDerivedError("Feature name cannot start with ts_, predicted_, or conformal_.");
      return;
    }
    if (columns.some((col) => col.name === candidateName)) {
      setDerivedError(`Feature name "${candidateName}" already exists in this dataset.`);
      return;
    }
    if (existingList.some((spec) => spec.name === candidateName)) {
      setDerivedError(`Derived feature "${candidateName}" is already configured.`);
      return;
    }

    const nextSpec: DerivedFeatureSpec = {
      name: candidateName,
      op: derivedOp,
      source_col: source,
      secondary_col: secondary,
    };
    setConfig((prev) => ({
      ...prev,
      derived_features: [...(prev.derived_features ?? []), nextSpec],
      selected_features:
        prev.selected_features !== null
          ? [...prev.selected_features, candidateName]
          : prev.selected_features,
    }));
    setDerivedNameEdited(false);
    setDerivedName("");
  }

  function handleRemoveDerivedFeature(featureName: string) {
    setDerivedError(null);
    setConfig((prev) => ({
      ...prev,
      derived_features: (prev.derived_features ?? []).filter((spec) => spec.name !== featureName),
      selected_features:
        prev.selected_features !== null
          ? prev.selected_features.filter((c) => c !== featureName)
          : prev.selected_features,
    }));
  }

  function handleLoadSaved(record: PreprocessingConfigRecord) {
    setConfig({
      ...record.config_json,
      pii_actions: record.config_json.pii_actions ?? {},
      derived_features: record.config_json.derived_features ?? [],
    });
    setDerivedError(null);
    setDerivedNameEdited(false);
    setConfigName(record.name);
    setIsDefault(record.is_default);
    setVarianceInput(
      record.config_json.variance_threshold !== null
        ? String(record.config_json.variance_threshold)
        : "",
    );
    setStatusMessage(`Loaded "${record.name}" (v${record.version}). Click Preview to run.`);
    setErrorMessage(null);
  }

  async function handlePreview() {
    setPreviewLoading(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const payload = resolveConfigForSubmit();
      const result = await previewPreprocessing(accessToken, datasetId, payload, 25);
      setPreview(result);
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to preview preprocessing pipeline.",
      );
    } finally {
      setPreviewLoading(false);
    }
  }

  async function handleSave() {
    const trimmedName = configName.trim();
    if (!trimmedName) {
      setErrorMessage("Please provide a name for the preprocessing configuration.");
      return;
    }
    setSaving(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const payload = resolveConfigForSubmit();
      const created = await createPreprocessingConfig(accessToken, datasetId, {
        name: trimmedName,
        config: payload,
        is_default: isDefault,
      });
      setStatusMessage(`Saved configuration "${created.name}" (v${created.version}).`);
      await loadSavedConfigs();
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to save preprocessing configuration.",
      );
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete(configId: string) {
    setDeletingId(configId);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      await deletePreprocessingConfig(accessToken, configId);
      setStatusMessage("Deleted preprocessing configuration.");
      await loadSavedConfigs();
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to delete preprocessing configuration.",
      );
    } finally {
      setDeletingId(null);
    }
  }

  async function handleExportCurrentForm() {
    setExportingForm(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const payload = resolveConfigForSubmit();
      const { blob, filename } = await exportCleanedDatasetCsvFromConfig(
        accessToken,
        datasetId,
        payload,
      );
      triggerBlobDownload(blob, filename);
      setStatusMessage(`Exported cleaned CSV "${filename}".`);
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to export cleaned CSV.",
      );
    } finally {
      setExportingForm(false);
    }
  }

  async function handleExportSaved(record: PreprocessingConfigRecord) {
    setExportingId(record.id);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const { blob, filename } = await exportCleanedDatasetCsv(
        accessToken,
        datasetId,
        record.id,
      );
      triggerBlobDownload(blob, filename);
      setStatusMessage(`Exported cleaned CSV "${filename}" using "${record.name}".`);
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to export cleaned CSV.",
      );
    } finally {
      setExportingId(null);
    }
  }

  const activeRows = splitTab === "train" ? (preview?.train_preview_rows ?? []) : (preview?.test_preview_rows ?? []);

  return (
    <section className="space-y-6">
      <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Data Cleaning &amp; Scikit-Learn Preprocessing
            </h2>
            <p className="mt-1 text-xs text-[#5E5A50] dark:text-[#898989]">
              Original uploaded files remain immutable. Transformers fit strictly on training rows
              before evaluating held-out test rows.
            </p>
          </div>
          <span className="rounded-full bg-[#E6F4EC] px-3 py-1 text-xs font-medium text-emerald-800 dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
            Leak-Free Train-Only Fit
          </span>
        </div>

        {errorMessage ? (
          <p
            role="alert"
            className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
          >
            {errorMessage}
          </p>
        ) : null}

        {statusMessage ? (
          <p
            role="status"
            className="mt-4 rounded-lg border border-emerald-200 bg-[#E6F4EC] px-3 py-2 text-sm text-emerald-900 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E]"
          >
            {statusMessage}
          </p>
        ) : null}

        <div className="mt-5 grid gap-4 md:grid-cols-3">
          <div>
            <label
              htmlFor="prep-target"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Target Column (excluded from features)
            </label>
            <select
              id="prep-target"
              value={config.target_column ?? "__none__"}
              onChange={(e) => handleTargetChange(e.target.value)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="__none__">None (Unsupervised / All Features)</option>
              {columns.map((col) => (
                <option key={col.name} value={col.name}>
                  {col.name} ({col.effective_type})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="prep-missing-policy"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Missing-Row Policy
            </label>
            <select
              id="prep-missing-policy"
              value={config.missing_row_policy}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  missing_row_policy: e.target.value as MissingRowPolicy,
                }))
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="keep">Keep &amp; impute missing values</option>
              <option value="drop_any">Drop rows with any null</option>
              <option value="drop_target_only" disabled={!config.target_column}>
                Drop rows missing target only
              </option>
            </select>
          </div>

          <div className="flex items-end pb-1">
            <label className="flex cursor-pointer items-center gap-2 text-sm text-[#1F1E1B] dark:text-[#EDEDED]">
              <input
                type="checkbox"
                checked={config.drop_duplicates}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, drop_duplicates: e.target.checked }))
                }
                className="h-4 w-4 rounded border-[#D6D0C2] accent-[#006239] dark:border-[#333333] dark:bg-[#171717] dark:accent-[#3ECF8E]"
              />
              Remove exact duplicate rows
            </label>
          </div>

          <div>
            <label
              htmlFor="prep-num-impute"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Numeric Imputation
            </label>
            <select
              id="prep-num-impute"
              value={config.numeric_imputation}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  numeric_imputation: e.target.value as NumericImputationStrategy,
                }))
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="median">Median (train split)</option>
              <option value="mean">Mean (train split)</option>
              <option value="constant">Constant</option>
              <option value="none">None</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="prep-num-scale"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Numeric Scaling
            </label>
            <select
              id="prep-num-scale"
              value={config.numeric_scaling}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  numeric_scaling: e.target.value as NumericScalingStrategy,
                }))
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="standard">StandardScaler (z-score)</option>
              <option value="minmax">MinMaxScaler ([0, 1])</option>
              <option value="robust">RobustScaler (median/IQR)</option>
              <option value="none">None</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="prep-cat-impute"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Categorical Imputation
            </label>
            <select
              id="prep-cat-impute"
              value={config.categorical_imputation}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  categorical_imputation: e.target.value as CategoricalImputationStrategy,
                }))
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="most_frequent">Most Frequent</option>
              <option value="constant">Constant</option>
              <option value="none">None</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="prep-cat-encode"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Categorical Encoding
            </label>
            <select
              id="prep-cat-encode"
              value={config.categorical_encoding}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  categorical_encoding: e.target.value as CategoricalEncodingStrategy,
                }))
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="onehot">OneHotEncoder (ignore unseen)</option>
              <option value="ordinal">OrdinalEncoder (unseen = -1)</option>
              <option value="none">None (passthrough)</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="prep-outliers"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Outlier Handling (Train IQR)
            </label>
            <select
              id="prep-outliers"
              value={config.outlier_method}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  outlier_method: e.target.value as OutlierMethod,
                }))
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            >
              <option value="none">None</option>
              <option value="iqr_clip">Clip to Train IQR Fences</option>
              <option value="iqr_drop_train">Drop Outlier Rows (Train Only)</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="prep-variance"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              VarianceThreshold (optional)
            </label>
            <input
              id="prep-variance"
              type="number"
              min="0"
              step="0.01"
              placeholder="Disabled (e.g. 0.0)"
              value={varianceInput}
              onChange={(e) => setVarianceInput(e.target.value)}
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] placeholder:text-[#5E5A50]/70 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989]"
            />
          </div>

          <div>
            <label
              htmlFor="prep-test-size"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Held-out Test Ratio
            </label>
            <input
              id="prep-test-size"
              type="number"
              min="0.05"
              max="0.5"
              step="0.05"
              value={config.test_size}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, test_size: Number(e.target.value) || 0.2 }))
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            />
          </div>

          <div>
            <label
              htmlFor="prep-seed"
              className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
            >
              Random Seed
            </label>
            <input
              id="prep-seed"
              type="number"
              min="0"
              value={config.random_seed}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, random_seed: Number(e.target.value) || 0 }))
              }
              className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
            />
          </div>
        </div>

        {columns.length > 0 ? (
          <div className="mt-5">
            <p className="text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]">
              Columns to Drop Before Pipeline (check to drop)
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {columns.map((col) => {
                const isTarget = col.name === config.target_column;
                const checked = config.drop_columns.includes(col.name);
                return (
                  <label
                    key={col.name}
                    className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs ${
                      isTarget
                        ? "border-[#E4DFD3] bg-[#F0ECE3] text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#1F1F1F] dark:text-[#898989]"
                        : checked
                          ? "border-rose-300 bg-rose-50 text-rose-900 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
                          : "border-[#E4DFD3] bg-[#F0ECE3] text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                    }`}
                  >
                    <input
                      type="checkbox"
                      disabled={isTarget}
                      checked={checked}
                      onChange={() => handleToggleDropColumn(col.name)}
                      className="accent-[#006239] dark:accent-[#3ECF8E]"
                    />
                    <span>{col.name}</span>
                  </label>
                );
              })}
            </div>
          </div>
        ) : null}

        <div
          aria-label="Feature engineering studio"
          className="mt-5 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                Feature Engineering Studio
              </h3>
              <p className="mt-0.5 text-[11px] text-[#5E5A50] dark:text-[#898989]">
                Build safe, allowlisted derived columns computed consistently across previews,
                Cleaned CSV exports, training, and live inference.
              </p>
            </div>
            <span className="rounded bg-[#F0ECE3] px-2 py-0.5 font-mono text-[11px] text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
              {(config.derived_features ?? []).length} / {MAX_DERIVED_FEATURES} rules
            </span>
          </div>

          <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-5 lg:items-end">
            <div>
              <label
                htmlFor="derived-op-select"
                className="block text-[11px] font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                Operation
              </label>
              <select
                id="derived-op-select"
                aria-label="Derived feature operation"
                value={derivedOp}
                onChange={(e) => {
                  const nextOp = e.target.value as DerivedFeatureOp;
                  setDerivedOp(nextOp);
                  setDerivedNameEdited(false);
                  setDerivedError(null);
                }}
                className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-xs text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              >
                {DERIVED_OP_OPTIONS.map((item) => (
                  <option key={item.op} value={item.op}>
                    {item.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="derived-source-select"
                className="block text-[11px] font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                Primary Column
              </label>
              <select
                id="derived-source-select"
                aria-label="Primary source column"
                value={derivedSourceCol}
                disabled={eligibleDerivedColumns.length === 0}
                onChange={(e) => {
                  const nextSrc = e.target.value;
                  setDerivedSourceCol(nextSrc);
                  setDerivedError(null);
                  if (!derivedNameEdited) {
                    setDerivedName(
                      suggestDerivedFeatureName(derivedOp, nextSrc, derivedSecondaryCol),
                    );
                  }
                }}
                className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-xs text-[#1F1E1B] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              >
                {eligibleDerivedColumns.length === 0 ? (
                  <option value="">No eligible columns</option>
                ) : (
                  eligibleDerivedColumns.map((col) => (
                    <option key={col.name} value={col.name}>
                      {col.name} ({col.effective_type})
                    </option>
                  ))
                )}
              </select>
            </div>

            {activeDerivedOpMeta.binary ? (
              <div>
                <label
                  htmlFor="derived-secondary-select"
                  className="block text-[11px] font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
                >
                  Secondary Column
                </label>
                <select
                  id="derived-secondary-select"
                  aria-label="Secondary source column"
                  value={derivedSecondaryCol}
                  disabled={eligibleDerivedColumns.length === 0}
                  onChange={(e) => {
                    const nextSec = e.target.value;
                    setDerivedSecondaryCol(nextSec);
                    setDerivedError(null);
                    if (!derivedNameEdited) {
                      setDerivedName(
                        suggestDerivedFeatureName(derivedOp, derivedSourceCol, nextSec),
                      );
                    }
                  }}
                  className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-xs text-[#1F1E1B] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
                >
                  {eligibleDerivedColumns.length === 0 ? (
                    <option value="">No eligible columns</option>
                  ) : (
                    eligibleDerivedColumns.map((col) => (
                      <option key={col.name} value={col.name}>
                        {col.name}
                      </option>
                    ))
                  )}
                </select>
              </div>
            ) : null}

            <div>
              <label
                htmlFor="derived-name-input"
                className="block text-[11px] font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                Output Column Name
              </label>
              <input
                id="derived-name-input"
                type="text"
                aria-label="Derived feature name"
                value={derivedName}
                placeholder="e.g. price_per_unit"
                onChange={(e) => {
                  setDerivedName(e.target.value);
                  setDerivedNameEdited(true);
                  setDerivedError(null);
                }}
                className="mt-1 w-full rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 font-mono text-xs text-[#1F1E1B] placeholder:text-[#5E5A50]/70 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:placeholder:text-[#898989]"
              />
            </div>

            <div className={activeDerivedOpMeta.binary ? "" : "lg:col-start-5"}>
              <button
                type="button"
                disabled={
                  (config.derived_features ?? []).length >= MAX_DERIVED_FEATURES ||
                  eligibleDerivedColumns.length === 0 ||
                  !derivedName.trim()
                }
                onClick={handleAddDerivedFeature}
                className="w-full rounded-md border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-[#006239] dark:hover:bg-[#007746]"
              >
                Add Feature
              </button>
            </div>
          </div>

          {derivedError ? (
            <p
              role="alert"
              className="mt-2 rounded-md border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-xs text-rose-800 dark:border-rose-800/80 dark:bg-rose-950/60 dark:text-rose-200"
            >
              {derivedError}
            </p>
          ) : null}

          {(config.derived_features ?? []).length > 0 ? (
            <div className="mt-3 flex flex-wrap gap-2">
              {(config.derived_features ?? []).map((spec) => (
                <span
                  key={spec.name}
                  className="inline-flex items-center gap-2 rounded-md border border-[#3ECF8E]/35 bg-[#E6F4EC] px-2.5 py-1 font-mono text-[11px] text-[#006239] dark:border-[#3ECF8E]/30 dark:bg-[#006239]/20 dark:text-[#3ECF8E]"
                >
                  <span>
                    {spec.name} = {formatDerivedFormula(spec)}
                  </span>
                  <button
                    type="button"
                    aria-label={`Remove ${spec.name}`}
                    onClick={() => handleRemoveDerivedFeature(spec.name)}
                    className="rounded px-1 text-xs font-bold text-[#006239] hover:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#3ECF8E]/20"
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          ) : null}
        </div>

        <div
          aria-label="Privacy and PII guardrails"
          className="mt-5 rounded-lg border border-[#E4DFD3] bg-[#F5F2EB]/60 p-4 dark:border-[#262626] dark:bg-[#121212]/60"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                Privacy &amp; PII Guardrails
              </h3>
              <p className="mt-0.5 text-[11px] text-[#5E5A50] dark:text-[#898989]">
                Drop, mask, or SHA-256 hash flagged sensitive columns before previews, Cleaned CSV
                exports, or model training.
              </p>
            </div>
            {effectivePiiFindings.length > 0 ? (
              <button
                type="button"
                onClick={handleApplyRecommendedPiiActions}
                className="rounded-md border border-[#3ECF8E]/40 bg-[#006239] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#004F2E] dark:bg-[#006239] dark:hover:bg-[#007746]"
              >
                Apply Recommended Actions
              </button>
            ) : null}
          </div>

          {effectivePiiFindings.length === 0 ? (
            <p className="mt-2 inline-block rounded-md border border-[#E4DFD3] bg-[#FCFBF8] px-2.5 py-1 text-[11px] text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#171717] dark:text-[#898989]">
              No PII columns detected — run Data Profile for full value scanning.
            </p>
          ) : (
            <div className="mt-3 space-y-2">
              {effectivePiiFindings.map((finding) => {
                const isTarget = finding.column === config.target_column;
                const activeAction: "keep" | PiiAction =
                  config.pii_actions?.[finding.column] ?? "keep";
                return (
                  <div
                    key={finding.column}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#E4DFD3] bg-[#FCFBF8] px-3 py-2 text-xs dark:border-[#2A2A2A] dark:bg-[#171717]"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                        {finding.column}
                      </span>
                      <span className="rounded bg-[#F0ECE3] px-1.5 py-0.5 text-[10px] font-medium text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                        {finding.pii_type.replaceAll("_", " ")} · {finding.confidence}
                      </span>
                      {finding.sample_count > 0 && finding.match_ratio > 0 ? (
                        <span className="text-[11px] text-[#5E5A50] dark:text-[#898989]">
                          {Math.round(finding.match_ratio * 100)}% match
                        </span>
                      ) : null}
                      {isTarget ? (
                        <span className="text-[11px] text-amber-700 dark:text-amber-300">
                          (Target column cannot be guarded)
                        </span>
                      ) : null}
                    </div>

                    <div
                      role="group"
                      aria-label={`PII action for ${finding.column}`}
                      className="inline-flex rounded-md border border-[#E4DFD3] bg-[#F0ECE3] p-0.5 dark:border-[#2E2E2E] dark:bg-[#141414]"
                    >
                      {(["keep", "drop", "mask", "hash"] as const).map((option) => {
                        const selected = activeAction === option;
                        const activeClass =
                          option === "drop"
                            ? "border border-rose-500/40 bg-rose-700 text-white shadow-sm dark:bg-rose-700"
                            : "border border-[#3ECF8E]/40 bg-[#006239] text-white shadow-sm";
                        return (
                          <button
                            key={option}
                            type="button"
                            disabled={isTarget}
                            aria-pressed={selected}
                            onClick={() => handleSetPiiAction(finding.column, option)}
                            className={`rounded px-2.5 py-1 text-[11px] font-medium capitalize transition disabled:cursor-not-allowed disabled:opacity-40 ${
                              selected
                                ? activeClass
                                : "border border-transparent text-[#5E5A50] hover:text-[#1F1E1B] dark:text-[#898989] dark:hover:text-white"
                            }`}
                          >
                            {option}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="mt-6 flex flex-wrap items-end justify-between gap-4 border-t border-[#E4DFD3] pt-4 dark:border-[#2A2A2A]">
          <div className="flex flex-wrap items-end gap-3">
            <div>
              <label
                htmlFor="prep-config-name"
                className="block text-xs font-medium text-[#5E5A50] dark:text-[#A1A1A1]"
              >
                Configuration Name
              </label>
              <input
                id="prep-config-name"
                type="text"
                value={configName}
                onChange={(e) => setConfigName(e.target.value)}
                className="mt-1 w-56 rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-[#1F1E1B] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED]"
              />
            </div>
            <label className="mb-1.5 flex items-center gap-1.5 text-xs text-[#5E5A50] dark:text-[#A1A1A1]">
              <input
                type="checkbox"
                checked={isDefault}
                onChange={(e) => setIsDefault(e.target.checked)}
                className="accent-[#006239] dark:accent-[#3ECF8E]"
              />
              Set as default
            </label>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={previewLoading || saving || exportingForm}
              onClick={() => void handlePreview()}
              className="rounded-lg border border-[#D6D0C2] bg-[#FCFBF8] px-4 py-2 text-sm font-medium text-[#1F1E1B] hover:bg-[#F0ECE3] disabled:opacity-50 dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
            >
              {previewLoading ? "Running Preview..." : "Preview Pipeline"}
            </button>
            <button
              type="button"
              disabled={exportingForm || previewLoading || saving}
              onClick={() => void handleExportCurrentForm()}
              className="rounded-lg border border-emerald-300 bg-[#E6F4EC] px-4 py-2 text-sm font-medium text-[#006239] hover:bg-[#D5ECDF] disabled:opacity-50 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#006239]/25"
            >
              {exportingForm ? "Exporting CSV..." : "Download Cleaned CSV"}
            </button>
            <button
              type="button"
              disabled={saving || previewLoading || exportingForm}
              onClick={() => void handleSave()}
              className="rounded-lg border border-[#3ECF8E]/40 bg-[#006239] px-4 py-2 text-sm font-medium text-white hover:bg-[#004F2E] disabled:opacity-50 dark:border-[#3ECF8E]/40 dark:bg-[#006239] dark:text-white dark:hover:bg-[#007746]"
            >
              {saving ? "Saving..." : "Save Configuration"}
            </button>
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
        <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
          Saved Pipeline Configurations
        </h3>
        {loadingConfigs ? (
          <p className="mt-2 text-xs text-[#5E5A50] dark:text-[#898989]">
            Loading saved configurations...
          </p>
        ) : savedConfigs.length === 0 ? (
          <p className="mt-2 text-xs text-[#5E5A50] dark:text-[#898989]">
            No saved preprocessing configurations yet. Configure and save a pipeline above.
          </p>
        ) : (
          <ul className="mt-3 divide-y divide-[#E4DFD3] dark:divide-[#2A2A2A]">
            {savedConfigs.map((item) => (
              <li key={item.id} className="flex flex-wrap items-center justify-between gap-3 py-2.5">
                <div>
                  <div className="flex items-center gap-2 text-sm font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                    <span>{item.name}</span>
                    <span className="rounded bg-[#F0ECE3] px-1.5 py-0.5 font-mono text-[11px] text-[#5E5A50] dark:bg-[#232323] dark:text-[#A1A1A1]">
                      v{item.version}
                    </span>
                    {item.is_default ? (
                      <span className="rounded bg-[#E6F4EC] px-1.5 py-0.5 text-[11px] font-medium text-[#006239] dark:bg-[#006239]/15 dark:text-[#3ECF8E]">
                        Default
                      </span>
                    ) : null}
                  </div>
                  <p className="text-xs text-[#5E5A50] dark:text-[#898989]">
                    Target: {item.config_json.target_column ?? "None"} · Num:{" "}
                    {item.config_json.numeric_imputation}/{item.config_json.numeric_scaling} · Cat:{" "}
                    {item.config_json.categorical_imputation}/{item.config_json.categorical_encoding}{" "}
                    · Outliers: {item.config_json.outlier_method}
                    {(item.config_json.derived_features?.length ?? 0) > 0
                      ? ` · Derived: ${item.config_json.derived_features!.length}`
                      : ""}
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => handleLoadSaved(item)}
                    className="rounded-md border border-[#D6D0C2] bg-[#FCFBF8] px-2.5 py-1 text-xs font-medium text-[#5E5A50] hover:bg-[#F0ECE3] dark:border-[#333333] dark:bg-[#232323] dark:text-[#EDEDED] dark:hover:bg-[#2C2C2C]"
                  >
                    Load
                  </button>
                  <button
                    type="button"
                    disabled={exportingId === item.id || deletingId === item.id}
                    onClick={() => void handleExportSaved(item)}
                    className="rounded-md border border-emerald-300 bg-[#E6F4EC] px-2.5 py-1 text-xs font-medium text-[#006239] hover:bg-[#D5ECDF] disabled:opacity-50 dark:border-[#3ECF8E]/30 dark:bg-[#006239]/15 dark:text-[#3ECF8E] dark:hover:bg-[#006239]/25"
                  >
                    {exportingId === item.id ? "Exporting..." : "Download CSV"}
                  </button>
                  <button
                    type="button"
                    disabled={deletingId === item.id || exportingId === item.id}
                    onClick={() => void handleDelete(item.id)}
                    className="rounded-md border border-rose-200 bg-[#FCFBF8] px-2.5 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50 dark:border-rose-800/80 dark:bg-[#171717] dark:text-rose-300 dark:hover:bg-rose-950/60"
                  >
                    {deletingId === item.id ? "Deleting..." : "Delete"}
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>

      {preview ? (
        <div className="space-y-4 rounded-xl border border-[#E4DFD3] bg-[#FCFBF8] p-5 shadow-sm dark:border-[#2A2A2A] dark:bg-[#171717]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              Transformed Pipeline Preview
            </h3>
            <span className="text-xs text-[#5E5A50] dark:text-[#898989]">
              Seed {preview.summary.random_seed} · Test ratio {preview.summary.test_size}
            </span>
          </div>

          <dl className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg bg-[#F0ECE3] p-3 dark:bg-[#1F1F1F]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Rows (Before -&gt; Clean)</dt>
              <dd className="mt-1 text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {preview.summary.rows_before} -&gt; {preview.summary.rows_after_cleaning}
              </dd>
            </div>
            <div className="rounded-lg bg-[#F0ECE3] p-3 dark:bg-[#1F1F1F]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Train / Test Split Rows</dt>
              <dd className="mt-1 text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {preview.summary.train_rows} / {preview.summary.test_rows}
              </dd>
            </div>
            <div className="rounded-lg bg-[#F0ECE3] p-3 dark:bg-[#1F1F1F]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">
                Duplicates / Missing Dropped
              </dt>
              <dd className="mt-1 text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {preview.summary.duplicates_removed} / {preview.summary.missing_rows_removed}
              </dd>
            </div>
            <div className="rounded-lg bg-[#F0ECE3] p-3 dark:bg-[#1F1F1F]">
              <dt className="text-xs text-[#5E5A50] dark:text-[#898989]">Features (In -&gt; Out)</dt>
              <dd className="mt-1 text-base font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
                {preview.summary.input_feature_count} -&gt; {preview.summary.output_feature_count}
              </dd>
            </div>
          </dl>

          {preview.warnings.length > 0 ? (
            <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/60 dark:text-amber-200">
              {preview.warnings.map((w, idx) => (
                <p key={idx}>{w}</p>
              ))}
            </div>
          ) : null}

          <div className="rounded-lg border border-[#E4DFD3] bg-[#F0ECE3] p-3 text-xs text-[#5E5A50] dark:border-[#2A2A2A] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
            <p className="font-semibold text-[#1F1E1B] dark:text-[#EDEDED]">
              ColumnTransformer Pipeline Steps
            </p>
            <ul className="mt-1 list-disc space-y-0.5 pl-4">
              {preview.pipeline_steps.map((step, idx) => (
                <li key={idx}>{step}</li>
              ))}
            </ul>
          </div>

          {preview.outlier_summary.length > 0 ? (
            <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
              <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
                <thead className="bg-[#F0ECE3] text-[#5E5A50] dark:bg-[#1F1F1F] dark:text-[#A1A1A1]">
                  <tr>
                    <th className="px-3 py-2">Numeric Column</th>
                    <th className="px-3 py-2">Train Lower Fence</th>
                    <th className="px-3 py-2">Train Upper Fence</th>
                    <th className="px-3 py-2">Train Outliers</th>
                    <th className="px-3 py-2">Test Outliers</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E4DFD3] dark:divide-[#2A2A2A]">
                  {preview.outlier_summary.map((item) => (
                    <tr key={item.column}>
                      <td className="px-3 py-2 font-medium text-[#1F1E1B] dark:text-[#EDEDED]">
                        {item.column}
                      </td>
                      <td className="px-3 py-2 text-[#5E5A50] dark:text-[#A1A1A1]">
                        {item.lower_bound ?? "—"}
                      </td>
                      <td className="px-3 py-2 text-[#5E5A50] dark:text-[#A1A1A1]">
                        {item.upper_bound ?? "—"}
                      </td>
                      <td className="px-3 py-2 text-[#5E5A50] dark:text-[#A1A1A1]">
                        {item.train_outliers}
                      </td>
                      <td className="px-3 py-2 text-[#5E5A50] dark:text-[#A1A1A1]">
                        {item.test_outliers}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}

          <div className="flex gap-2 border-b border-[#E4DFD3] dark:border-[#2A2A2A]">
            <button
              type="button"
              onClick={() => setSplitTab("train")}
              className={`border-b-2 px-3 py-1.5 text-xs font-medium ${
                splitTab === "train"
                  ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                  : "border-transparent text-[#5E5A50] hover:text-slate-700 dark:text-[#898989] dark:hover:text-white"
              }`}
            >
              Train Split Preview ({preview.train_preview_rows.length})
            </button>
            <button
              type="button"
              onClick={() => setSplitTab("test")}
              className={`border-b-2 px-3 py-1.5 text-xs font-medium ${
                splitTab === "test"
                  ? "border-[#006239] text-[#006239] dark:border-[#3ECF8E] dark:text-[#EDEDED]"
                  : "border-transparent text-[#5E5A50] hover:text-slate-700 dark:text-[#898989] dark:hover:text-white"
              }`}
            >
              Test Split Preview ({preview.test_preview_rows.length})
            </button>
          </div>

          <div className="overflow-x-auto rounded-lg border border-[#E4DFD3] dark:border-[#2A2A2A]">
            <table className="min-w-full divide-y divide-[#E4DFD3] text-left text-xs dark:divide-[#2A2A2A]">
              <thead className="bg-[#F0ECE3] dark:bg-[#1F1F1F]">
                <tr>
                  {preview.output_columns.map((col) => (
                    <th
                      key={col}
                      className="whitespace-nowrap px-3 py-2 font-semibold text-[#1F1E1B] dark:text-[#EDEDED]"
                    >
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E4DFD3] dark:divide-[#2A2A2A]">
                {activeRows.map((row, rowIdx) => (
                  <tr key={rowIdx} className="hover:bg-[#F0ECE3] dark:hover:bg-[#1F1F1F]">
                    {preview.output_columns.map((col) => {
                      const val = row[col];
                      return (
                        <td
                          key={col}
                          className="whitespace-nowrap px-3 py-1.5 text-[#5E5A50] dark:text-[#A1A1A1]"
                        >
                          {val === null || val === undefined ? "null" : String(val)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </section>
  );
}
