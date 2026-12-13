import type { InferenceFeatureSchema, TaskType } from "@/lib/api";

export type ModelSnippetLanguage = "curl" | "pythonApi" | "pythonLocal";

export interface ModelSnippets {
  curl: string;
  pythonApi: string;
  pythonLocal: string;
}

function buildSampleInputObject(
  features: InferenceFeatureSchema[],
): Record<string, string | number> {
  const sample: Record<string, string | number> = {};
  for (const feat of features) {
    if (feat.kind === "numeric") {
      sample[feat.name] =
        typeof feat.default_value === "number" && Number.isFinite(feat.default_value)
          ? feat.default_value
          : 0;
    } else {
      const hasDefault =
        feat.default_value !== null &&
        feat.default_value !== undefined &&
        String(feat.default_value).trim().length > 0;
      sample[feat.name] = hasDefault ? String(feat.default_value) : (feat.options?.[0] ?? "sample");
    }
  }
  return sample;
}

function resolveSnippetApiBaseUrl(explicitBaseUrl?: string): string {
  const raw = explicitBaseUrl?.trim() || process.env.NEXT_PUBLIC_API_BASE_URL?.trim() || "";
  if (raw.length > 0) {
    return raw.replace(/\/+$/, "");
  }
  return "<ZELPHI_API_URL>";
}

export function buildModelSnippets({
  experimentId,
  taskType,
  features,
  apiBaseUrl,
}: {
  experimentId: string;
  taskType: TaskType;
  features: InferenceFeatureSchema[];
  apiBaseUrl?: string;
}): ModelSnippets {
  const baseUrl = resolveSnippetApiBaseUrl(apiBaseUrl);
  const endpoint = `${baseUrl}/api/v1/experiments/${experimentId}/predict`;
  const sample = buildSampleInputObject(features);
  const sampleJson = JSON.stringify(sample, null, 2);
  const indentedSample = sampleJson
    .split("\n")
    .map((line, idx) => (idx === 0 ? line : `    ${line}`))
    .join("\n");
  const curlPayload = JSON.stringify({ inputs: sample }, null, 2);

  const curl = [
    `curl -X POST "${endpoint}" \\`,
    `  -H "Authorization: Bearer <YOUR_ACCESS_TOKEN>" \\`,
    `  -H "Content-Type: application/json" \\`,
    `  -d '${curlPayload}'`,
  ].join("\n");

  const pythonApi = [
    "import requests",
    "",
    `url = "${endpoint}"`,
    "headers = {",
    '    "Authorization": "Bearer <YOUR_ACCESS_TOKEN>",',
    '    "Content-Type": "application/json",',
    "}",
    "payload = {",
    `    "inputs": ${indentedSample},`,
    "}",
    "",
    "response = requests.post(url, headers=headers, json=payload, timeout=30)",
    "response.raise_for_status()",
    "print(response.json())",
  ].join("\n");

  const localLines = [
    "import joblib",
    "import pandas as pd",
    "",
    'pipeline = joblib.load("best_model.joblib")',
    `sample = pd.DataFrame([${sampleJson}])`,
    "",
    "prediction = pipeline.predict(sample)",
    'print("Prediction:", prediction[0])',
  ];
  if (taskType === "classification") {
    localLines.push(
      "# Optional class probabilities:",
      "# probabilities = pipeline.predict_proba(sample)[0]",
    );
  }

  return {
    curl,
    pythonApi,
    pythonLocal: localLines.join("\n"),
  };
}
