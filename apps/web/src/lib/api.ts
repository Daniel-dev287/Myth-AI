export type ProviderModel = { provider: string; id: string; label: string };
export type DatasetItem = { id: string; name: string; rows: number; cols: number; created_at: string };
export type ProfileColumn = {
  name: string; dtype: string; nulls: number; null_pct: number; unique: number; kind: string;
};
export type DatasetProfile = {
  n_rows: number; n_cols: number; memory_mb: number; total_nulls: number; missing_pct: number;
  duplicate_rows: number; columns: ProfileColumn[]; types: Record<string, string[]>;
  numeric_describe: Record<string, Record<string, number>>; quality_issues: string[];
  [key: string]: unknown;
};
export type DatasetDetail = {
  id: string; name: string; rows: number; cols: number; profile: DatasetProfile; summary: string;
  columns: string[]; preview: Record<string, string>[];
};
export type Verification = {
  total: number; supported: number; ratio: number; unsupported: string[]; level: string;
  citations_mentioned?: { title: string; page?: number; doc_id?: string }[];
};
export type RawToolResult = { ok: boolean; data?: unknown; error?: string | null; error_type?: string | null };
export type ToolCall = { call_id: string; name: string; arguments: unknown; result: RawToolResult };
export type SourceItem = {
  title?: string; authors?: string; year?: string; page?: number; doc_id?: string; snippet?: string; score?: number; citation?: string;
};
export type ArtifactItem = { call_id?: string; tool?: string; path?: string; metadata?: Record<string, unknown> };
export type ChatResponse = {
  content: string; status: string; provider: string; model: string; conversation_id: number;
  events: Record<string, unknown>[]; tool_calls: ToolCall[]; artifacts: ArtifactItem[]; sources: SourceItem[];
  errors: Record<string, unknown>[]; warnings: string[]; verification: Verification;
};
export type ChatMessage = {
  id?: number; role: "user" | "assistant"; content: string; metadata?: Record<string, unknown> | null;
  error?: boolean; pending?: boolean;
};
export type Conversation = { id: number; title: string | null; message_count?: number; created_at?: string; updated_at?: string };
export type ChartItem = { title: string; caption: string; path: string };
export type MLModelMetrics = Record<string, number | string | null>;
export type MLMetricInterval = { point?: number | null; lower?: number | null; upper?: number | null; std?: number | null };
export type MLCVSummary = {
  mean?: Record<string, number | null>; std?: Record<string, number | null>;
  primary_metric?: string; primary_mean?: number | null; primary_std?: number | null;
  folds?: { repeat: number; fold: number; metrics: MLModelMetrics }[];
};
export type MLTestSummary = {
  metrics: MLModelMetrics; confidence_interval?: Record<string, MLMetricInterval>; n_test?: number;
};
export type MLModelResult = MLModelMetrics & {
  cv_mean?: Record<string, number | null>; cv_std?: Record<string, number | null>;
  cv?: MLCVSummary; test?: MLTestSummary;
};
export type MLTaskAlternative = { value: string; label: string; reason: string };
export type MLRecommendation = {
  recommended: string; recommended_label?: string; reason: string; description?: string;
  alternatives?: MLTaskAlternative[]; time_columns?: string[]; ambiguous?: boolean;
  available_algorithms?: Record<string, string[]>;
};
export type MLValidationInfo = {
  strategy?: string; validation_strategy?: string; cv_folds_requested?: number; cv_folds_used?: number;
  cv_repeats?: number; random_state?: number; test_size?: number; n_dev?: number; n_test?: number;
  avg_train_fold?: number; avg_val_fold?: number; primary_metric?: string; higher_is_better?: boolean;
  time_ordered?: boolean; purge_gap?: number; purged_rows?: number; test_locked?: boolean;
  selection?: string; protocol?: string;
};
export type MLUncertainty = {
  confidence_level?: number;
  bootstrap?: { iterations?: number; confidence_level?: number; metrics?: Record<string, MLMetricInterval> };
  cv_std?: Record<string, number | null>;
  prediction_interval?: { confidence_level?: number; residual_lower?: number | null; residual_upper?: number | null; note?: string } | null;
  note?: string;
};
export type MLDataDiagnostics = {
  n_rows?: number; n_cols?: number; missing_pct?: number | null; duplicate_rows?: number;
  target?: Record<string, unknown>;
  outliers?: { feature: string; count: number; pct?: number | null }[];
  multicollinearity?: {
    vif?: { feature: string; vif: number | null }[];
    condition_number?: number | null; note?: string;
  };
  warnings?: string[];
};
export type MLConfusionMatrix = { labels: string[]; matrix: number[][] };
export type MLModelDiagnostics = {
  warnings?: string[];
  assumptions?: Record<string, unknown>;
  per_class?: { class: string; precision?: number | null; recall?: number | null; f1?: number | null; support?: number }[];
  confusion_matrix?: MLConfusionMatrix | null;
  adjacent_accuracy?: number | null;
  residuals?: Record<string, number | null>;
  prediction_interval?: Record<string, unknown>;
  residual_autocorrelation?: { values?: number[]; ljung_box_p?: number | null; status?: string } | null;
  probabilities?: Record<string, number | null> | null;
};
export type MLDiagnostics = { data?: MLDataDiagnostics; model?: MLModelDiagnostics };
export type MLResult = {
  schema_version?: number;
  target: string; task: string; task_label?: string; problem_type?: string; task_requested?: string;
  task_recommendation?: MLRecommendation;
  n_rows: number; n_train: number; n_val?: number; n_test: number; n_features: number;
  classes: string[]; models: Record<string, MLModelResult>; best_model: string; best_metrics: MLModelMetrics;
  best_cv_metrics?: {
    metric?: string; mean?: number | null; std?: number | null;
    metrics_mean?: Record<string, number | null>; metrics_std?: Record<string, number | null>;
  };
  cv?: {
    strategy?: string; folds?: number; repeats?: number; primary_metric?: string; higher_is_better?: boolean;
    metric_mean?: Record<string, number | null>; metric_std?: Record<string, number | null>; note?: string;
  };
  validation?: MLValidationInfo;
  uncertainty?: MLUncertainty;
  diagnostics?: MLDiagnostics;
  forecasting?: Record<string, unknown> | null;
  feature_importance: { feature: string; importance: number }[]; charts: ChartItem[]; notes: string[];
  test_size: number; random_state?: number; cleaning: Record<string, number>; algorithm_choice?: Record<string, unknown>;
  model_card?: {
    target: string; task: string; best_model: string; metrics: Record<string, number>;
    ranking: { model: string; score: number | null; cv_std?: number | null; test_score?: number | null }[];
    top_features: { feature: string; importance: number }[];
    cleaning: Record<string, number>;
    reproducibility: { random_state: number; test_size: number; [key: string]: unknown };
    narrative: string; limitations: string[];
  };
  run_id_db?: number;
};
export type MLEvaluationResult = {
  dataset_id?: string; run_id_db?: number;
  target: string; task: string; task_label?: string; model: string;
  n_rows_uploaded: number; n_rows_evaluated: number; n_rows_dropped: number;
  metrics: MLModelMetrics; classes: string[];
  per_class?: MLModelDiagnostics["per_class"] | null;
  confusion_matrix?: MLConfusionMatrix | null;
  adjacent_accuracy?: number | null;
  probabilities?: Record<string, number | null> | null;
  warnings?: string[]; notes?: string[];
};
export type LatestML = { run_id?: number; target?: string; task?: string; created_at?: string; result: MLResult | null };
export type RefineryResult = {
  run_id: string; dataset_id: string; target: string; target_reason: string; target_source: string; task: string;
  cleaning: Record<string, number>; cleaned_csv: string;
  tokenization: { column: string; n_docs: number; vocab_size: number; total_tokens: number; top_tokens: { token: string; count: number }[]; tfidf_top: { term: string; weight: number }[]; chart: string }[];
  importance: { ok: boolean; error?: string; features: { feature: string; importance: number; group?: string }[]; target?: string; task?: string; chart?: string };
  insight: { content: string; steps: Record<string, unknown>[]; figures: ChartItem[]; model: string; error: string | null };
  notes: string[]; run_id_db?: number;
};
export type LatestRefinery = { run_id?: number; target?: string; created_at?: string; result: RefineryResult | null };
export type SandboxOutput = { ok: boolean; stdout: string; error: string; figures: string[]; elapsed: number };
export type ReportItem = {
  id: number; dataset_id: string; dataset_name?: string; title: string; docx_path: string; pdf_path: string;
  md_path: string; created_at?: string; markdown?: string; verification?: Verification | null; warnings?: string[];
  figures?: ChartItem[];
};
export type JournalDoc = {
  doc_id: string; title: string; authors: string; year: string; filename: string; pages: number; chunks: number;
  backend: string; indexed_at: string;
};
export type JournalSearchResult = {
  doc_id: string; title: string; authors: string; year: string; page: number; chunk_index: number; filename: string;
  snippet: string; score: number; semantic: number; keyword: number; citation: string;
};
export type HealthInfo = {
  status: string; db: boolean; providers: string[]; journals: number;
  model_defaults: { provider: string; model: string };
};
export type AppSettings = { default_provider: string; default_model: string; chart_theme: string };

export const API_PREFIX = "/api";
export const UNAUTHORIZED_EVENT = "myth:unauthorized";

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const isForm = typeof FormData !== "undefined" && init?.body instanceof FormData;
  const headers: Record<string, string> = { ...(isForm ? {} : { "Content-Type": "application/json" }) };
  if (init?.headers) {
    const extra = new Headers(init.headers);
    extra.forEach((value, key) => { headers[key] = value; });
  }
  let res: Response;
  try {
    res = await fetch(`${API_PREFIX}${path}`, { ...init, headers });
  } catch {
    throw new Error("Tidak dapat terhubung ke engine Myth AI. Pastikan API berjalan di port 8000.");
  }
  if (res.status === 401 && !path.startsWith("/auth/")) {
    window.dispatchEvent(new CustomEvent(UNAUTHORIZED_EVENT));
  }
  if (!res.ok) {
    let detail = `Permintaan gagal (${res.status})`;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") detail = data.detail;
      else if (data.detail) detail = JSON.stringify(data.detail);
    } catch {
      // respons bukan JSON
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function postJson<T>(path: string, body: unknown): Promise<T> {
  return api<T>(path, { method: "POST", body: JSON.stringify(body) });
}

export function artifactUrl(path: string): string {
  if (!path) return "#";
  if (path.startsWith("http")) return path;
  const clean = path.replace(/^\/+/, "");
  if (clean.startsWith("artifacts/")) return `${API_PREFIX}/artifacts/${clean.slice("artifacts/".length)}`;
  return `${API_PREFIX}/artifacts/${clean}`;
}

export function reportDownloadUrl(id: number, fmt: "pdf" | "docx" | "md"): string {
  return `${API_PREFIX}/reports/${id}/download?fmt=${fmt}`;
}

export function isImagePath(path: string): boolean {
  return /\.(png|jpe?g|webp|svg)$/i.test(path);
}

export function formatDate(value?: string | null): string {
  if (!value) return "-";
  const date = new Date(value.includes("T") || value.endsWith("Z") ? value : value.replace(" ", "T") + "Z");
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("id-ID", { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function formatNumber(value: number | string | null | undefined, digits = 4): string {
  if (value === null || value === undefined) return "-";
  if (typeof value === "string") return value;
  if (!Number.isFinite(value)) return "-";
  if (Number.isInteger(value)) return value.toLocaleString("id-ID");
  return value.toLocaleString("id-ID", { maximumFractionDigits: digits });
}

export function providerLabel(provider: string): string {
  const map: Record<string, string> = { "9router": "9Router", openrouter: "OpenRouter" };
  return map[provider] || provider;
}

export const LEVEL_STYLE: Record<string, string> = {
  tinggi: "border-emerald-400/25 bg-emerald-400/10 text-emerald-300",
  sedang: "border-amber-400/25 bg-amber-400/10 text-amber-300",
  "perlu ditinjau": "border-rose-400/25 bg-rose-400/10 text-rose-300",
};

export const BTN_PRIMARY = "btn-primary";
export const BTN_SECONDARY = "btn-secondary";
export const BTN_DANGER = "btn-danger";
export const CARD = "panel p-5";
export const INPUT = "field";
export const LABEL = "field-label";
