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
export type ClaimEvidenceItem = {
  id?: number; doc_id?: string | null; chunk_id?: string | null; page?: number | null;
  quote: string; match_score?: number | null; relation?: string; doc_title?: string;
};
export type ClaimCitationCheck = {
  raw: string; page?: number | null; doc_id?: string | null; title?: string;
  status: string; match_score?: number; claim?: string;
};
export type ClaimItem = {
  text: string; section?: string; status: string; status_label?: string;
  numeric_ok?: boolean | null; numeric?: { total: number; supported: number; ratio: number; unsupported?: string[] };
  citation_count?: number; citations?: ClaimCitationCheck[]; evidence_kind?: string;
  evidence?: ClaimEvidenceItem[]; confidence?: number;
};
export type ClaimSummary = {
  total: number; didukung: number; sebagian: number; perlu_ditinjau: number;
  tidak_didukung: number; belum_cukup_bukti: number; supported_ratio: number;
  uncertainty_level: "bukti_kuat" | "ketidakpastian" | "belum_cukup_bukti" | string;
  uncertainty_label?: string;
};
export type Verification = {
  total: number; supported: number; ratio: number; unsupported: string[]; level: string;
  citations_mentioned?: { title: string; page?: number; doc_id?: string }[];
  claims?: ClaimItem[]; claim_summary?: ClaimSummary; citation_checks?: ClaimCitationCheck[];
  uncertainty_level?: string; uncertainty_label?: string; claim_error?: string;
};
export type EvidenceSnippet = {
  id: number; doc_id?: string | null; doc_title?: string; doi?: string; version?: number;
  chunk_id?: string | null; page?: number | null; section?: string | null; quote: string;
  note?: string; tags: string[]; created_at?: string;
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
  reproducibility?: ReproInfo | null;
  dataset_version?: DatasetVersion | null;
};
export type ReproInfo = {
  manifest_id?: number | null; manifest_sha256?: string; replay_supported?: boolean;
  legacy?: boolean; note?: string; created_at?: string; run_type?: string; run_id?: string;
  dataset_version?: { id?: number | null; version_number?: number | null; sha256?: string | null };
  environment?: { python?: string; git?: { commit?: string; dirty?: boolean | null; source?: string }; libraries?: Record<string, string> };
  timing?: { started_at?: string; finished_at?: string; duration_ms?: number | null };
  artifact_count?: number;
  manifest_summary?: {
    schema_version?: number; created_at?: string; run_type?: string; run_id?: string;
    dataset?: { dataset_id?: string; version_id?: number | null; version_number?: number | null; sha256?: string | null; rows?: number | null; cols?: number | null };
    config?: Record<string, unknown>; metrics?: Record<string, unknown>;
    artifacts?: { path?: string; sha256?: string | null; size?: number | null }[];
  };
};
export type DatasetVersion = {
  id: number; dataset_id: string; version_number: number; parent_version_id?: number | null;
  sha256: string; rows: number; cols: number; change_type: string; change_summary?: string;
  params?: Record<string, unknown>; source_run_type?: string | null; source_run_id?: string | null;
  is_current: boolean; created_at?: string;
};
export type LineageEvent = {
  id: number; dataset_id: string; version_id?: number | null; parent_version_id?: number | null;
  event_type: string; description?: string; params?: Record<string, unknown>;
  rows_before?: number | null; rows_after?: number | null; cols_before?: number | null; cols_after?: number | null;
  source_run_type?: string | null; source_run_id?: string | null; created_at?: string;
};
export type LineagePayload = {
  dataset_id: string; current_version: DatasetVersion | null; versions: DatasetVersion[]; events: LineageEvent[];
};
export type ReproManifestItem = {
  id: number; run_type: string; run_id: string; dataset_id?: string | null; dataset_version_id?: number | null;
  manifest_sha256: string; created_at?: string; manifest: Record<string, unknown>;
};
export type ManifestCheck = {
  kind: string; target: string; expected?: string | null; actual?: string | null; ok: boolean; note?: string;
};
export type ManifestVerifyResult = {
  ok: boolean; checked_at: string; manifest_id: number; manifest_sha256: string;
  checks: ManifestCheck[]; mismatches: ManifestCheck[];
};
export type ReplayComparisonRow = { metric: string; original: number; replay: number; delta: number };
export type ManifestReplayResult = {
  ok: boolean; manifest_id: number; run_type: string; replay_manifest?: ReproInfo | null;
  comparison: ReplayComparisonRow[]; all_metrics_match: boolean; metrics_match?: boolean | null;
  original_metrics?: Record<string, number>; replay_metrics?: Record<string, number>;
  result?: Record<string, unknown>; note?: string;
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
export type LatestML = { run_id?: number; target?: string; task?: string; created_at?: string; result: MLResult | null; reproducibility?: ReproInfo | null };
export type RefineryResult = {
  run_id: string; dataset_id: string; target: string; target_reason: string; target_source: string; task: string;
  cleaning: Record<string, number>; cleaned_csv: string;
  tokenization: { column: string; n_docs: number; vocab_size: number; total_tokens: number; top_tokens: { token: string; count: number }[]; tfidf_top: { term: string; weight: number }[]; chart: string }[];
  importance: { ok: boolean; error?: string; features: { feature: string; importance: number; group?: string }[]; target?: string; task?: string; chart?: string };
  insight: { content: string; steps: Record<string, unknown>[]; figures: ChartItem[]; model: string; error: string | null };
  notes: string[]; run_id_db?: number; reproducibility?: ReproInfo | null; dataset_version?: DatasetVersion | null;
  applied_fixes?: HealthFixApplied[];
};
export type LatestRefinery = { run_id?: number; target?: string; created_at?: string; result: RefineryResult | null; reproducibility?: ReproInfo | null };
export type SandboxOutput = { ok: boolean; stdout: string; error: string; figures: string[]; elapsed: number };
export type ReportItem = {
  id: number; dataset_id: string; dataset_name?: string; title: string; docx_path: string; pdf_path: string;
  md_path: string; created_at?: string; markdown?: string; verification?: Verification | null; warnings?: string[];
  figures?: ChartItem[];
};
export type JournalDoc = {
  doc_id: string; title: string; authors: string; year: string; filename: string; pages: number; chunks: number;
  backend: string; indexed_at: string; doi?: string; journal?: string; volume?: string; issue?: string;
  page_range?: string; url?: string; abstract?: string; file_sha256?: string; version?: number;
  is_current?: boolean; previous_doc_id?: string; duplicate?: boolean;
};
export type JournalChunk = {
  id: string; doc_id: string; page: number; chunk_index: number; section?: string; text: string; is_current?: boolean;
};
export type JournalDetail = {
  document: JournalDoc; chunks: JournalChunk[]; versions: JournalDoc[];
};
export type JournalSearchResult = {
  doc_id: string; title: string; authors: string; year: string; page: number; chunk_index: number; filename: string;
  snippet: string; score: number; semantic: number; keyword: number; citation: string;
  doi?: string; journal?: string; version?: number;
};
export type HealthInfo = {
  status: string; db: boolean; providers: string[]; journals: number;
  model_defaults: { provider: string; model: string };
};
export type AppSettings = { default_provider: string; default_model: string; chart_theme: string };

export type DataHealthFix = { id: string; label: string; description: string };
export type DataHealthIssue = {
  id: string; title: string; problem: string;
  severity: "info" | "warning" | "error";
  columns: string[]; details: Record<string, unknown>; fixes: DataHealthFix[];
};
export type DataHealthReport = {
  dataset_id: string | null; name?: string; rows: number; cols: number;
  issues: DataHealthIssue[]; suggested_target: string | null;
  suggested_time_column: string | null; summary: string;
};
export type HealthFixApplied = { issue_id: string; fix_id: string; description: string };
export type HealthFixResult = {
  applied: HealthFixApplied[]; summary: string; rows: number; cols: number;
  profile: Record<string, unknown>;
  dataset_version: { version_number: number; change_type: string } | null;
  remaining_report: DataHealthReport;
};
export type DataAnalysisColumn = {
  name: string; kind: string; role: string;
  unique: number; unique_pct: number; missing: number; missing_pct: number;
  summary: string;
};
export type DataAnalysisCorrelation = { a: string; b: string; r: number; strength: string; note: string };
export type DataAnalysisReport = {
  dataset_id: string | null; name?: string; rows: number; cols: number;
  columns: DataAnalysisColumn[]; correlations: DataAnalysisCorrelation[];
  patterns: string[]; issues: DataHealthIssue[];
  suggested_target: string | null; suggested_time_column: string | null;
  summary: string;
};
export type AnalysisPreview = {
  before: { rows: number; cols: number; columns: string[] };
  after: { rows: number; cols: number; columns: string[] };
  changes: string[];
  sample: Record<string, unknown>[];
};
export type FriendlyErrorInfo = {
  message: string; suggestion?: string;
  fixes?: { issue_id: string; fix_id: string; label?: string }[];
};

export class FriendlyApiError extends Error {
  friendly: FriendlyErrorInfo;
  constructor(message: string, friendly: FriendlyErrorInfo) {
    super(message);
    this.name = "FriendlyApiError";
    this.friendly = friendly;
  }
}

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
    let friendly: FriendlyErrorInfo | null = null;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") detail = data.detail;
      else if (data.detail && typeof data.detail === "object") {
        const d = data.detail as FriendlyErrorInfo;
        if (typeof d.message === "string") friendly = d;
        else detail = JSON.stringify(data.detail);
      }
    } catch {
      // respons bukan JSON
    }
    if (friendly) throw new FriendlyApiError(friendly.message || detail, friendly);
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

export const CLAIM_STATUS_STYLE: Record<string, string> = {
  didukung: "border-emerald-400/25 bg-emerald-400/10 text-emerald-300",
  sebagian: "border-sky-400/25 bg-sky-400/10 text-sky-300",
  perlu_ditinjau: "border-amber-400/25 bg-amber-400/10 text-amber-300",
  tidak_didukung: "border-rose-400/25 bg-rose-400/10 text-rose-300",
  belum_cukup_bukti: "border-slate-500/30 bg-slate-500/10 text-slate-300",
};

export const UNCERTAINTY_STYLE: Record<string, string> = {
  bukti_kuat: "border-emerald-400/25 bg-emerald-400/10 text-emerald-300",
  ketidakpastian: "border-amber-400/25 bg-amber-400/10 text-amber-300",
  belum_cukup_bukti: "border-slate-500/30 bg-slate-500/10 text-slate-300",
};
