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
export type MLResult = {
  target: string; task: string; n_rows: number; n_train: number; n_test: number; n_features: number;
  classes: string[]; models: Record<string, MLModelMetrics>; best_model: string; best_metrics: MLModelMetrics;
  feature_importance: { feature: string; importance: number }[]; charts: ChartItem[]; notes: string[];
  test_size: number; cleaning: Record<string, number>; algorithm_choice?: Record<string, unknown>;
  model_card?: {
    target: string; task: string; best_model: string; metrics: Record<string, number>;
    ranking: { model: string; score: number | null }[]; top_features: { feature: string; importance: number }[];
    cleaning: Record<string, number>; reproducibility: { random_state: number; test_size: number };
    narrative: string; limitations: string[];
  };
  run_id_db?: number;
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
  status: string; db: boolean; ollama_host: string; providers: string[]; journals: number;
  model_defaults: { provider: string; model: string };
};
export type AppSettings = { default_provider: string; default_model: string; chart_theme: string };

export const API_PREFIX = "/api";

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
  const map: Record<string, string> = { ollama: "Ollama (lokal)", "9router": "9Router", openrouter: "OpenRouter" };
  return map[provider] || provider;
}

export const LEVEL_STYLE: Record<string, string> = {
  tinggi: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
  sedang: "border-amber-500/40 bg-amber-500/10 text-amber-300",
  "perlu ditinjau": "border-rose-500/40 bg-rose-500/10 text-rose-300",
};

export const BTN_PRIMARY =
  "inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50";
export const BTN_SECONDARY =
  "inline-flex items-center justify-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-medium text-slate-200 transition hover:border-slate-500 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50";
export const BTN_DANGER =
  "inline-flex items-center justify-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-50";
export const CARD = "rounded-2xl border border-slate-800 bg-slate-900/60 p-5";
export const INPUT =
  "w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none transition placeholder:text-slate-500 focus:border-cyan-500";
export const LABEL = "mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-400";
