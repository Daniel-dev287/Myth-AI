"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  BarChart3, Brain, Code2, Database, Eye, FileText, FlaskConical, GitBranch, Play, RefreshCw, ShieldCheck, Sparkles, Trash2, Upload,
} from "lucide-react";
import LineagePanel from "./LineagePanel";
import Markdown from "./Markdown";
import ReportCard from "./ReportCard";
import { EmptyState, ErrorBanner, FriendlyError, Notice, SectionCard, Spinner, StatCard, VerificationBadge } from "./ui";
import {
  api, artifactUrl, BTN_DANGER, BTN_PRIMARY, BTN_SECONDARY, CARD, formatDate, formatNumber, INPUT, LABEL, postJson,
  type ChartItem, type AnalysisPreview, type DataAnalysisReport, type DatasetDetail, type DatasetItem,
  type HealthFixResult, type LatestML, type LatestRefinery, type MLEvaluationResult, type MLModelResult,
  type MLRecommendation, type MLResult, type RefineryResult, type ReportItem, type SandboxOutput,
  type Verification,
} from "@/lib/api";

type SubTab = "ringkasan" | "grafik" | "automl" | "refinery" | "lineage" | "sandbox" | "laporan";

const SUBTABS = [
  { id: "ringkasan", label: "Ringkasan", Icon: Eye },
  { id: "grafik", label: "Grafik", Icon: BarChart3 },
  { id: "automl", label: "Auto-ML", Icon: Brain },
  { id: "refinery", label: "Olah Data", Icon: FlaskConical },
  { id: "lineage", label: "Lineage & Versi", Icon: GitBranch },
  { id: "sandbox", label: "Sandbox", Icon: Code2 },
  { id: "laporan", label: "Laporan", Icon: FileText },
] as const;

const DEFAULT_CODE = `# Dataset tersedia sebagai variabel df (pandas DataFrame).
print("Bentuk data:", df.shape)
print("Kolom:", list(df.columns))
print()
print(df.describe(include="all").T.head(10))
`;

function suggestTarget(columns: string[]): string {
  const hints = ["target", "label", "kelas", "class", "churn", "puas", "kepuasan", "rating", "harga", "total", "jumlah", "penjualan", "nilai"];
  const lower = columns.map((c) => c.toLowerCase());
  for (const hint of hints) {
    const idx = lower.findIndex((c) => c === hint || c.includes(hint));
    if (idx >= 0) return columns[idx];
  }
  return columns[columns.length - 1] || "";
}

function round(value: number, digits = 2): string {
  return value.toLocaleString("id-ID", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

const TASK_LABELS: Record<string, string> = {
  classification: "Klasifikasi",
  regression: "Regresi",
  ordinal_classification: "Klasifikasi Ordinal",
  count_prediction: "Prediksi Jumlah (Count)",
  time_series_forecast: "Peramalan Time Series",
};

const METRIC_LABELS: Record<string, string> = {
  accuracy: "Akurasi", f1_macro: "F1-macro", f1_weighted: "F1-weighted",
  precision_macro: "Presisi-macro", recall_macro: "Recall-macro",
  r2: "R²", rmse: "RMSE", mae: "MAE", mape_pct: "MAPE (%)",
  qwk: "QWK", poisson_deviance: "Poisson deviance",
};

function taskLabel(task?: string): string {
  if (!task) return "-";
  return TASK_LABELS[task] || task;
}

function metricLabel(key?: string): string {
  if (!key) return "Metrik";
  return METRIC_LABELS[key] || key;
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function primaryMetricForTask(task?: string): string {
  if (task === "classification") return "f1_macro";
  if (task === "ordinal_classification") return "qwk";
  if (task === "count_prediction" || task === "time_series_forecast") return "rmse";
  return "r2";
}

function modelCvValue(metrics: MLModelResult, key: string): { mean: number | null; std: number | null } {
  const cvMean = metrics.cv?.mean?.[key];
  const cvStd = metrics.cv?.std?.[key];
  return {
    mean: num(cvMean) ?? num(metrics[key]),
    std: num(cvStd),
  };
}

function ConfusionMatrixTable({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const max = Math.max(1, ...matrix.flat());
  return (
    <div className="overflow-x-auto">
      <table className="min-w-max border-separate border-spacing-1 text-xs">
        <thead>
          <tr className="text-slate-400">
            <th className="px-2 py-1 text-left font-medium">Aktual \ Prediksi</th>
            {labels.map((label) => (
              <th key={label} className="px-2 py-1 text-center font-medium text-slate-300">{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i] ?? i}>
              <th className="px-2 py-1 text-left font-medium text-slate-300">{labels[i]}</th>
              {row.map((value, j) => {
                const ratio = Number(value) / max;
                const alpha = value > 0 ? 0.12 + ratio * 0.5 : 0.02;
                return (
                  <td
                    key={`${i}-${j}`}
                    className="min-w-[48px] rounded-md border border-white/10 px-2 py-1.5 text-center font-mono text-slate-100"
                    style={{ backgroundColor: `rgba(34, 211, 238, ${alpha.toFixed(3)})` }}
                  >
                    {formatNumber(value)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function diagnosticHighlights(ml: MLResult): { label: string; value: string }[] {
  const out: { label: string; value: string }[] = [];
  const data = ml.diagnostics?.data;
  const model = ml.diagnostics?.model;
  if (data?.missing_pct != null) out.push({ label: "Sel kosong", value: `${formatNumber(data.missing_pct, 2)}%` });
  if (data?.duplicate_rows != null) out.push({ label: "Baris duplikat", value: formatNumber(data.duplicate_rows) });
  const vif = data?.multicollinearity?.vif || [];
  if (vif.length) {
    const top = vif.slice(0, 3).map((v) => `${v.feature} (${formatNumber(v.vif, 2)})`).join(", ");
    out.push({ label: "VIF tertinggi", value: top });
  }
  if (data?.multicollinearity?.condition_number != null) {
    out.push({ label: "Condition number", value: formatNumber(data.multicollinearity.condition_number, 2) });
  }
  if (data?.outliers?.length) {
    const top = data.outliers.slice(0, 3).map((o) => `${o.feature} (${o.count})`).join(", ");
    out.push({ label: "Outlier IQR", value: top });
  }
  const assumptions = model?.assumptions;
  const normality = assumptions?.normality_residuals as { jarque_bera_p?: number | null; status?: string } | undefined;
  if (normality) {
    out.push({
      label: "Normalitas residual",
      value: `${normality.status || "-"}${normality.jarque_bera_p != null ? ` (p=${formatNumber(normality.jarque_bera_p, 4)})` : ""}`,
    });
  }
  const bp = assumptions?.homoscedasticity_breusch_pagan as { p_value?: number | null; status?: string } | undefined;
  if (bp) {
    out.push({
      label: "Heteroskedastisitas (BP)",
      value: `${bp.status || "-"}${bp.p_value != null ? ` (p=${formatNumber(bp.p_value, 4)})` : ""}`,
    });
  }
  const dw = assumptions?.independence_durbin_watson as { stat?: number | null; status?: string } | undefined;
  if (dw) out.push({ label: "Durbin-Watson", value: `${formatNumber(dw.stat, 3)} (${dw.status || "-"})` });
  const ac = model?.residual_autocorrelation;
  if (ac) {
    out.push({
      label: "Autokorelasi residual",
      value: `${ac.status || "-"}${ac.ljung_box_p != null ? ` (Ljung-Box p=${formatNumber(ac.ljung_box_p, 4)})` : ""}`,
    });
  }
  if (model?.adjacent_accuracy != null) {
    out.push({ label: "Adjacent accuracy", value: formatNumber(model.adjacent_accuracy) });
  }
  if (model?.probabilities?.mean_max_confidence != null) {
    out.push({ label: "Rata-rata keyakinan probabilitas", value: formatNumber(model.probabilities.mean_max_confidence) });
  }
  const pi = ml.uncertainty?.prediction_interval;
  if (pi && pi.residual_lower != null && pi.residual_upper != null) {
    out.push({
      label: `Interval prediksi ${Math.round((pi.confidence_level || 0.95) * 100)}%`,
      value: `prediksi ${formatNumber(pi.residual_lower)} s.d. ${formatNumber(pi.residual_upper)}`,
    });
  }
  return out;
}

function buildDraft(detail: DatasetDetail, ml: MLResult | null, refinery: RefineryResult | null): string {
  const profile = detail.profile;
  const lines: string[] = [];
  const numericCols = profile.types?.numeric || [];
  const categoricalCols = profile.types?.categorical || [];

  lines.push("## Ringkasan Eksekutif");
  lines.push("");
  lines.push(
    `Laporan ini merangkum analisis dataset **${detail.name}** yang terdiri dari ${detail.rows} baris dan ${detail.cols} kolom. ` +
    `Total sel kosong tercatat ${profile.total_nulls} (${profile.missing_pct}% dari seluruh sel) dan ditemukan ${profile.duplicate_rows} baris duplikat. ` +
    (numericCols.length ? `Dataset memiliki ${numericCols.length} kolom numerik dan ${categoricalCols.length} kolom kategorikal. ` : "") +
    (ml ? `Pemodelan Auto-ML terbaik menggunakan **${ml.best_model}** untuk target **${ml.target}** (${ml.task}). ` : "") +
    (refinery ? `Tahap Olah Data memilih target **${refinery.target}** dan menghasilkan ${refinery.importance.features?.length || 0} fitur yang dianalisis.` : ""),
  );
  lines.push("");

  lines.push("## Gambaran Data dan Kualitas Data");
  lines.push("");
  lines.push("| Kolom | Jenis | Null (%) | Nilai unik |");
  lines.push("| --- | --- | --- | --- |");
  for (const col of profile.columns.slice(0, 20)) {
    lines.push(`| ${col.name} | ${col.kind} | ${col.null_pct} | ${col.unique} |`);
  }
  lines.push("");
  if (profile.quality_issues?.length) {
    lines.push("Masalah kualitas data yang terdeteksi sistem:");
    lines.push("");
    for (const issue of profile.quality_issues) lines.push(`- ${issue}`);
  } else {
    lines.push("Tidak ada masalah kualitas data utama yang dilaporkan sistem.");
  }
  lines.push("");

  lines.push("## Temuan Utama");
  lines.push("");
  const findings: string[] = [];
  findings.push(`Dataset berisi ${detail.rows} baris dan ${detail.cols} kolom dengan proporsi sel kosong ${profile.missing_pct}%.`);
  findings.push(`Jumlah baris duplikat yang terdeteksi adalah ${profile.duplicate_rows}.`);
  const firstNum = numericCols[0];
  const stats = firstNum ? profile.numeric_describe?.[firstNum] : undefined;
  if (firstNum && stats && typeof stats.mean === "number") {
    const parts = [`rata-rata ${round(stats.mean)}`];
    if (typeof stats.min === "number") parts.push(`minimum ${round(stats.min)}`);
    if (typeof stats.max === "number") parts.push(`maksimum ${round(stats.max)}`);
    findings.push(`Kolom numerik **${firstNum}** memiliki ${parts.join(", ")}.`);
  }
  const topFeature = ml?.feature_importance?.[0];
  if (ml) {
    const primaryKey = ml.validation?.primary_metric || ml.cv?.primary_metric || primaryMetricForTask(ml.task);
    const testValue = num(ml.best_metrics[primaryKey]);
    const cvMean = num(ml.best_cv_metrics?.mean) ?? modelCvValue(ml.models[ml.best_model] || {}, primaryKey).mean;
    const cvStd = num(ml.best_cv_metrics?.std) ?? modelCvValue(ml.models[ml.best_model] || {}, primaryKey).std;
    const parts: string[] = [];
    if (cvMean != null) parts.push(`CV ${metricLabel(primaryKey)} ${round(cvMean, 3)}${cvStd != null ? ` ± ${round(cvStd, 3)}` : ""}`);
    if (testValue != null) parts.push(`test final ${metricLabel(primaryKey)} ${round(testValue, 3)}`);
    findings.push(
      `Model terbaik **${ml.best_model}** untuk memprediksi **${ml.target}** (${ml.task_label || taskLabel(ml.task)}) memperoleh ${parts.join(" dan ") || "metrik pada tabel model"}.`,
    );
    if (topFeature) findings.push(`Fitur paling berpengaruh dalam model adalah **${topFeature.feature}** dengan importance ${round(topFeature.importance, 3)}.`);
  }
  if (refinery) {
    findings.push(
      `Pembersihan Olah Data memakai ${refinery.cleaning.rows_original} baris awal, menghapus ${refinery.cleaning.duplicates_removed} duplikat, ` +
      `dan menyisakan ${refinery.cleaning.rows_after} baris untuk analisis fitur.`,
    );
    const tok = refinery.tokenization?.[0];
    if (tok && tok.top_tokens?.length) {
      findings.push(
        `Pada kolom teks **${tok.column}** terdapat ${tok.total_tokens} token dengan kosakata ${tok.vocab_size}; ` +
        `token tersering adalah "${tok.top_tokens[0].token}" (${tok.top_tokens[0].count} kemunculan).`,
      );
    }
    const refTop = refinery.importance?.features?.[0];
    if (refTop) findings.push(`Fitur paling penting pada Olah Data adalah **${refTop.feature}** dengan importance ${round(refTop.importance, 3)}.`);
  }
  for (const f of findings) lines.push(`- ${f}`);
  lines.push("");

  lines.push("## Analisis Mendalam");
  lines.push("");
  if (ml) {
    const primaryKey = ml.validation?.primary_metric || ml.cv?.primary_metric || primaryMetricForTask(ml.task);
    const strategy = ml.validation?.strategy || "split";
    const folds = ml.validation?.cv_folds_used;
    const repeats = ml.validation?.cv_repeats || 1;
    lines.push(
      `Auto-ML memakai ${ml.n_train} baris non-test dan ${ml.n_test} baris test terkunci dengan ${ml.n_features} fitur. ` +
      `Validasi: ${strategy}${folds ? ` (${folds} fold × ${repeats} repeat)` : ""}; model dipilih dari metrik CV ` +
      `${metricLabel(primaryKey)} dan test hanya dievaluasi sekali untuk model terpilih. ` +
      `Pemilihan algoritma dilakukan secara ${ml.algorithm_choice?.source === "ai" ? "oleh AI" : "deterministik oleh sistem"} dengan seed ${ml.validation?.random_state ?? 42}.`,
    );
    lines.push("");
    const ranking = Object.entries(ml.models || {}).slice(0, 6);
    if (ranking.length) {
      lines.push(`| Model | CV ${metricLabel(primaryKey)} (mean ± std) | Test final |`);
      lines.push("| --- | --- | --- |");
      for (const [name, metrics] of ranking) {
        const cv = modelCvValue(metrics, primaryKey);
        const testValue = num(metrics.test?.metrics?.[primaryKey]);
        const cvText = cv.mean != null
          ? `${round(cv.mean, 3)}${cv.std != null ? ` ± ${round(cv.std, 3)}` : ""}`
          : "-";
        lines.push(`| ${name} | ${cvText} | ${testValue != null ? round(testValue, 3) : "-"} |`);
      }
      lines.push("");
    }
    const ci = ml.uncertainty?.bootstrap?.metrics?.[primaryKey] ?? ml.models[ml.best_model]?.test?.confidence_interval?.[primaryKey];
    if (ci && ci.lower != null && ci.upper != null) {
      const level = Math.round((ml.uncertainty?.confidence_level || 0.95) * 100);
      lines.push(`Interval kepercayaan ${level}% bootstrap untuk ${metricLabel(primaryKey)}: [${round(ci.lower, 3)}, ${round(ci.upper, 3)}].`);
      lines.push("");
    }
    if (ml.model_card?.narrative) {
      lines.push(ml.model_card.narrative);
      lines.push("");
    }
  }
  if (refinery?.insight?.error) {
    lines.push("Catatan: insight naratif AI tidak dibuat pada Olah Data (" + refinery.insight.error + "), sehingga analisis ini memakai hasil komputasi deterministik.");
    lines.push("");
  }
  if (refinery?.insight?.content) {
    lines.push(refinery.insight.content);
    lines.push("");
  }
  if (!ml && !refinery) {
    lines.push("Belum ada hasil Auto-ML atau Olah Data yang tersimpan untuk dataset ini. Jalankan tab Auto-ML atau Olah Data terlebih dahulu agar laporan memuat temuan model dan fitur.");
    lines.push("");
  }

  lines.push("## Rekomendasi");
  lines.push("");
  if (profile.duplicate_rows > 0) lines.push("- Bersihkan baris duplikat sebelum analisis lanjutan agar tidak terjadi pengulangan bukti.");
  if (profile.total_nulls > 0) lines.push("- Tindak lanjuti nilai kosong pada kolom dengan null tertinggi menggunakan imputasi atau pengumpulan data ulang.");
  if (topFeature) lines.push(`- Validasi lebih lanjut variabel **${topFeature.feature}** dengan data baru sebelum dijadikan dasar keputusan; importance bukan bukti sebab-akibat.`);
  lines.push("- Lakukan validasi tambahan (misalnya validasi silang atau data periode berikutnya) sebelum model dipakai untuk keputusan operasional.");
  lines.push("- Cocokkan temuan dengan literatur jurnal relevan melalui panel Second Brain dan cantumkan sitasi pada laporan final.");
  lines.push("");

  lines.push("## Metodologi");
  lines.push("");
  lines.push(
    `Analisis dijalankan dengan tool deterministik Myth AI: profil data (${detail.rows} baris, ${detail.cols} kolom), ` +
    `Auto-ML dengan validasi ${ml?.validation?.strategy || "split"} dan proporsi data uji ${ml ? ml.test_size : 0.2}, ` +
    "Olah Data (pembersihan, tokenisasi/TF-IDF, feature importance), diagnostik statistik, " +
    "serta verifikasi angka terhadap bukti hasil tool. Nilai yang ditampilkan dihitung langsung dari dataset yang diunggah.",
  );
  return lines.join("\n");
}

export default function DataLab() {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [subtab, setSubtab] = useState<SubTab>("ringkasan");
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [loadingDataset, setLoadingDataset] = useState(false);

  const [charts, setCharts] = useState<ChartItem[]>([]);
  const [loadingCharts, setLoadingCharts] = useState(false);
  const [chartsError, setChartsError] = useState("");
  const chartsForRef = useRef("");

  const [ml, setMl] = useState<LatestML | null>(null);
  const [mlTarget, setMlTarget] = useState("");
  const [mlTask, setMlTask] = useState("");
  const [mlStrategy, setMlStrategy] = useState("cv");
  const [mlFolds, setMlFolds] = useState(5);
  const [mlRepeats, setMlRepeats] = useState(1);
  const [mlTimeColumn, setMlTimeColumn] = useState("");
  const [mlHorizon, setMlHorizon] = useState(1);
  const [mlClassOrder, setMlClassOrder] = useState("");
  const [mlRec, setMlRec] = useState<MLRecommendation | null>(null);
  const [mlRecLoading, setMlRecLoading] = useState(false);
  const [mlRecError, setMlRecError] = useState("");
  const mlTaskTouched = useRef(false);
  const [mlTestSize, setMlTestSize] = useState(0.2);
  const [mlUseAi, setMlUseAi] = useState(false);
  const [mlAlgos, setMlAlgos] = useState("");
  const [mlRunning, setMlRunning] = useState(false);
  const [mlError, setMlError] = useState("");
  const [mlErrorObj, setMlErrorObj] = useState<Error | null>(null);
  const [analysis, setAnalysis] = useState<DataAnalysisReport | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState("");
  const [selectedFixes, setSelectedFixes] = useState<Set<string>>(new Set());
  const [applyingFixes, setApplyingFixes] = useState(false);
  const [fixNotice, setFixNotice] = useState("");
  const [preview, setPreview] = useState<AnalysisPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [evalFile, setEvalFile] = useState<File | null>(null);
  const [evalRunning, setEvalRunning] = useState(false);
  const [evalResult, setEvalResult] = useState<MLEvaluationResult | null>(null);
  const [evalError, setEvalError] = useState("");

  const [refinery, setRefinery] = useState<LatestRefinery | null>(null);
  const [refTarget, setRefTarget] = useState("");
  const [refUseAi, setRefUseAi] = useState(false);
  const [refRunning, setRefRunning] = useState(false);
  const [refError, setRefError] = useState("");

  const [code, setCode] = useState(DEFAULT_CODE);
  const [sandboxRunning, setSandboxRunning] = useState(false);
  const [sandboxOut, setSandboxOut] = useState<SandboxOutput | null>(null);
  const [sandboxError, setSandboxError] = useState("");

  const [reports, setReports] = useState<ReportItem[]>([]);
  const [reportTitle, setReportTitle] = useState("");
  const [reportMd, setReportMd] = useState("");
  const [reportView, setReportView] = useState<"tulis" | "pratinjau">("tulis");
  const [reportRunning, setReportRunning] = useState(false);
  const [reportError, setReportError] = useState("");
  const [reportCheck, setReportCheck] = useState<Verification | null>(null);
  const [reportCheckLoading, setReportCheckLoading] = useState(false);
  const [reportCheckError, setReportCheckError] = useState("");
  const [createdReport, setCreatedReport] = useState<ReportItem | null>(null);
  const [lineageRefresh, setLineageRefresh] = useState(0);

  useEffect(() => {
    const sub = new URLSearchParams(window.location.search).get("sub") as SubTab | null;
    if (sub && SUBTABS.some((t) => t.id === sub)) setSubtab(sub);
  }, []);

  const changeSubtab = (next: SubTab) => {
    setSubtab(next);
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("tab", "datalab");
      url.searchParams.set("sub", next);
      window.history.replaceState(null, "", url.toString());
    } catch {
      // history tidak tersedia
    }
  };

  const loadDatasets = useCallback(async (preferId?: string) => {
    try {
      const res = await api<{ datasets: DatasetItem[] }>("/datasets");
      setDatasets(res.datasets);
      setSelectedId((prev) => {
        if (preferId) return preferId;
        if (prev && res.datasets.some((d) => d.id === prev)) return prev;
        return res.datasets[0]?.id || "";
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat daftar dataset");
    }
  }, []);

  useEffect(() => {
    void loadDatasets();
  }, [loadDatasets]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      setMl(null);
      setRefinery(null);
      setReports([]);
      setCharts([]);
      return;
    }
    let cancelled = false;
    chartsForRef.current = "";
    setLoadingDataset(true);
    setError("");
    setDetail(null);
    setCharts([]);
    setChartsError("");
    setMl(null);
    setMlRec(null);
    setMlRecError("");
    setMlTask("");
    setMlTimeColumn("");
    setMlStrategy("cv");
    setMlFolds(5);
    setMlRepeats(1);
    setMlHorizon(1);
    setMlClassOrder("");
    mlTaskTouched.current = false;
    setRefinery(null);
    setReports([]);
    setRefTarget("");
    setCreatedReport(null);
    setReportMd("");
    setSandboxOut(null);
    setSandboxError("");
    setMlError("");
    setEvalFile(null);
    setEvalResult(null);
    setEvalError("");
    setRefError("");
    setReportError("");
    setReportCheck(null);
    setReportCheckError("");
    setReportCheckLoading(false);
    (async () => {
      try {
        const [d, m, r, rep] = await Promise.all([
          api<DatasetDetail>(`/datasets/${selectedId}`),
          api<LatestML>(`/datasets/${selectedId}/automl/latest`),
          api<LatestRefinery>(`/datasets/${selectedId}/refinery/latest`),
          api<{ reports: ReportItem[] }>(`/datasets/${selectedId}/reports`),
        ]);
        if (cancelled) return;
        setDetail(d);
        setMl(m.result ? m : null);
        setRefinery(r.result ? r : null);
        setReports(rep.reports);
        setMlTarget((prev) => (d.columns.includes(prev) && prev ? prev : suggestTarget(d.columns)));
        setReportTitle((prev) => prev || `Laporan Analisis Data - ${d.name}`);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : "Gagal memuat detail dataset");
      } finally {
        if (!cancelled) setLoadingDataset(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const refreshDatasetDetail = useCallback(async () => {
    if (!selectedId) return;
    try {
      const d = await api<DatasetDetail>(`/datasets/${selectedId}`);
      setDetail(d);
      setLineageRefresh((n) => n + 1);
    } catch {
      // detail akan dimuat ulang saat dataset dipilih kembali
    }
  }, [selectedId]);

  const loadAnalysis = useCallback(async () => {
    if (!selectedId) return;
    setAnalysisLoading(true);
    setAnalysisError("");
    try {
      const a = await api<DataAnalysisReport>(`/datasets/${selectedId}/analysis`);
      setAnalysis(a);
      setPreview(null);
      setPreviewError("");
      const defaults = new Set<string>();
      for (const issue of a.issues) {
        if (issue.fixes.length > 0) defaults.add(`${issue.id}:${issue.fixes[0].id}`);
      }
      setSelectedFixes(defaults);
      if (a.suggested_target) setRefTarget((prev) => prev || a.suggested_target || "");
    } catch (e) {
      setAnalysis(null);
      setAnalysisError(e instanceof Error ? e.message : "Gagal memuat analisis dataset");
    } finally {
      setAnalysisLoading(false);
    }
  }, [selectedId]);

  useEffect(() => {
    if (!selectedId) {
      setAnalysis(null);
      setPreview(null);
      setSelectedFixes(new Set());
      setFixNotice("");
      return;
    }
    void loadAnalysis();
  }, [selectedId, loadAnalysis]);

  const toggleFix = useCallback((key: string) => {
    setSelectedFixes((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }, []);

  const selectedFixesList = useCallback(
    () =>
      Array.from(selectedFixes)
        .map((key) => {
          const [issue_id, fix_id] = key.split(":");
          return issue_id && fix_id ? { issue_id, fix_id } : null;
        })
        .filter((f): f is { issue_id: string; fix_id: string } => f !== null),
    [selectedFixes],
  );

  // Jalur cepat: terapkan perbaikan dari error ramah (mis. tombol di Auto-ML).
  const applyHealthFixes = useCallback(async (keys: string[]) => {
    if (!selectedId || keys.length === 0) return;
    setApplyingFixes(true);
    setAnalysisError("");
    setFixNotice("");
    try {
      const fixes = keys
        .map((key) => {
          const [issue_id, fix_id] = key.split(":");
          return issue_id && fix_id ? { issue_id, fix_id } : null;
        })
        .filter((f): f is { issue_id: string; fix_id: string } => f !== null);
      const res = await postJson<HealthFixResult>(`/datasets/${selectedId}/health/fix`, { fixes });
      setFixNotice(res.summary);
      await refreshDatasetDetail();
      await loadAnalysis();
      const suggestedTime = res.remaining_report.suggested_time_column;
      if (suggestedTime) {
        setMlTimeColumn((prev) => (prev && prev !== suggestedTime ? prev : suggestedTime));
      }
    } catch (e) {
      setAnalysisError(e instanceof Error ? e.message : "Gagal menerapkan perbaikan data");
    } finally {
      setApplyingFixes(false);
    }
  }, [selectedId, refreshDatasetDetail, loadAnalysis]);

  // Langkah 2 Olah Data: pratinjau before/after tanpa menyimpan apa pun.
  const runPreview = useCallback(async () => {
    if (!selectedId) return;
    const fixes = selectedFixesList();
    if (fixes.length === 0) {
      setPreviewError("Pilih minimal satu perbaikan dulu.");
      return;
    }
    setPreviewLoading(true);
    setPreviewError("");
    setPreview(null);
    try {
      const res = await postJson<AnalysisPreview>(`/datasets/${selectedId}/analysis/preview`, { fixes });
      setPreview(res);
    } catch (e) {
      setPreviewError(e instanceof Error ? e.message : "Gagal membuat pratinjau");
    } finally {
      setPreviewLoading(false);
    }
  }, [selectedId, selectedFixesList]);

  const onUpload = async (file: File | null | undefined) => {
    if (!file) return;
    setError("");
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await api<DatasetDetail>("/datasets", { method: "POST", body: fd });
      await loadDatasets(res.id);
      changeSubtab("ringkasan");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal mengunggah dataset");
    } finally {
      setUploading(false);
    }
  };

  const removeDataset = async () => {
    if (!selectedId) return;
    if (!window.confirm("Hapus dataset ini beserta file unggahannya?")) return;
    try {
      await api(`/datasets/${selectedId}`, { method: "DELETE" });
      setSelectedId("");
      await loadDatasets();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menghapus dataset");
    }
  };

  const generateCharts = useCallback(async (id: string) => {
    if (!id) return;
    setLoadingCharts(true);
    setChartsError("");
    try {
      const res = await postJson<{ charts: ChartItem[]; theme: string }>(`/datasets/${id}/charts`, {});
      setCharts(res.charts);
    } catch (e) {
      setChartsError(e instanceof Error ? e.message : "Gagal membuat grafik");
    } finally {
      setLoadingCharts(false);
    }
  }, []);

  useEffect(() => {
    if (subtab !== "grafik" || !selectedId || chartsForRef.current === selectedId) return;
    chartsForRef.current = selectedId;
    void generateCharts(selectedId);
  }, [subtab, selectedId, generateCharts]);

  useEffect(() => {
    if (!selectedId || !mlTarget || !detail) {
      setMlRec(null);
      return;
    }
    let cancelled = false;
    setMlRecLoading(true);
    setMlRecError("");
    api<MLRecommendation>(`/datasets/${selectedId}/automl/recommendation?target=${encodeURIComponent(mlTarget)}`)
      .then((rec) => {
        if (cancelled) return;
        setMlRec(rec);
        if (!mlTaskTouched.current) {
          setMlTask(rec.recommended);
          const firstTime = rec.time_columns?.[0];
          if (firstTime) {
            setMlTimeColumn((prev) => (prev && detail.columns.includes(prev) ? prev : firstTime));
          }
        }
      })
      .catch((e) => {
        if (!cancelled) {
          setMlRec(null);
          setMlRecError(e instanceof Error ? e.message : "Gagal memuat rekomendasi jenis masalah");
        }
      })
      .finally(() => {
        if (!cancelled) setMlRecLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, mlTarget, detail]);

  const runAutoml = async () => {
    if (!selectedId || !detail) return;
    if (!mlTarget) {
      setMlError("Pilih kolom target terlebih dahulu.");
      return;
    }
    setMlRunning(true);
    setMlError("");
    setMlErrorObj(null);
    setEvalResult(null);
    setEvalError("");
    try {
      const algorithms = mlAlgos.trim() ? mlAlgos.split(",").map((s) => s.trim()).filter(Boolean) : undefined;
      const classOrder = mlTask === "ordinal_classification" && mlClassOrder.trim()
        ? mlClassOrder.split(",").map((s) => s.trim()).filter(Boolean)
        : undefined;
      const usesTime = mlTask === "time_series_forecast" || mlStrategy.startsWith("temporal");
      const result = await postJson<MLResult>(`/datasets/${selectedId}/automl`, {
        target: mlTarget,
        task: mlTask || "auto",
        test_size: mlTestSize,
        random_state: 42,
        use_ai: mlUseAi,
        algorithms,
        validation_strategy: mlTask === "time_series_forecast" ? "temporal" : mlStrategy,
        cv_folds: mlFolds,
        cv_repeats: mlTask === "time_series_forecast" ? 1 : mlRepeats,
        time_column: usesTime ? (mlTimeColumn || undefined) : undefined,
        forecast_horizon: mlHorizon,
        class_order: classOrder,
      });
      setMl({ result, target: result.target, task: result.task, run_id: result.run_id_db, created_at: new Date().toISOString() });
      setLineageRefresh((n) => n + 1);
      if (chartsForRef.current === selectedId) chartsForRef.current = "";
    } catch (e) {
      const err = e instanceof Error ? e : new Error("Auto-ML gagal");
      setMlError(err.message);
      setMlErrorObj(err);
    } finally {
      setMlRunning(false);
    }
  };

  const runEvaluateAdditional = async () => {
    if (!selectedId || !evalFile) return;
    setEvalRunning(true);
    setEvalError("");
    try {
      const fd = new FormData();
      fd.append("file", evalFile);
      const result = await api<MLEvaluationResult>(`/datasets/${selectedId}/automl/evaluate`, { method: "POST", body: fd });
      setEvalResult(result);
      setLineageRefresh((n) => n + 1);
    } catch (e) {
      setEvalError(e instanceof Error ? e.message : "Evaluasi data tambahan gagal");
    } finally {
      setEvalRunning(false);
    }
  };

  const runRefinery = async () => {
    if (!selectedId) return;
    setRefRunning(true);
    setRefError("");
    try {
      const result = await postJson<RefineryResult>(`/datasets/${selectedId}/refinery`, {
        target: refTarget || undefined, use_ai: refUseAi,
        fixes: selectedFixesList(),
      });
      setRefinery({ result, target: result.target, run_id: result.run_id_db, created_at: new Date().toISOString() });
      setLineageRefresh((n) => n + 1);
      try {
        const d = await api<DatasetDetail>(`/datasets/${selectedId}`);
        setDetail(d);
      } catch {
        // profil lama tetap ditampilkan bila pemuatan ulang gagal
      }
      if (chartsForRef.current === selectedId) chartsForRef.current = "";
      void loadAnalysis();
    } catch (e) {
      setRefError(e instanceof Error ? e.message : "Olah Data gagal");
    } finally {
      setRefRunning(false);
    }
  };

  const runSandbox = async () => {
    if (!selectedId || !code.trim()) return;
    setSandboxRunning(true);
    setSandboxError("");
    try {
      const result = await postJson<SandboxOutput>(`/datasets/${selectedId}/sandbox`, { code });
      setSandboxOut(result);
      setLineageRefresh((n) => n + 1);
    } catch (e) {
      setSandboxError(e instanceof Error ? e.message : "Sandbox gagal dijalankan");
    } finally {
      setSandboxRunning(false);
    }
  };

  const fillDraft = () => {
    if (!detail) return;
    setReportMd(buildDraft(detail, ml?.result || null, refinery?.result || null));
    setReportError("");
    setCreatedReport(null);
  };

  const checkReportClaims = async () => {
    if (!selectedId || reportMd.trim().length < 10) return;
    setReportCheckLoading(true);
    setReportCheckError("");
    try {
      const res = await postJson<Verification>("/research/verify", { text: reportMd, dataset_id: selectedId });
      setReportCheck(res);
    } catch (e) {
      setReportCheckError(e instanceof Error ? e.message : "Verifikasi klaim laporan gagal");
      setReportCheck(null);
    } finally {
      setReportCheckLoading(false);
    }
  };

  const submitReport = async () => {
    if (!selectedId || !detail) return;
    if (reportMd.trim().length < 40) {
      setReportError("Isi laporan minimal 40 karakter. Gunakan tombol 'Isi draf otomatis' bila perlu.");
      return;
    }
    setReportRunning(true);
    setReportError("");
    try {
      const result = await postJson<ReportItem>(`/datasets/${selectedId}/reports`, {
        title: reportTitle.trim() || `Laporan Analisis Data - ${detail.name}`,
        markdown: reportMd,
      });
      setCreatedReport(result);
      setLineageRefresh((n) => n + 1);
      const rep = await api<{ reports: ReportItem[] }>(`/datasets/${selectedId}/reports`);
      setReports(rep.reports);
    } catch (e) {
      setReportError(e instanceof Error ? e.message : "Gagal membuat laporan");
    } finally {
      setReportRunning(false);
    }
  };

  const mlResult = ml?.result || null;
  const refResult = refinery?.result || null;
  const mlPrimaryKey = mlResult
    ? (mlResult.validation?.primary_metric || mlResult.cv?.primary_metric || primaryMetricForTask(mlResult.task))
    : "";
  const mlBestModelResult = mlResult ? mlResult.models[mlResult.best_model] : undefined;
  const mlCvMean = mlResult
    ? (num(mlResult.best_cv_metrics?.mean) ?? modelCvValue(mlBestModelResult || {}, mlPrimaryKey).mean)
    : null;
  const mlCvStd = mlResult
    ? (num(mlResult.best_cv_metrics?.std) ?? modelCvValue(mlBestModelResult || {}, mlPrimaryKey).std)
    : null;
  const mlTestValue = mlResult ? num(mlResult.best_metrics[mlPrimaryKey]) : null;
  const mlCI = mlResult
    ? (mlResult.uncertainty?.bootstrap?.metrics?.[mlPrimaryKey]
      ?? mlBestModelResult?.test?.confidence_interval?.[mlPrimaryKey])
    : undefined;
  const mlWarnings = mlResult
    ? Array.from(new Set([
      ...(mlResult.diagnostics?.data?.warnings || []),
      ...(mlResult.diagnostics?.model?.warnings || []),
    ]))
    : [];
  const mlHighlights = mlResult ? diagnosticHighlights(mlResult) : [];
  const mlUsesTime = mlTask === "time_series_forecast" || mlStrategy.startsWith("temporal");
  const mlForecast = mlTask === "time_series_forecast";

  return (
    <div className="space-y-4">
      <div className={`${CARD} flex flex-wrap items-end gap-3`}>
        <div className="min-w-[220px] flex-1">
          <label className={LABEL} htmlFor="dataset-select">Dataset aktif</label>
          <select
            id="dataset-select"
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            className={INPUT}
          >
            {datasets.length === 0 && <option value="">Belum ada dataset</option>}
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>{d.name} — {d.rows}×{d.cols}</option>
            ))}
          </select>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label className={`${BTN_PRIMARY} cursor-pointer`}>
            {uploading ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Upload className="h-4 w-4" aria-hidden />}
            {uploading ? "Mengunggah..." : "Unggah Dataset"}
            <input
              type="file"
              accept=".csv,.tsv,.txt,.xlsx,.xlsm"
              className="hidden"
              disabled={uploading}
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = "";
                void onUpload(file);
              }}
            />
          </label>
          <button type="button" onClick={() => void loadDatasets()} className={BTN_SECONDARY} title="Muat ulang daftar dataset">
            <RefreshCw className="h-4 w-4" aria-hidden />
          </button>
          {selectedId && (
            <button type="button" onClick={() => void removeDataset()} className={BTN_DANGER}>
              <Trash2 className="h-4 w-4" aria-hidden /> Hapus
            </button>
          )}
        </div>
      </div>

      {error && <ErrorBanner message={error} onClose={() => setError("")} />}

      {datasets.length === 0 && (
        <EmptyState icon={<Database className="h-8 w-8" aria-hidden />} title="Belum ada dataset di Data Lab">
          Unggah file CSV, TSV, TXT, atau Excel (.xlsx/.xlsm) hingga 100 MB. Setelah terunggah, kamu bisa melihat profil,
          membuat grafik otomatis, menjalankan Auto-ML, Olah Data, sandbox Python, dan laporan DOCX/PDF.
        </EmptyState>
      )}

      {selectedId && loadingDataset && !detail && (
        <div className={CARD}><Spinner label="Memuat profil dataset..." /></div>
      )}

      {detail && (
        <>
          <div className="max-w-full overflow-x-auto pb-0.5">
            <div className="inline-flex gap-1 rounded-2xl border border-white/[0.07] bg-white/[0.02] p-1">
              {SUBTABS.map((tab) => {
                const Icon = tab.Icon;
                const active = subtab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => changeSubtab(tab.id)}
                    aria-current={active ? "page" : undefined}
                    className={`inline-flex shrink-0 items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium transition ${
                      active
                        ? "bg-white/[0.085] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]"
                        : "text-slate-400 hover:bg-white/[0.04] hover:text-slate-100"
                    }`}
                  >
                    <Icon className={`h-3.5 w-3.5 ${active ? "text-cyan-300" : ""}`} aria-hidden /> {tab.label}
                  </button>
                );
              })}
            </div>
          </div>

          {subtab === "ringkasan" && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                <StatCard label="Baris" value={formatNumber(detail.rows)} />
                <StatCard label="Kolom" value={formatNumber(detail.cols)} />
                <StatCard label="Sel kosong" value={`${detail.profile.missing_pct}%`} hint={`${formatNumber(detail.profile.total_nulls)} sel`} />
                <StatCard label="Duplikat" value={formatNumber(detail.profile.duplicate_rows)} hint="baris identik" />
                <StatCard label="Memori" value={`${detail.profile.memory_mb} MB`} hint={detail.id} />
              </div>

              {detail.profile.quality_issues?.length > 0 && (
                <SectionCard title="Catatan kualitas data">
                  <ul className="space-y-1.5 text-sm text-amber-200">
                    {detail.profile.quality_issues.map((q, i) => (
                      <li key={i} className="flex gap-2"><span aria-hidden>•</span><span>{q}</span></li>
                    ))}
                  </ul>
                </SectionCard>
              )}

              <SectionCard title="Kolom dataset" subtitle="Tipe terdeteksi, nilai kosong, dan jumlah nilai unik">
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[560px] text-left text-xs">
                    <thead className="text-slate-400">
                      <tr className="border-b border-slate-800">
                        <th className="py-2 pr-3 font-medium">Nama kolom</th>
                        <th className="py-2 pr-3 font-medium">Jenis</th>
                        <th className="py-2 pr-3 font-medium">Tipe pandas</th>
                        <th className="py-2 pr-3 font-medium">Null</th>
                        <th className="py-2 pr-3 font-medium">Null %</th>
                        <th className="py-2 font-medium">Unik</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.profile.columns.map((c) => (
                        <tr key={c.name} className="border-b border-slate-800/60 text-slate-300">
                          <td className="py-2 pr-3 font-medium text-slate-100">{c.name}</td>
                          <td className="py-2 pr-3"><span className="rounded bg-slate-800 px-1.5 py-0.5">{c.kind}</span></td>
                          <td className="py-2 pr-3 font-mono text-[11px] text-slate-500">{c.dtype}</td>
                          <td className="py-2 pr-3">{c.nulls}</td>
                          <td className="py-2 pr-3">{c.null_pct}%</td>
                          <td className="py-2">{c.unique}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </SectionCard>

              <SectionCard title="Pratinjau data" subtitle="20 baris pertama">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="text-slate-400">
                      <tr className="border-b border-slate-800">
                        {detail.columns.map((c) => <th key={c} className="whitespace-nowrap py-2 pr-4 font-medium">{c}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {detail.preview.map((row, i) => (
                        <tr key={i} className="border-b border-slate-800/60 text-slate-300">
                          {detail.columns.map((c) => (
                            <td key={c} className="max-w-[260px] truncate py-1.5 pr-4" title={String(row[c] ?? "")}>{String(row[c] ?? "")}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </SectionCard>

              <details className={CARD}>
                <summary className="cursor-pointer text-sm font-semibold text-slate-200">Ringkasan teks dataset (konteks LLM)</summary>
                <pre className="mt-3 max-h-96 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-3 text-xs text-slate-400">{detail.summary}</pre>
              </details>
            </div>
          )}

          {subtab === "grafik" && (
            <SectionCard
              title="Grafik otomatis"
              subtitle="Dibuat dari profil data memakai tema grafik di Pengaturan"
              actions={
                <button type="button" onClick={() => void generateCharts(selectedId)} disabled={loadingCharts} className={BTN_SECONDARY}>
                  {loadingCharts ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <BarChart3 className="h-4 w-4" aria-hidden />}
                  Buat ulang grafik
                </button>
              }
            >
              {chartsError && <ErrorBanner message={chartsError} onClose={() => setChartsError("")} />}
              {loadingCharts && charts.length === 0 && <Spinner label="Membuat grafik dari data..." />}
              {!loadingCharts && charts.length === 0 && !chartsError && (
                <EmptyState title="Belum ada grafik">Dataset ini tidak memiliki pola yang bisa digambar otomatis, atau grafik belum dibuat.</EmptyState>
              )}
              <div className="grid gap-4 sm:grid-cols-2">
                {charts.map((chart, i) => (
                  <figure key={`${chart.path}-${i}`} className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={artifactUrl(chart.path)} alt={chart.title} className="w-full object-contain" />
                    <figcaption className="space-y-0.5 border-t border-slate-800 px-3 py-2">
                      <p className="text-sm font-medium text-slate-200">{chart.title}</p>
                      <p className="text-xs text-slate-500">{chart.caption}</p>
                    </figcaption>
                  </figure>
                ))}
              </div>
            </SectionCard>
          )}

          {subtab === "automl" && (
            <div className="space-y-4">
              <Notice>
                Tip: olah data dulu di tab <strong>Olah Data</strong> (analisis pola → pilih perbaikan → pratinjau) supaya Auto-ML memakai data yang lebih bersih.
              </Notice>
              <SectionCard
                title="Auto-ML"
                subtitle="Validasi ilmiah: CV/stratified/temporal dengan test set terkunci, jenis masalah eksplisit, diagnostik statistik, dan confidence interval"
              >
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <div>
                    <label className={LABEL} htmlFor="ml-target">Kolom target</label>
                    <select
                      id="ml-target"
                      value={mlTarget}
                      onChange={(e) => {
                        setMlTarget(e.target.value);
                        mlTaskTouched.current = false;
                        setMlTask("");
                      }}
                      className={INPUT}
                    >
                      {detail.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                    </select>
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-task">Jenis masalah (eksplisit)</label>
                    <select
                      id="ml-task"
                      value={mlTask || "auto"}
                      onChange={(e) => {
                        mlTaskTouched.current = true;
                        setMlTask(e.target.value);
                      }}
                      className={INPUT}
                    >
                      <option value="auto">Otomatis (pakai rekomendasi)</option>
                      {Object.entries(TASK_LABELS).map(([value, label]) => (
                        <option key={value} value={value}>{label}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-strategy">Strategi validasi</label>
                    <select
                      id="ml-strategy"
                      value={mlForecast ? "temporal" : mlStrategy}
                      onChange={(e) => setMlStrategy(e.target.value)}
                      disabled={mlForecast}
                      className={INPUT}
                    >
                      <option value="cv">Cross-validation (default)</option>
                      <option value="holdout">Holdout train/validasi/test</option>
                      <option value="temporal">Temporal rolling-origin</option>
                    </select>
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-test">Proporsi data uji</label>
                    <input
                      id="ml-test" type="number" min={0.05} max={0.5} step={0.05} value={mlTestSize}
                      onChange={(e) => setMlTestSize(Number(e.target.value) || 0.2)} className={INPUT}
                    />
                  </div>
                  {mlStrategy !== "holdout" && (
                    <div>
                      <label className={LABEL} htmlFor="ml-folds">Jumlah fold CV</label>
                      <input
                        id="ml-folds" type="number" min={2} max={20} step={1} value={mlFolds}
                        onChange={(e) => setMlFolds(Number(e.target.value) || 5)} className={INPUT}
                      />
                    </div>
                  )}
                  {mlStrategy !== "holdout" && !mlForecast && (
                    <div>
                      <label className={LABEL} htmlFor="ml-repeats">Repeat CV</label>
                      <input
                        id="ml-repeats" type="number" min={1} max={10} step={1} value={mlRepeats}
                        onChange={(e) => setMlRepeats(Number(e.target.value) || 1)} className={INPUT}
                      />
                    </div>
                  )}
                  {mlUsesTime && (
                    <div>
                      <label className={LABEL} htmlFor="ml-time">Kolom waktu</label>
                      <select
                        id="ml-time"
                        value={mlTimeColumn}
                        onChange={(e) => setMlTimeColumn(e.target.value)}
                        className={INPUT}
                      >
                        <option value="">Otomatis deteksi</option>
                        {detail.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select>
                    </div>
                  )}
                  {mlUsesTime && (
                    <div>
                      <label className={LABEL} htmlFor="ml-horizon">
                        {mlForecast ? "Horizon peramalan (langkah)" : "Horizon / purge gap (langkah)"}
                      </label>
                      <input
                        id="ml-horizon" type="number" min={1} max={100} step={1} value={mlHorizon}
                        onChange={(e) => setMlHorizon(Number(e.target.value) || 1)} className={INPUT}
                      />
                    </div>
                  )}
                  {mlTask === "ordinal_classification" && (
                    <div>
                      <label className={LABEL} htmlFor="ml-order">Urutan kelas (opsional)</label>
                      <input
                        id="ml-order" value={mlClassOrder} onChange={(e) => setMlClassOrder(e.target.value)}
                        placeholder="mis. rendah,sedang,tinggi (kosong = urut alami)" className={INPUT}
                      />
                    </div>
                  )}
                  <div>
                    <label className={LABEL} htmlFor="ml-algos">Algoritma (opsional)</label>
                    <input
                      id="ml-algos" value={mlAlgos} onChange={(e) => setMlAlgos(e.target.value)}
                      placeholder="pisahkan koma, kosongkan = default" className={INPUT}
                    />
                  </div>
                </div>
                {mlRecLoading && <p className="mt-3 text-xs text-slate-500">Menyusun rekomendasi jenis masalah...</p>}
                {mlRecError && <p className="mt-3 text-xs text-amber-300">{mlRecError}</p>}
                {mlRec && !mlRecLoading && (
                  <div className="mt-3 rounded-xl border border-cyan-500/20 bg-cyan-500/[0.06] p-3 text-xs leading-relaxed text-slate-300">
                    <p>
                      <span className="font-semibold text-cyan-200">
                        Rekomendasi sistem: {mlRec.recommended_label || taskLabel(mlRec.recommended)}
                      </span>
                      {" — "}{mlRec.reason}
                    </p>
                    {mlRec.alternatives && mlRec.alternatives.length > 0 && (
                      <p className="mt-1 text-slate-400">
                        Alternatif yang dapat dipilih manual:{" "}
                        {mlRec.alternatives.map((a) => `${a.label} (${a.reason})`).join(" · ")}
                      </p>
                    )}
                  </div>
                )}
                {mlForecast && (
                  <p className="mt-2 text-xs text-slate-500">
                    Peramalan time series selalu memakai rolling-origin temporal tanpa shuffle; purge gap mengikuti horizon agar target masa depan tidak bocor ke data latih.
                  </p>
                )}
                {mlUsesTime && !mlForecast && (
                  <p className="mt-2 text-xs text-slate-500">
                    Regresi dengan validasi temporal memakai nilai horizon sebagai purge gap agar target masa depan tidak bocor ke data latih. Untuk meramalkan nilai masa depan, pilih jenis masalah Peramalan Time Series.
                  </p>
                )}
                <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
                  <label className="flex items-center gap-2 text-xs text-slate-300">
                    <input type="checkbox" checked={mlUseAi} onChange={(e) => setMlUseAi(e.target.checked)} className="h-4 w-4 accent-cyan-500" />
                    Gunakan AI (9Router) untuk memilih algoritma
                  </label>
                  <button type="button" onClick={() => void runAutoml()} disabled={mlRunning} className={BTN_PRIMARY}>
                    {mlRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Brain className="h-4 w-4" aria-hidden />}
                    {mlRunning ? "Melatih model..." : "Latih Model"}
                  </button>
                </div>
                {mlError && (
                  <div className="mt-3">
                    <FriendlyError
                      error={mlErrorObj ?? mlError}
                      onClose={() => {
                        setMlError("");
                        setMlErrorObj(null);
                      }}
                      onAutoFix={(fixes) =>
                        void applyHealthFixes(fixes.map((f) => `${f.issue_id}:${f.fix_id}`))
                      }
                      fixing={applyingFixes}
                    />
                  </div>
                )}
              </SectionCard>

              {mlResult && (
                <>
                  <SectionCard
                    title="Hasil Auto-ML"
                    subtitle={`Target: ${mlResult.target} · ${mlResult.task_label || taskLabel(mlResult.task)}${ml?.created_at ? ` · ${formatDate(ml.created_at)}` : ""}`}
                  >
                    {(() => {
                      const info = ml?.reproducibility || mlResult.reproducibility;
                      if (!info) return null;
                      if (info.legacy) {
                        return (
                          <div className="mb-4">
                            <Notice>
                              {info.note || "Run Auto-ML ini adalah run lama tanpa manifest reproduksibilitas."} Latih ulang model untuk membuat manifest yang dapat diverifikasi dan di-replay.
                            </Notice>
                          </div>
                        );
                      }
                      return (
                        <div className="mb-4">
                          <Notice>
                            Manifest reproduksibilitas <strong>#{info.manifest_id}</strong> tersimpan
                            {info.manifest_sha256 ? ` (sha256 ${info.manifest_sha256.slice(0, 16)}…)` : ""}.
                            Buka tab <strong>Lineage &amp; Versi</strong> untuk memeriksa integritas artefak dan menjalankan replay metrik.
                          </Notice>
                        </div>
                      );
                    })()}
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                      <StatCard label="Model terbaik" value={<span className="text-base">{mlResult.best_model}</span>} />
                      <StatCard
                        label="CV (mean ± std)"
                        value={mlCvMean != null ? `${formatNumber(mlCvMean)}${mlCvStd != null ? ` ± ${formatNumber(mlCvStd)}` : ""}` : "-"}
                        hint={`${metricLabel(mlPrimaryKey)} · ${mlResult.validation?.strategy || mlResult.cv?.strategy || "CV"}`}
                      />
                      <StatCard
                        label={`Test ${metricLabel(mlPrimaryKey)}`}
                        value={mlTestValue != null ? formatNumber(mlTestValue) : "-"}
                        hint={mlCI && mlCI.lower != null && mlCI.upper != null
                          ? `CI ${Math.round((mlResult.uncertainty?.confidence_level || 0.95) * 100)}%: [${formatNumber(mlCI.lower)}, ${formatNumber(mlCI.upper)}]`
                          : "tanpa interval"}
                      />
                      {mlResult.task === "classification" && (
                        <>
                          <StatCard label="Akurasi" value={formatNumber(mlResult.best_metrics.accuracy)} />
                          <StatCard label="Presisi / Recall" value={`${formatNumber(mlResult.best_metrics.precision_macro, 3)} / ${formatNumber(mlResult.best_metrics.recall_macro, 3)}`} />
                        </>
                      )}
                      {mlResult.task === "ordinal_classification" && (
                        <>
                          <StatCard label="Akurasi" value={formatNumber(mlResult.best_metrics.accuracy)} />
                          <StatCard label="MAE ordinal" value={formatNumber(mlResult.best_metrics.mae)} />
                        </>
                      )}
                      {mlResult.task === "count_prediction" && (
                        <>
                          <StatCard label="MAE" value={formatNumber(mlResult.best_metrics.mae)} />
                          <StatCard label="R²" value={formatNumber(mlResult.best_metrics.r2)} />
                        </>
                      )}
                      {mlResult.task === "time_series_forecast" && (
                        <>
                          <StatCard label="R²" value={formatNumber(mlResult.best_metrics.r2)} />
                          <StatCard label="MAPE" value={mlResult.best_metrics.mape_pct != null ? `${formatNumber(mlResult.best_metrics.mape_pct, 2)}%` : "-"} />
                        </>
                      )}
                      {mlResult.task === "regression" && (
                        <>
                          <StatCard label="MAE" value={formatNumber(mlResult.best_metrics.mae)} />
                          <StatCard label="RMSE" value={formatNumber(mlResult.best_metrics.rmse)} />
                        </>
                      )}
                    </div>
                    <p className="mt-3 text-xs text-slate-500">
                      {mlResult.n_rows} baris valid · {mlResult.n_train} non-test / {mlResult.n_test} uji · {mlResult.n_features} fitur
                      {mlResult.validation && (
                        <>
                          {" "}· {mlResult.validation.strategy}
                          {mlResult.validation.cv_folds_used ? ` (${mlResult.validation.cv_folds_used} fold × ${mlResult.validation.cv_repeats || 1} repeat)` : ""}
                          {" "}· metrik seleksi {metricLabel(mlPrimaryKey)} · test terkunci
                        </>
                      )}
                    </p>
                    {mlResult.validation?.selection && (
                      <p className="mt-1 text-xs text-cyan-300/80">{mlResult.validation.selection}</p>
                    )}
                    {mlResult.model_card && (
                      <div className="mt-4 rounded-2xl border border-white/[0.07] bg-black/25 p-4">
                        <h4 className="mb-2 text-sm font-semibold tracking-tight text-slate-50">Model card</h4>
                        <Markdown content={mlResult.model_card.narrative} compact />
                        {mlResult.model_card.limitations?.length > 0 && (
                          <ul className="mt-2 space-y-1 text-xs text-slate-400">
                            {mlResult.model_card.limitations.map((l, i) => <li key={i}>• {l}</li>)}
                          </ul>
                        )}
                        <p className="mt-2 text-[11px] text-slate-500">
                          Reprodusibilitas: random_state {mlResult.model_card.reproducibility?.random_state}, test_size {mlResult.model_card.reproducibility?.test_size}
                          {mlResult.model_card.reproducibility?.validation_strategy
                            ? `, ${mlResult.model_card.reproducibility.validation_strategy} (${mlResult.model_card.reproducibility.cv_folds} fold × ${mlResult.model_card.reproducibility.cv_repeats} repeat)`
                            : ""}
                        </p>
                      </div>
                    )}
                    {mlResult.notes?.length > 0 && (
                      <div className="mt-3 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3.5 text-xs leading-relaxed text-slate-400">
                        <p className="mb-1 font-semibold text-slate-300">Catatan proses</p>
                        <ul className="space-y-1">{mlResult.notes.map((n, i) => <li key={i}>• {n}</li>)}</ul>
                      </div>
                    )}
                  </SectionCard>

                  <div className="grid gap-4 lg:grid-cols-2">
                    <SectionCard title="Perbandingan model" subtitle="Peringkat berdasarkan CV; test final hanya untuk model terpilih">
                      <div className="overflow-x-auto">
                        <table className="w-full min-w-[420px] text-left text-xs">
                          <thead className="text-slate-400">
                            <tr className="border-b border-slate-800">
                              <th className="py-2 pr-3 font-medium">Model</th>
                              <th className="py-2 pr-3 font-medium">CV {metricLabel(mlPrimaryKey)} (mean ± std)</th>
                              <th className="py-2 pr-3 font-medium">Test final</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(mlResult.models).map(([name, metrics]) => {
                              const cv = modelCvValue(metrics, mlPrimaryKey);
                              const testValue = num(metrics.test?.metrics?.[mlPrimaryKey]);
                              return (
                                <tr key={name} className={`border-b border-slate-800/60 ${name === mlResult.best_model ? "text-cyan-200" : "text-slate-300"}`}>
                                  <td className="py-2 pr-3 font-medium">{name}</td>
                                  <td className="py-2 pr-3">
                                    {cv.mean != null ? `${formatNumber(cv.mean)}${cv.std != null ? ` ± ${formatNumber(cv.std)}` : ""}` : "-"}
                                  </td>
                                  <td className="py-2 pr-3">{testValue != null ? formatNumber(testValue) : "-"}</td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </SectionCard>

                    <SectionCard title="Feature importance">
                      {mlResult.feature_importance?.length > 0 ? (
                        <div className="space-y-2">
                          {mlResult.feature_importance.slice(0, 10).map((f) => {
                            const max = Math.max(...mlResult.feature_importance.map((x) => Number(x.importance) || 0), 0.0001);
                            const pct = Math.max(2, Math.round((Number(f.importance) / max) * 100));
                            return (
                              <div key={f.feature}>
                                <div className="flex justify-between text-xs text-slate-300">
                                  <span className="truncate pr-2">{f.feature}</span>
                                  <span className="font-mono text-slate-400">{formatNumber(f.importance)}</span>
                                </div>
                                <div className="mt-1 h-1.5 rounded-full bg-slate-800">
                                  <div className="h-1.5 rounded-full bg-cyan-500" style={{ width: `${pct}%` }} />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="text-xs text-slate-500">Feature importance tidak tersedia untuk model ini.</p>
                      )}
                    </SectionCard>
                  </div>

                  <SectionCard
                    title="Diagnostik statistik & ketidakpastian"
                    subtitle="Distribusi, outlier, multikolinearitas, asumsi residual, kalibrasi, dan interval kepercayaan"
                  >
                    {mlWarnings.length > 0 ? (
                      <ul className="space-y-1.5 text-xs text-amber-200">
                        {mlWarnings.map((w, i) => <li key={i} className="flex gap-2"><span aria-hidden>•</span><span>{w}</span></li>)}
                      </ul>
                    ) : (
                      <p className="text-xs text-slate-500">Tidak ada peringatan diagnostik utama yang dilaporkan.</p>
                    )}
                    {mlHighlights.length > 0 && (
                      <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                        {mlHighlights.map((item) => (
                          <div key={item.label} className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                            <p className="text-[11px] uppercase tracking-wide text-slate-500">{item.label}</p>
                            <p className="mt-0.5 text-xs text-slate-200">{item.value}</p>
                          </div>
                        ))}
                      </div>
                    )}
                    {(mlResult.diagnostics?.model?.per_class?.length || 0) > 0 && (
                      <div className="mt-4 overflow-x-auto">
                        <p className="mb-2 text-xs font-semibold text-slate-300">Metrik per kelas (data uji)</p>
                        <table className="w-full min-w-[380px] text-left text-xs">
                          <thead className="text-slate-400">
                            <tr className="border-b border-slate-800">
                              <th className="py-2 pr-3 font-medium">Kelas</th>
                              <th className="py-2 pr-3 font-medium">Presisi</th>
                              <th className="py-2 pr-3 font-medium">Recall</th>
                              <th className="py-2 pr-3 font-medium">F1</th>
                              <th className="py-2 font-medium">Support</th>
                            </tr>
                          </thead>
                          <tbody>
                            {(mlResult.diagnostics?.model?.per_class || []).slice(0, 20).map((row) => (
                              <tr key={row.class} className="border-b border-slate-800/60 text-slate-300">
                                <td className="py-2 pr-3 font-medium text-slate-100">{row.class}</td>
                                <td className="py-2 pr-3">{formatNumber(row.precision)}</td>
                                <td className="py-2 pr-3">{formatNumber(row.recall)}</td>
                                <td className="py-2 pr-3">{formatNumber(row.f1)}</td>
                                <td className="py-2">{formatNumber(row.support)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    {mlResult.diagnostics?.model?.confusion_matrix?.labels?.length ? (
                      <div className="mt-4">
                        <p className="mb-2 text-xs font-semibold text-slate-300">Confusion matrix (data uji)</p>
                        <ConfusionMatrixTable
                          labels={mlResult.diagnostics.model.confusion_matrix.labels}
                          matrix={mlResult.diagnostics.model.confusion_matrix.matrix}
                        />
                      </div>
                    ) : null}
                    {mlResult.uncertainty?.note && (
                      <p className="mt-3 text-[11px] text-slate-500">{mlResult.uncertainty.note}</p>
                    )}
                  </SectionCard>

                  {mlResult.charts?.length > 0 && (
                    <SectionCard title="Grafik hasil model & diagnostik">
                      <div className="grid gap-4 sm:grid-cols-2">
                        {mlResult.charts.map((chart, i) => (
                          <figure key={`${chart.path}-${i}`} className="overflow-hidden rounded-xl border border-slate-800 bg-white">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={artifactUrl(chart.path)} alt={chart.title} className="w-full object-contain" />
                            <figcaption className="border-t border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                              <span className="font-semibold text-slate-800">{chart.title}.</span> {chart.caption}
                            </figcaption>
                          </figure>
                        ))}
                      </div>
                    </SectionCard>
                  )}

                  <SectionCard
                    title="Evaluasi Data Tambahan"
                    subtitle="Uji model terbaik pada data baru berlabel tanpa melatih ulang; tampilkan akurasi, recall, F1, confusion matrix, dan metrik lain"
                  >
                    <div className="grid gap-3 sm:grid-cols-[1fr_auto] sm:items-end">
                      <div>
                        <label className={LABEL} htmlFor="ml-eval-file">
                          File data tambahan (wajib memuat kolom target <span className="text-slate-200">{mlResult.target}</span>)
                        </label>
                        <div className="flex flex-wrap items-center gap-2">
                          <label className={`${BTN_SECONDARY} cursor-pointer`}>
                            <Upload className="h-4 w-4" aria-hidden /> Pilih File
                            <input
                              id="ml-eval-file"
                              type="file"
                              accept=".csv,.tsv,.txt,.xlsx,.xlsm"
                              className="hidden"
                              onChange={(e) => {
                                setEvalFile(e.target.files?.[0] || null);
                                setEvalError("");
                                setEvalResult(null);
                              }}
                            />
                          </label>
                          <span className="truncate text-xs text-slate-400">{evalFile ? evalFile.name : "Belum ada file dipilih"}</span>
                        </div>
                        <p className="mt-2 text-[11px] text-slate-500">
                          Model: {mlResult.best_model} · {mlResult.task_label || taskLabel(mlResult.task)} · target {mlResult.target}. Kolom fitur harus sama dengan data latih; kolom tambahan diabaikan.
                        </p>
                      </div>
                      <button type="button" onClick={() => void runEvaluateAdditional()} disabled={evalRunning || !evalFile} className={BTN_PRIMARY}>
                        {evalRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <BarChart3 className="h-4 w-4" aria-hidden />}
                        {evalRunning ? "Mengevaluasi..." : "Evaluasi Data Tambahan"}
                      </button>
                    </div>
                    {evalError && <div className="mt-3"><ErrorBanner message={evalError} onClose={() => setEvalError("")} /></div>}
                    {evalResult && (
                      <div className="mt-4 space-y-4">
                        <p className="text-xs text-slate-400">
                          {evalResult.n_rows_evaluated} baris dievaluasi dari {evalResult.n_rows_uploaded} baris diunggah
                          {evalResult.n_rows_dropped > 0 ? ` (${evalResult.n_rows_dropped} baris tanpa target valid/awal histori tidak dihitung)` : ""}
                          {" "}· model {evalResult.model} · {evalResult.task_label || taskLabel(evalResult.task)}
                        </p>
                        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                          {(evalResult.task === "classification" || evalResult.task === "ordinal_classification") && (
                            <StatCard label="Akurasi" value={formatNumber(evalResult.metrics.accuracy)} />
                          )}
                          {evalResult.task === "classification" && (
                            <>
                              <StatCard label="Recall (macro)" value={formatNumber(evalResult.metrics.recall_macro)} />
                              <StatCard label="Presisi (macro)" value={formatNumber(evalResult.metrics.precision_macro)} />
                              <StatCard label="F1-macro" value={formatNumber(evalResult.metrics.f1_macro)} />
                              <StatCard label="F1-weighted" value={formatNumber(evalResult.metrics.f1_weighted)} />
                            </>
                          )}
                          {evalResult.task === "ordinal_classification" && (
                            <>
                              <StatCard label="QWK" value={formatNumber(evalResult.metrics.qwk)} />
                              <StatCard label="MAE ordinal" value={formatNumber(evalResult.metrics.mae)} />
                              <StatCard label="Adjacent accuracy" value={formatNumber(evalResult.adjacent_accuracy)} />
                            </>
                          )}
                          {(evalResult.task === "regression" || evalResult.task === "time_series_forecast") && (
                            <>
                              <StatCard label="R²" value={formatNumber(evalResult.metrics.r2)} />
                              <StatCard label="RMSE" value={formatNumber(evalResult.metrics.rmse)} />
                              <StatCard label="MAE" value={formatNumber(evalResult.metrics.mae)} />
                              {evalResult.metrics.mape_pct != null && (
                                <StatCard label="MAPE" value={`${formatNumber(evalResult.metrics.mape_pct, 2)}%`} />
                              )}
                            </>
                          )}
                          {evalResult.task === "count_prediction" && (
                            <>
                              <StatCard label="RMSE" value={formatNumber(evalResult.metrics.rmse)} />
                              <StatCard label="MAE" value={formatNumber(evalResult.metrics.mae)} />
                              <StatCard label="R²" value={formatNumber(evalResult.metrics.r2)} />
                              <StatCard label="Poisson deviance" value={formatNumber(evalResult.metrics.poisson_deviance)} />
                            </>
                          )}
                        </div>
                        {evalResult.confusion_matrix?.labels?.length ? (
                          <div>
                            <p className="mb-2 text-xs font-semibold text-slate-300">Confusion matrix (data tambahan)</p>
                            <ConfusionMatrixTable
                              labels={evalResult.confusion_matrix.labels}
                              matrix={evalResult.confusion_matrix.matrix}
                            />
                          </div>
                        ) : null}
                        {(evalResult.per_class?.length || 0) > 0 && (
                          <div className="overflow-x-auto">
                            <p className="mb-2 text-xs font-semibold text-slate-300">Metrik per kelas (data tambahan)</p>
                            <table className="w-full min-w-[380px] text-left text-xs">
                              <thead className="text-slate-400">
                                <tr className="border-b border-slate-800">
                                  <th className="py-2 pr-3 font-medium">Kelas</th>
                                  <th className="py-2 pr-3 font-medium">Presisi</th>
                                  <th className="py-2 pr-3 font-medium">Recall</th>
                                  <th className="py-2 pr-3 font-medium">F1</th>
                                  <th className="py-2 font-medium">Support</th>
                                </tr>
                              </thead>
                              <tbody>
                                {(evalResult.per_class || []).slice(0, 20).map((row) => (
                                  <tr key={row.class} className="border-b border-slate-800/60 text-slate-300">
                                    <td className="py-2 pr-3 font-medium text-slate-100">{row.class}</td>
                                    <td className="py-2 pr-3">{formatNumber(row.precision)}</td>
                                    <td className="py-2 pr-3">{formatNumber(row.recall)}</td>
                                    <td className="py-2 pr-3">{formatNumber(row.f1)}</td>
                                    <td className="py-2">{formatNumber(row.support)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                        {evalResult.warnings && evalResult.warnings.length > 0 && (
                          <ul className="space-y-1 text-xs text-amber-200">
                            {evalResult.warnings.map((w, i) => <li key={i}>• {w}</li>)}
                          </ul>
                        )}
                        {evalResult.notes && evalResult.notes.length > 0 && (
                          <ul className="space-y-1 text-xs text-slate-400">
                            {evalResult.notes.map((n, i) => <li key={i}>• {n}</li>)}
                          </ul>
                        )}
                      </div>
                    )}
                  </SectionCard>
                </>
              )}
            </div>
          )}

          {subtab === "refinery" && (
            <div className="space-y-4">
              <SectionCard
                title="Langkah 1 · Temukan Pola"
                subtitle="Analisis otomatis saat dataset dipilih: keunikan tiap kolom, korelasi/pola antar kolom, dan masalah data"
              >
                {analysisLoading && <Spinner label="Menganalisis dataset..." />}
                {analysisError && <ErrorBanner message={analysisError} onClose={() => setAnalysisError("")} />}
                {analysis && (
                  <div className="space-y-4">
                    <p className="text-xs text-slate-400">{analysis.summary}</p>

                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Keunikan per kolom</h4>
                      <div className="mt-2 grid gap-2 sm:grid-cols-2">
                        {analysis.columns.map((col) => (
                          <div key={col.name} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-mono text-sm text-slate-100">{col.name}</span>
                              <span
                                className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                                  col.role === "waktu"
                                    ? "border-sky-400/25 bg-sky-400/10 text-sky-300"
                                    : col.role === "kandidat target/fitur"
                                      ? "border-emerald-400/25 bg-emerald-400/10 text-emerald-300"
                                      : col.role === "kolom konstan"
                                        ? "border-amber-400/25 bg-amber-400/10 text-amber-300"
                                        : "border-slate-500/30 bg-slate-500/10 text-slate-300"
                                }`}
                              >
                                {col.role}
                              </span>
                            </div>
                            <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{col.summary}</p>
                          </div>
                        ))}
                      </div>
                    </div>

                    {(analysis.correlations.length > 0 || analysis.patterns.length > 0) && (
                      <div>
                        <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Korelasi &amp; pola</h4>
                        <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-slate-300">
                          {analysis.correlations.map((c) => (
                            <li key={`${c.a}|${c.b}`}>• {c.note}</li>
                          ))}
                          {analysis.patterns.map((p, i) => (
                            <li key={`p-${i}`}>• {p}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {analysis.issues.length === 0 ? (
                      <p className="text-sm text-emerald-300">Tidak ada masalah data terdeteksi — data siap diolah.</p>
                    ) : (
                      <div>
                        <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                          Masalah data ({analysis.issues.length})
                        </h4>
                        <div className="mt-2 space-y-2">
                          {analysis.issues.map((issue) => (
                            <div key={issue.id} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3">
                              <div className="flex flex-wrap items-center gap-2">
                                <span
                                  className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                                    issue.severity === "error"
                                      ? "border-rose-400/25 bg-rose-400/10 text-rose-300"
                                      : issue.severity === "warning"
                                        ? "border-amber-400/25 bg-amber-400/10 text-amber-300"
                                        : "border-sky-400/25 bg-sky-400/10 text-sky-300"
                                  }`}
                                >
                                  {issue.title}
                                </span>
                                {issue.columns.length > 0 && (
                                  <span className="text-[11px] text-slate-500">Kolom: {issue.columns.join(", ")}</span>
                                )}
                              </div>
                              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{issue.problem}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </SectionCard>

              <SectionCard
                title="Langkah 2 · Pilihanmu"
                subtitle="Tidak ada yang diubah tanpa persetujuanmu — pilih perbaikan + target, pratinjau dulu sebelum menjalankan"
              >
                <div className="grid gap-3 sm:grid-cols-[1fr_auto] sm:items-end">
                  <div>
                    <label className={LABEL} htmlFor="ref-target">Target analisis</label>
                    <select id="ref-target" value={refTarget} onChange={(e) => setRefTarget(e.target.value)} className={INPUT}>
                      <option value="">Deteksi otomatis oleh sistem</option>
                      {detail.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                    </select>
                    {analysis?.suggested_target && (
                      <p className="mt-1 text-[11px] text-slate-500">
                        Rekomendasi sistem: <span className="font-mono text-slate-300">{analysis.suggested_target}</span>
                      </p>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => void runPreview()}
                      disabled={previewLoading || selectedFixes.size === 0}
                      className={BTN_SECONDARY}
                    >
                      {previewLoading ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : null}
                      {previewLoading ? "Membuat pratinjau..." : "Pratinjau perubahan"}
                    </button>
                    <button type="button" onClick={() => void runRefinery()} disabled={refRunning} className={BTN_PRIMARY}>
                      {refRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <FlaskConical className="h-4 w-4" aria-hidden />}
                      {refRunning ? "Mengolah data..." : "Jalankan Olah Data"}
                    </button>
                  </div>
                </div>

                {analysis && analysis.issues.some((i) => i.fixes.length > 0) && (
                  <div className="mt-3 space-y-2">
                    <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">Perbaikan yang diterapkan</p>
                    {analysis.issues.filter((i) => i.fixes.length > 0).map((issue) => (
                      <div key={issue.id} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3">
                        <p className="text-xs font-medium text-slate-200">{issue.title}</p>
                        <div className="mt-2 space-y-1.5">
                          {issue.fixes.map((fix) => (
                            <label key={fix.id} className="flex cursor-pointer items-start gap-2 text-xs text-slate-300">
                              <input
                                type="checkbox"
                                checked={selectedFixes.has(`${issue.id}:${fix.id}`)}
                                onChange={() => toggleFix(`${issue.id}:${fix.id}`)}
                                className="mt-0.5 h-3.5 w-3.5 accent-cyan-400"
                              />
                              <span>
                                <span className="font-medium text-slate-100">{fix.label}</span>
                                {" — "}{fix.description}
                              </span>
                            </label>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                <label className="mt-3 flex items-center gap-2 text-xs text-slate-300">
                  <input type="checkbox" checked={refUseAi} onChange={(e) => setRefUseAi(e.target.checked)} className="h-4 w-4 accent-cyan-500" />
                  Buat insight naratif dengan AI (9Router) — komputasi tetap deterministik
                </label>

                {previewError && <div className="mt-3"><ErrorBanner message={previewError} onClose={() => setPreviewError("")} /></div>}
                {preview && (
                  <div className="mt-3 rounded-xl border border-cyan-400/20 bg-cyan-400/[0.04] p-3">
                    <p className="text-xs font-semibold text-slate-100">
                      Pratinjau perubahan (belum disimpan)
                    </p>
                    <p className="mt-1 text-xs text-slate-400">
                      Baris {formatNumber(preview.before.rows)} → {formatNumber(preview.after.rows)} ·
                      Kolom {formatNumber(preview.before.cols)} → {formatNumber(preview.after.cols)}
                    </p>
                    <ul className="mt-2 space-y-1 text-xs leading-relaxed text-slate-300">
                      {preview.changes.map((c, i) => <li key={i}>• {c}</li>)}
                    </ul>
                    {preview.sample.length > 0 && (
                      <div className="mt-2 overflow-x-auto rounded-lg border border-white/[0.06]">
                        <table className="w-full text-left text-[11px] text-slate-300">
                          <thead className="bg-white/[0.03] text-slate-400">
                            <tr>
                              {Object.keys(preview.sample[0]).map((k) => (
                                <th key={k} className="whitespace-nowrap px-2 py-1.5 font-medium">{k}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {preview.sample.map((row, i) => (
                              <tr key={i} className="border-t border-white/[0.04]">
                                {Object.keys(preview.sample[0]).map((k) => (
                                  <td key={k} className="whitespace-nowrap px-2 py-1.5">{String(row[k] ?? "—")}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}

                {fixNotice && <div className="mt-3"><Notice>Perbaikan diterapkan: {fixNotice}</Notice></div>}
                {refError && <div className="mt-3"><ErrorBanner message={refError} onClose={() => setRefError("")} /></div>}
              </SectionCard>

              {refResult && (
                <>
                  <SectionCard
                    title="Hasil Olah Data"
                    subtitle={`Target: ${refResult.target} · ${refResult.target_reason || refResult.target_source}`}
                  >
                    {(() => {
                      const info = refinery?.reproducibility || refResult.reproducibility;
                      if (!info) return null;
                      if (info.legacy) {
                        return (
                          <div className="mb-4">
                            <Notice>
                              {info.note || "Run Olah Data ini adalah run lama tanpa manifest reproduksibilitas."} Jalankan ulang Olah Data untuk membuat manifest yang dapat diverifikasi dan di-replay.
                            </Notice>
                          </div>
                        );
                      }
                      return (
                        <div className="mb-4">
                          <Notice>
                            Manifest reproduksibilitas <strong>#{info.manifest_id}</strong> tersimpan
                            {info.manifest_sha256 ? ` (sha256 ${info.manifest_sha256.slice(0, 16)}…)` : ""}.
                            {refResult.dataset_version ? ` Hasil Olah Data terdaftar sebagai versi dataset v${refResult.dataset_version.version_number}.` : ""}
                            {" "}Buka tab <strong>Lineage &amp; Versi</strong> untuk verifikasi dan replay.
                          </Notice>
                        </div>
                      );
                    })()}
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                      <StatCard label="Baris awal" value={formatNumber(refResult.cleaning.rows_original)} />
                      <StatCard label="Duplikat dihapus" value={formatNumber(refResult.cleaning.duplicates_removed)} />
                      <StatCard label="Baris setelah bersih" value={formatNumber(refResult.cleaning.rows_after)} />
                      <StatCard label="Kolom setelah bersih" value={formatNumber(refResult.cleaning.cols_after)} />
                    </div>
                    <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                      {refResult.cleaned_csv && (
                        <a href={artifactUrl(refResult.cleaned_csv)} target="_blank" rel="noreferrer" className="text-cyan-300 underline">
                          Unduh CSV bersih
                        </a>
                      )}
                      {typeof refResult.cleaning.missing_cells === "number" && <span>· Sel kosong sebelum: {refResult.cleaning.missing_cells}</span>}
                      {typeof refResult.cleaning.missing_cells_after === "number" && <span>· Sesudah: {refResult.cleaning.missing_cells_after}</span>}
                      {Array.isArray(refResult.cleaning.derived_features) && refResult.cleaning.derived_features.length > 0 && (
                        <span>· Fitur turunan: {(refResult.cleaning.derived_features as unknown as string[]).join(", ")}</span>
                      )}
                    </div>
                    {refResult.notes?.length > 0 && (
                      <div className="mt-3 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3.5 text-xs leading-relaxed text-slate-400">
                        <p className="mb-1 font-semibold text-slate-300">Catatan proses</p>
                        <ul className="space-y-1">{refResult.notes.map((n, i) => <li key={i}>• {n}</li>)}</ul>
                      </div>
                    )}
                    <div className="mt-4 flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          if (refResult.target) setMlTarget(refResult.target);
                          changeSubtab("automl");
                        }}
                        className={BTN_SECONDARY}
                      >
                        Lanjut ke Auto-ML →
                      </button>
                      <span className="self-center text-[11px] text-slate-500">
                        Target otomatis terisi di form Auto-ML.
                      </span>
                    </div>
                  </SectionCard>

                  {refResult.importance?.ok && (
                    <SectionCard title="Feature importance Olah Data" subtitle={`Target: ${refResult.importance.target || refResult.target} (${refResult.importance.task || "-"})`}>
                      <div className="grid gap-4 lg:grid-cols-[1fr_1fr]">
                        <div className="space-y-2">
                          {refResult.importance.features.slice(0, 10).map((f) => {
                            const max = Math.max(...refResult.importance.features.map((x) => Number(x.importance) || 0), 0.0001);
                            const pct = Math.max(2, Math.round((Number(f.importance) / max) * 100));
                            return (
                              <div key={f.feature}>
                                <div className="flex justify-between text-xs text-slate-300">
                                  <span className="truncate pr-2">{f.feature}{f.group ? <span className="text-slate-500"> · {f.group}</span> : null}</span>
                                  <span className="font-mono text-slate-400">{formatNumber(f.importance)}</span>
                                </div>
                                <div className="mt-1 h-1.5 rounded-full bg-slate-800">
                                  <div className="h-1.5 rounded-full bg-emerald-500" style={{ width: `${pct}%` }} />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                        {refResult.importance.chart && (
                          <figure className="overflow-hidden rounded-xl border border-slate-800 bg-white">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={artifactUrl(refResult.importance.chart)} alt="Feature importance" className="w-full object-contain" />
                          </figure>
                        )}
                      </div>
                    </SectionCard>
                  )}
                  {!refResult.importance?.ok && (
                    <Notice>Feature importance dilewati: {refResult.importance?.error || "tidak tersedia"}.</Notice>
                  )}

                  {refResult.tokenization?.length > 0 && (
                    <SectionCard title="Analisis teks (tokenisasi & TF-IDF)">
                      <div className="space-y-4">
                        {refResult.tokenization.map((tok) => (
                          <div key={tok.column} className="rounded-2xl border border-white/[0.07] bg-black/25 p-4">
                            <p className="text-sm font-semibold text-slate-100">Kolom: {tok.column}</p>
                            <p className="mt-0.5 text-xs text-slate-500">
                              {tok.n_docs} dokumen · {tok.total_tokens} token · kosakata {tok.vocab_size}
                            </p>
                            <div className="mt-3 flex flex-wrap gap-1.5">
                              {tok.top_tokens.slice(0, 12).map((t) => (
                                <span key={t.token} className="rounded-full border border-slate-700 bg-slate-900 px-2.5 py-0.5 text-xs text-slate-300">
                                  {t.token} <span className="text-slate-500">×{t.count}</span>
                                </span>
                              ))}
                            </div>
                            {tok.chart && (
                              <figure className="mt-3 overflow-hidden rounded-xl border border-slate-800 bg-white">
                                {/* eslint-disable-next-line @next/next/no-img-element */}
                                <img src={artifactUrl(tok.chart)} alt={`Token teratas ${tok.column}`} className="w-full object-contain" />
                              </figure>
                            )}
                          </div>
                        ))}
                      </div>
                    </SectionCard>
                  )}

                  {(refResult.insight?.content || refResult.insight?.error) && (
                    <SectionCard title="Insight naratif" subtitle={refResult.insight.error ? undefined : `Model: ${refResult.insight.model}`}>
                      {refResult.insight.content ? (
                        <Markdown content={refResult.insight.content} />
                      ) : (
                        <Notice>Insight AI tidak tersedia: {refResult.insight.error}. Hasil komputasi di atas tetap valid dan dapat dipakai membuat laporan.</Notice>
                      )}
                    </SectionCard>
                  )}
                </>
              )}
            </div>
          )}

          {subtab === "sandbox" && (
            <SectionCard title="Sandbox Python" subtitle="Jalankan kode analisis dalam sandbox bubblewrap tanpa jaringan; variabel df sudah tersedia">
              <textarea
                value={code}
                onChange={(e) => setCode(e.target.value)}
                rows={10}
                spellCheck={false}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-slate-200 outline-none focus:border-cyan-500"
              />
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-slate-500">Gunakan print() untuk menampilkan hasil. Grafik yang disimpan ke folder artifacts akan ditampilkan.</p>
                <button type="button" onClick={() => void runSandbox()} disabled={sandboxRunning || !code.trim()} className={BTN_PRIMARY}>
                  {sandboxRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Play className="h-4 w-4" aria-hidden />}
                  {sandboxRunning ? "Menjalankan..." : "Jalankan Kode"}
                </button>
              </div>
              {sandboxError && <div className="mt-3"><ErrorBanner message={sandboxError} onClose={() => setSandboxError("")} /></div>}
              {sandboxOut && (
                <div className="mt-4 space-y-3">
                  <div className={`rounded-xl border p-3 text-xs ${sandboxOut.ok ? "border-emerald-500/30 bg-emerald-500/5" : "border-rose-500/30 bg-rose-500/5"}`}>
                    <p className={`mb-2 font-semibold ${sandboxOut.ok ? "text-emerald-300" : "text-rose-300"}`}>
                      {sandboxOut.ok ? "Berhasil" : "Gagal"} · {sandboxOut.elapsed.toFixed(2)} detik
                    </p>
                    {sandboxOut.stdout && <pre className="max-h-80 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-3 font-mono text-slate-300">{sandboxOut.stdout}</pre>}
                    {sandboxOut.error && <pre className="mt-2 max-h-60 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-3 font-mono text-rose-300">{sandboxOut.error}</pre>}
                  </div>
                  {sandboxOut.figures?.length > 0 && (
                    <div className="grid gap-3 sm:grid-cols-2">
                      {sandboxOut.figures.map((fig, i) => (
                        // eslint-disable-next-line @next/next/no-img-element
                        <img key={i} src={artifactUrl(fig)} alt={`Grafik sandbox ${i + 1}`} className="w-full rounded-xl border border-slate-800 bg-white object-contain" />
                      ))}
                    </div>
                  )}
                </div>
              )}
            </SectionCard>
          )}

          {subtab === "laporan" && (
            <div className="space-y-4">
              <SectionCard
                title="Buat laporan ilmiah"
                subtitle="Menghasilkan DOCX dan PDF terverifikasi; grafik dari Auto-ML/Olah Data dilampirkan otomatis"
                actions={
                  <button type="button" onClick={fillDraft} className={BTN_SECONDARY}>
                    <Sparkles className="h-4 w-4" aria-hidden /> Isi draf otomatis
                  </button>
                }
              >
                <div className="space-y-3">
                  <div>
                    <label className={LABEL} htmlFor="report-title">Judul laporan</label>
                    <input id="report-title" value={reportTitle} onChange={(e) => setReportTitle(e.target.value)} className={INPUT} />
                  </div>
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <label className={LABEL} htmlFor="report-md">Isi laporan (Markdown)</label>
                      <div className="mb-1 inline-flex rounded-lg border border-white/[0.07] bg-white/[0.02] p-0.5 text-[11px]">
                        {(["tulis", "pratinjau"] as const).map((mode) => (
                          <button
                            key={mode}
                            type="button"
                            onClick={() => setReportView(mode)}
                            aria-pressed={reportView === mode}
                            className={`rounded-md px-2.5 py-1 font-medium capitalize transition ${
                              reportView === mode ? "bg-white/[0.09] text-white" : "text-slate-400 hover:text-slate-200"
                            }`}
                          >
                            {mode === "tulis" ? "Tulis" : "Pratinjau"}
                          </button>
                        ))}
                      </div>
                    </div>
                    {reportView === "tulis" ? (
                      <textarea
                        id="report-md"
                        value={reportMd}
                        onChange={(e) => setReportMd(e.target.value)}
                        rows={14}
                        placeholder="Tulis laporan dalam Markdown, atau klik 'Isi draf otomatis' untuk membuat draf dari hasil profil, Auto-ML, dan Olah Data."
                        className="field font-mono text-xs leading-relaxed"
                      />
                    ) : (
                      <div className="min-h-[280px] rounded-xl border border-white/[0.07] bg-black/25 p-4 sm:p-5">
                        {reportMd.trim() ? (
                          <Markdown content={reportMd} />
                        ) : (
                          <p className="text-xs text-slate-500">Belum ada isi laporan. Tulis di mode Tulis atau klik &quot;Isi draf otomatis&quot;.</p>
                        )}
                      </div>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <p className="max-w-xl text-xs text-slate-500">
                      Verifikasi angka mencocokkan bilangan di laporan dengan bukti profil, Auto-ML, dan Olah Data. Klaim diperiksa
                      terhadap sitasi jurnal dan bukti tersimpan; klaim tanpa bukti atau sitasi tak dikenal ditandai.
                    </p>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => void checkReportClaims()}
                        disabled={reportCheckLoading || reportMd.trim().length < 10}
                        className={BTN_SECONDARY}
                      >
                        {reportCheckLoading ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <ShieldCheck className="h-4 w-4" aria-hidden />}
                        {reportCheckLoading ? "Memeriksa..." : "Periksa Klaim & Sitasi"}
                      </button>
                      <button type="button" onClick={() => void submitReport()} disabled={reportRunning || reportMd.trim().length < 40} className={BTN_PRIMARY}>
                        {reportRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <FileText className="h-4 w-4" aria-hidden />}
                        {reportRunning ? "Menyusun laporan..." : "Buat Laporan (DOCX + PDF)"}
                      </button>
                    </div>
                  </div>
                  {reportCheckError && <ErrorBanner message={reportCheckError} onClose={() => setReportCheckError("")} />}
                  {reportCheck && (
                    <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
                      <p className="mb-2 text-xs font-semibold text-slate-300">Pratinjau verifikasi klaim &amp; sitasi</p>
                      <VerificationBadge verification={reportCheck} />
                    </div>
                  )}
                  {reportError && <ErrorBanner message={reportError} onClose={() => setReportError("")} />}
                </div>
              </SectionCard>

              {createdReport && (
                <SectionCard title="Laporan berhasil dibuat">
                  <ReportCard key={createdReport.id} report={createdReport} defaultOpen onDeleted={(id) => { setReports((prev) => prev.filter((r) => r.id !== id)); if (createdReport.id === id) setCreatedReport(null); }} />
                </SectionCard>
              )}

              <SectionCard title="Riwayat laporan dataset ini" subtitle={`${reports.length} laporan tersimpan`}>
                {reports.length === 0 ? (
                  <EmptyState icon={<FileText className="h-6 w-6" aria-hidden />} title="Belum ada laporan untuk dataset ini" />
                ) : (
                  <div className="space-y-3">
                    {reports.map((r) => (
                      <ReportCard key={r.id} report={r} onDeleted={(id) => setReports((prev) => prev.filter((x) => x.id !== id))} />
                    ))}
                  </div>
                )}
              </SectionCard>
            </div>
          )}

          {subtab === "lineage" && (
            <LineagePanel
              datasetId={selectedId}
              refreshKey={lineageRefresh}
              onRestored={() => void refreshDatasetDetail()}
            />
          )}
        </>
      )}
    </div>
  );
}
