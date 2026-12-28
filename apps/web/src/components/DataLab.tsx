"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  BarChart3, Brain, Code2, Database, Eye, FileText, FlaskConical, Play, RefreshCw, Sparkles, Trash2, Upload,
} from "lucide-react";
import Markdown from "./Markdown";
import ReportCard from "./ReportCard";
import { EmptyState, ErrorBanner, Notice, SectionCard, Spinner, StatCard } from "./ui";
import {
  api, artifactUrl, BTN_DANGER, BTN_PRIMARY, BTN_SECONDARY, CARD, formatDate, formatNumber, INPUT, LABEL, postJson,
  type ChartItem, type DatasetDetail, type DatasetItem, type LatestML, type LatestRefinery, type MLResult,
  type RefineryResult, type ReportItem, type SandboxOutput,
} from "@/lib/api";

type SubTab = "ringkasan" | "grafik" | "automl" | "refinery" | "sandbox" | "laporan";

const SUBTABS = [
  { id: "ringkasan", label: "Ringkasan", Icon: Eye },
  { id: "grafik", label: "Grafik", Icon: BarChart3 },
  { id: "automl", label: "Auto-ML", Icon: Brain },
  { id: "refinery", label: "Olah Data", Icon: FlaskConical },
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
    const primary = ml.task === "classification"
      ? (typeof ml.best_metrics.accuracy === "number" ? `akurasi ${round(ml.best_metrics.accuracy, 3)}` : "")
      : (typeof ml.best_metrics.r2 === "number" ? `R² ${round(ml.best_metrics.r2, 3)}` : "");
    findings.push(
      `Model terbaik **${ml.best_model}** untuk memprediksi **${ml.target}** memperoleh ${primary || "metrik pada tabel model"}` +
      (typeof ml.best_metrics.f1_macro === "number" ? ` dan F1-macro ${round(ml.best_metrics.f1_macro, 3)}` : "") +
      (typeof ml.best_metrics.rmse === "number" ? ` dengan RMSE ${round(ml.best_metrics.rmse, 3)}` : "") + ".",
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
    lines.push(
      `Auto-ML melatih model pada ${ml.n_train} baris data latih dan menguji pada ${ml.n_test} baris data uji menggunakan ${ml.n_features} fitur. ` +
      `Pemilihan algoritma dilakukan secara ${ml.algorithm_choice?.source === "ai" ? "oleh AI" : "deterministik oleh sistem"} dengan seed 42.`,
    );
    lines.push("");
    const ranking = Object.entries(ml.models || {}).slice(0, 6);
    if (ranking.length) {
      lines.push("| Model | Metrik utama |");
      lines.push("| --- | --- |");
      for (const [name, metrics] of ranking) {
        const key = ml.task === "classification" ? "accuracy" : "r2";
        const value = metrics[key];
        lines.push(`| ${name} | ${typeof value === "number" ? round(value, 3) : "-"} |`);
      }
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
    `Auto-ML dengan pembagian data uji ${ml ? ml.test_size : 0.2}, Olah Data (pembersihan, tokenisasi/TF-IDF, feature importance), ` +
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
  const [mlTask, setMlTask] = useState("auto");
  const [mlTestSize, setMlTestSize] = useState(0.2);
  const [mlUseAi, setMlUseAi] = useState(false);
  const [mlAlgos, setMlAlgos] = useState("");
  const [mlRunning, setMlRunning] = useState(false);
  const [mlError, setMlError] = useState("");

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
  const [createdReport, setCreatedReport] = useState<ReportItem | null>(null);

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
    setRefinery(null);
    setReports([]);
    setRefTarget("");
    setCreatedReport(null);
    setReportMd("");
    setSandboxOut(null);
    setSandboxError("");
    setMlError("");
    setRefError("");
    setReportError("");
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

  const runAutoml = async () => {
    if (!selectedId || !detail) return;
    if (!mlTarget) {
      setMlError("Pilih kolom target terlebih dahulu.");
      return;
    }
    setMlRunning(true);
    setMlError("");
    try {
      const algorithms = mlAlgos.trim() ? mlAlgos.split(",").map((s) => s.trim()).filter(Boolean) : undefined;
      const result = await postJson<MLResult>(`/datasets/${selectedId}/automl`, {
        target: mlTarget, task: mlTask, test_size: mlTestSize, random_state: 42, use_ai: mlUseAi, algorithms,
      });
      setMl({ result, target: result.target, task: result.task, run_id: result.run_id_db, created_at: new Date().toISOString() });
      if (chartsForRef.current === selectedId) chartsForRef.current = "";
    } catch (e) {
      setMlError(e instanceof Error ? e.message : "Auto-ML gagal");
    } finally {
      setMlRunning(false);
    }
  };

  const runRefinery = async () => {
    if (!selectedId) return;
    setRefRunning(true);
    setRefError("");
    try {
      const result = await postJson<RefineryResult>(`/datasets/${selectedId}/refinery`, {
        target: refTarget || undefined, use_ai: refUseAi,
      });
      setRefinery({ result, target: result.target, run_id: result.run_id_db, created_at: new Date().toISOString() });
      if (chartsForRef.current === selectedId) chartsForRef.current = "";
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
              <SectionCard title="Auto-ML" subtitle="Latih dan bandingkan model klasifikasi/regresi dengan metrik dan model card">
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <div>
                    <label className={LABEL} htmlFor="ml-target">Kolom target</label>
                    <select id="ml-target" value={mlTarget} onChange={(e) => setMlTarget(e.target.value)} className={INPUT}>
                      {detail.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                    </select>
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-task">Jenis tugas</label>
                    <select id="ml-task" value={mlTask} onChange={(e) => setMlTask(e.target.value)} className={INPUT}>
                      <option value="auto">Otomatis deteksi</option>
                      <option value="classification">Klasifikasi</option>
                      <option value="regression">Regresi</option>
                    </select>
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-test">Proporsi data uji</label>
                    <input
                      id="ml-test" type="number" min={0.05} max={0.5} step={0.05} value={mlTestSize}
                      onChange={(e) => setMlTestSize(Number(e.target.value) || 0.2)} className={INPUT}
                    />
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-algos">Algoritma (opsional)</label>
                    <input
                      id="ml-algos" value={mlAlgos} onChange={(e) => setMlAlgos(e.target.value)}
                      placeholder="pisahkan koma, kosongkan = default" className={INPUT}
                    />
                  </div>
                </div>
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
                {mlError && <div className="mt-3"><ErrorBanner message={mlError} onClose={() => setMlError("")} /></div>}
              </SectionCard>

              {mlResult && (
                <>
                  <SectionCard
                    title="Hasil Auto-ML"
                    subtitle={`Target: ${mlResult.target} · ${mlResult.task === "classification" ? "Klasifikasi" : "Regresi"}${ml?.created_at ? ` · ${formatDate(ml.created_at)}` : ""}`}
                  >
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                      <StatCard label="Model terbaik" value={<span className="text-base">{mlResult.best_model}</span>} />
                      {mlResult.task === "classification" ? (
                        <>
                          <StatCard label="Akurasi" value={formatNumber(mlResult.best_metrics.accuracy)} />
                          <StatCard label="F1-macro" value={formatNumber(mlResult.best_metrics.f1_macro)} />
                          <StatCard label="Presisi / Recall" value={`${formatNumber(mlResult.best_metrics.precision_macro, 3)} / ${formatNumber(mlResult.best_metrics.recall_macro, 3)}`} />
                        </>
                      ) : (
                        <>
                          <StatCard label="R²" value={formatNumber(mlResult.best_metrics.r2)} />
                          <StatCard label="RMSE" value={formatNumber(mlResult.best_metrics.rmse)} />
                          <StatCard label="MAE" value={formatNumber(mlResult.best_metrics.mae)} />
                        </>
                      )}
                    </div>
                    <p className="mt-3 text-xs text-slate-500">
                      {mlResult.n_rows} baris valid · {mlResult.n_train} latih / {mlResult.n_test} uji · {mlResult.n_features} fitur
                    </p>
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
                    <SectionCard title="Perbandingan model">
                      <div className="overflow-x-auto">
                        <table className="w-full min-w-[420px] text-left text-xs">
                          <thead className="text-slate-400">
                            <tr className="border-b border-slate-800">
                              <th className="py-2 pr-3 font-medium">Model</th>
                              {mlResult.task === "classification" ? (
                                <>
                                  <th className="py-2 pr-3 font-medium">Akurasi</th>
                                  <th className="py-2 pr-3 font-medium">F1-macro</th>
                                </>
                              ) : (
                                <>
                                  <th className="py-2 pr-3 font-medium">R²</th>
                                  <th className="py-2 pr-3 font-medium">RMSE</th>
                                </>
                              )}
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(mlResult.models).map(([name, metrics]) => (
                              <tr key={name} className={`border-b border-slate-800/60 ${name === mlResult.best_model ? "text-cyan-200" : "text-slate-300"}`}>
                                <td className="py-2 pr-3 font-medium">{name}</td>
                                {mlResult.task === "classification" ? (
                                  <>
                                    <td className="py-2 pr-3">{formatNumber(metrics.accuracy)}</td>
                                    <td className="py-2 pr-3">{formatNumber(metrics.f1_macro)}</td>
                                  </>
                                ) : (
                                  <>
                                    <td className="py-2 pr-3">{formatNumber(metrics.r2)}</td>
                                    <td className="py-2 pr-3">{formatNumber(metrics.rmse)}</td>
                                  </>
                                )}
                              </tr>
                            ))}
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

                  {mlResult.charts?.length > 0 && (
                    <SectionCard title="Grafik hasil model">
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
                </>
              )}
            </div>
          )}

          {subtab === "refinery" && (
            <div className="space-y-4">
              <SectionCard title="Olah Data (Refinery)" subtitle="Pembersihan otomatis, tokenisasi/TF-IDF kolom teks, feature importance, dan insight">
                <div className="grid gap-3 sm:grid-cols-[1fr_auto] sm:items-end">
                  <div>
                    <label className={LABEL} htmlFor="ref-target">Target analisis (opsional)</label>
                    <select id="ref-target" value={refTarget} onChange={(e) => setRefTarget(e.target.value)} className={INPUT}>
                      <option value="">Deteksi otomatis oleh sistem</option>
                      {detail.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                    </select>
                  </div>
                  <button type="button" onClick={() => void runRefinery()} disabled={refRunning} className={BTN_PRIMARY}>
                    {refRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <FlaskConical className="h-4 w-4" aria-hidden />}
                    {refRunning ? "Mengolah data..." : "Jalankan Olah Data"}
                  </button>
                </div>
                <label className="mt-3 flex items-center gap-2 text-xs text-slate-300">
                  <input type="checkbox" checked={refUseAi} onChange={(e) => setRefUseAi(e.target.checked)} className="h-4 w-4 accent-cyan-500" />
                  Buat insight naratif dengan AI (9Router) — komputasi tetap deterministik
                </label>
                {refError && <div className="mt-3"><ErrorBanner message={refError} onClose={() => setRefError("")} /></div>}
              </SectionCard>

              {refResult && (
                <>
                  <SectionCard
                    title="Hasil Olah Data"
                    subtitle={`Target: ${refResult.target} · ${refResult.target_reason || refResult.target_source}`}
                  >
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
                    <p className="text-xs text-slate-500">
                      Verifikasi angka mencocokkan bilangan di laporan dengan bukti profil, Auto-ML, dan Olah Data. Klaim di luar bukti ditandai.
                    </p>
                    <button type="button" onClick={() => void submitReport()} disabled={reportRunning || reportMd.trim().length < 40} className={BTN_PRIMARY}>
                      {reportRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <FileText className="h-4 w-4" aria-hidden />}
                      {reportRunning ? "Menyusun laporan..." : "Buat Laporan (DOCX + PDF)"}
                    </button>
                  </div>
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
        </>
      )}
    </div>
  );
}
