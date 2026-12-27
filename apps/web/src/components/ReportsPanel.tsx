"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { FileText, RefreshCw } from "lucide-react";
import ReportCard from "./ReportCard";
import { EmptyState, ErrorBanner, Spinner } from "./ui";
import { api, BTN_SECONDARY, CARD, INPUT } from "@/lib/api";
import type { ReportItem } from "@/lib/api";

export default function ReportsPanel() {
  const [reports, setReports] = useState<ReportItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api<{ reports: ReportItem[] }>("/reports");
      setReports(res.reports);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat daftar laporan");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const datasetNames = useMemo(() => {
    const names = new Map<string, string>();
    for (const r of reports) names.set(r.dataset_id, r.dataset_name || r.dataset_id);
    return Array.from(names.entries());
  }, [reports]);

  const filtered = filter ? reports.filter((r) => r.dataset_id === filter) : reports;

  return (
    <div className="space-y-4">
      <div className={`${CARD} flex flex-wrap items-end gap-3`}>
        <div className="min-w-[220px] flex-1">
          <label className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-400" htmlFor="report-filter">
            Filter dataset
          </label>
          <select id="report-filter" value={filter} onChange={(e) => setFilter(e.target.value)} className={INPUT}>
            <option value="">Semua dataset</option>
            {datasetNames.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
          </select>
        </div>
        <button type="button" onClick={() => void load()} className={BTN_SECONDARY}>
          <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} aria-hidden /> Muat ulang
        </button>
      </div>

      {error && <ErrorBanner message={error} onClose={() => setError("")} />}

      {loading && reports.length === 0 ? (
        <div className={CARD}><Spinner label="Memuat laporan..." /></div>
      ) : filtered.length === 0 ? (
        <EmptyState icon={<FileText className="h-7 w-7" aria-hidden />} title="Belum ada laporan tersimpan">
          Buka Data Lab, pilih dataset, jalankan Auto-ML atau Olah Data, lalu buat laporan di tab Laporan.
          Laporan tersimpan sebagai DOCX, PDF, dan Markdown dengan verifikasi angka.
        </EmptyState>
      ) : (
        <div className="space-y-3">
          {filtered.map((r) => (
            <ReportCard key={r.id} report={r} onDeleted={(id) => setReports((prev) => prev.filter((x) => x.id !== id))} />
          ))}
        </div>
      )}
    </div>
  );
}
