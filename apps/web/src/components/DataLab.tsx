"use client";

import { Database, RefreshCw, Trash2, Upload } from "lucide-react";
import LineagePanel from "./LineagePanel";
import AutoMlTab from "./datalab/AutoMlTab";
import GrafikTab from "./datalab/GrafikTab";
import RefineryTab from "./datalab/RefineryTab";
import ReportTab from "./datalab/ReportTab";
import RingkasanTab from "./datalab/RingkasanTab";
import SandboxTab from "./datalab/SandboxTab";
import { SUBTABS } from "./datalab/helpers";
import { useDataLab } from "./datalab/useDataLab";
import { EmptyState, ErrorBanner, Spinner } from "./ui";
import { BTN_DANGER, BTN_PRIMARY, BTN_SECONDARY, CARD, INPUT, LABEL } from "@/lib/api";

export default function DataLab() {
  const ctrl = useDataLab();
  const {
    datasets, selectedId, setSelectedId, detail, subtab, loadingDataset, error, setError,
    uploading, onUpload, loadDatasets, removeDataset, changeSubtab, lineageRefresh, refreshDatasetDetail,
  } = ctrl;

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

          {subtab === "ringkasan" && <RingkasanTab ctrl={ctrl} />}

          {subtab === "grafik" && <GrafikTab ctrl={ctrl} />}

          {subtab === "automl" && <AutoMlTab ctrl={ctrl} />}

          {subtab === "refinery" && <RefineryTab ctrl={ctrl} />}

          {subtab === "sandbox" && <SandboxTab ctrl={ctrl} />}

          {subtab === "laporan" && <ReportTab ctrl={ctrl} />}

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
