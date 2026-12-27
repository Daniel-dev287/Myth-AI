"use client";

import { useState } from "react";
import { ChevronDown, Download, FileText, Trash2 } from "lucide-react";
import Markdown from "./Markdown";
import { ErrorBanner, Spinner, VerificationBadge } from "./ui";
import {
  api, artifactUrl, BTN_DANGER, BTN_SECONDARY, formatDate, reportDownloadUrl, type ReportItem,
} from "@/lib/api";

export default function ReportCard({
  report,
  onDeleted,
  defaultOpen = false,
}: {
  report: ReportItem;
  onDeleted?: (id: number) => void;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const [detail, setDetail] = useState<ReportItem | null>(defaultOpen ? report : null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [deleting, setDeleting] = useState(false);

  const toggle = async () => {
    const next = !open;
    setOpen(next);
    if (next && !detail) {
      setLoading(true);
      setError("");
      try {
        setDetail(await api<ReportItem>(`/reports/${report.id}`));
      } catch (e) {
        setError(e instanceof Error ? e.message : "Gagal memuat laporan");
      } finally {
        setLoading(false);
      }
    }
  };

  const remove = async () => {
    if (!window.confirm(`Hapus laporan "${report.title}" beserta file DOCX/PDF-nya?`)) return;
    setDeleting(true);
    setError("");
    try {
      await api(`/reports/${report.id}`, { method: "DELETE" });
      onDeleted?.(report.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menghapus laporan");
    } finally {
      setDeleting(false);
    }
  };

  const shown = detail || report;
  const verification = shown.verification || report.verification;

  return (
    <article className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <button type="button" onClick={() => void toggle()} className="min-w-0 flex-1 text-left">
          <p className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <FileText className="h-4 w-4 shrink-0 text-cyan-300" aria-hidden />
            <span className="break-words">{report.title}</span>
            <ChevronDown className={`h-4 w-4 shrink-0 text-slate-500 transition ${open ? "rotate-180" : ""}`} aria-hidden />
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {report.dataset_name ? `${report.dataset_name} · ` : ""}{formatDate(report.created_at)}
          </p>
        </button>
        <div className="flex flex-wrap items-center gap-1.5">
          <a href={reportDownloadUrl(report.id, "pdf")} target="_blank" rel="noreferrer" className={`${BTN_SECONDARY} px-2.5 py-1.5 text-xs`}>
            <Download className="h-3.5 w-3.5" aria-hidden /> PDF
          </a>
          <a href={reportDownloadUrl(report.id, "docx")} target="_blank" rel="noreferrer" className={`${BTN_SECONDARY} px-2.5 py-1.5 text-xs`}>
            <Download className="h-3.5 w-3.5" aria-hidden /> DOCX
          </a>
          <a href={reportDownloadUrl(report.id, "md")} target="_blank" rel="noreferrer" className={`${BTN_SECONDARY} px-2.5 py-1.5 text-xs`}>
            <Download className="h-3.5 w-3.5" aria-hidden /> MD
          </a>
          <button type="button" onClick={() => void remove()} disabled={deleting} className={`${BTN_DANGER} px-2.5 py-1.5 text-xs`} aria-label="Hapus laporan">
            <Trash2 className="h-3.5 w-3.5" aria-hidden />
          </button>
        </div>
      </div>

      {verification && (
        <div className="mt-3">
          <VerificationBadge verification={verification} />
        </div>
      )}

      {open && (
        <div className="mt-4 space-y-3 border-t border-slate-800 pt-4">
          {error && <ErrorBanner message={error} onClose={() => setError("")} />}
          {loading && <Spinner label="Memuat isi laporan..." />}
          {detail?.warnings && detail.warnings.length > 0 && (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
              {detail.warnings.map((w) => <p key={w}>{w}</p>)}
            </div>
          )}
          {detail?.markdown && <Markdown content={detail.markdown} />}
          {detail?.figures && detail.figures.length > 0 && (
            <div className="grid gap-3 sm:grid-cols-2">
              {detail.figures.map((fig, i) => (
                <figure key={`${fig.path}-${i}`} className="rounded-xl border border-slate-800 bg-slate-900/60 p-2">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={artifactUrl(fig.path)} alt={fig.title || "Grafik laporan"} className="w-full rounded-lg object-contain" />
                  {(fig.title || fig.caption) && (
                    <figcaption className="mt-2 px-1 text-[11px] text-slate-400">
                      {fig.title && <span className="font-medium text-slate-300">{fig.title}. </span>}
                      {fig.caption || ""}
                    </figcaption>
                  )}
                </figure>
              ))}
            </div>
          )}
        </div>
      )}
    </article>
  );
}
