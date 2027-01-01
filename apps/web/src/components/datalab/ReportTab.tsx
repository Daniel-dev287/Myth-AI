"use client";

import { FileText, RefreshCw, ShieldCheck, Sparkles } from "lucide-react";
import Markdown from "../Markdown";
import ReportCard from "../ReportCard";
import { EmptyState, ErrorBanner, SectionCard, VerificationBadge } from "../ui";
import { BTN_PRIMARY, BTN_SECONDARY, INPUT, LABEL } from "@/lib/api";
import type { DataLabController } from "./useDataLab";

export default function ReportTab({ ctrl }: { ctrl: DataLabController }) {
  const { checkReportClaims, createdReport, fillDraft, reportCheck, reportCheckError, reportCheckLoading, reportError, reportMd, reportRunning, reportTitle, reportView, reports, setCreatedReport, setReportCheckError, setReportError, setReportMd, setReportTitle, setReportView, setReports, submitReport } = ctrl;
  return (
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
  );
}
