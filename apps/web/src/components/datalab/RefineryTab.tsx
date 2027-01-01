"use client";

import { FlaskConical, RefreshCw } from "lucide-react";
import Markdown from "../Markdown";
import { ErrorBanner, Notice, SectionCard, Spinner, StatCard } from "../ui";
import { artifactUrl, BTN_PRIMARY, BTN_SECONDARY, INPUT, LABEL, formatNumber } from "@/lib/api";
import type { DataLabController } from "./useDataLab";

export default function RefineryTab({ ctrl }: { ctrl: DataLabController }) {
  const { analysis, analysisError, analysisLoading, changeSubtab, detail, fixNotice, preview, previewError, previewLoading, refError, refResult, refRunning, refTarget, refUseAi, refinery, runPreview, runRefinery, selectedFixes, setAnalysisError, setMlTarget, setPreviewError, setRefError, setRefTarget, setRefUseAi, toggleFix } = ctrl;
  if (!detail) return null;
  return (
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
  );
}
