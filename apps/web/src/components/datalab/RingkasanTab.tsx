"use client";

import { SectionCard, StatCard } from "../ui";
import { CARD, formatNumber } from "@/lib/api";
import type { DataLabController } from "./useDataLab";

export default function RingkasanTab({ ctrl }: { ctrl: DataLabController }) {
  const { detail } = ctrl;
  if (!detail) return null;
  return (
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
  );
}
