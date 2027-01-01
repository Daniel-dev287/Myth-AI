"use client";

import { Play, RefreshCw } from "lucide-react";
import { ErrorBanner, SectionCard } from "../ui";
import { artifactUrl, BTN_PRIMARY } from "@/lib/api";
import type { DataLabController } from "./useDataLab";

export default function SandboxTab({ ctrl }: { ctrl: DataLabController }) {
  const { code, runSandbox, sandboxError, sandboxOut, sandboxRunning, setCode, setSandboxError } = ctrl;
  return (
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
  );
}
