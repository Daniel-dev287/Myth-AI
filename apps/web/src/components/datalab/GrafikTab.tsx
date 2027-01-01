"use client";

import { BarChart3, RefreshCw } from "lucide-react";
import { EmptyState, ErrorBanner, SectionCard, Spinner } from "../ui";
import { artifactUrl, BTN_SECONDARY } from "@/lib/api";
import type { DataLabController } from "./useDataLab";

export default function GrafikTab({ ctrl }: { ctrl: DataLabController }) {
  const { charts, chartsError, generateCharts, loadingCharts, selectedId, setChartsError } = ctrl;
  return (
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
  );
}
