"use client";

import { useEffect, useState } from "react";
import { BarChart3, BookOpen, FileText, MessageSquare, Settings as SettingsIcon } from "lucide-react";
import ChatPanel from "@/components/ChatPanel";
import DataLab from "@/components/DataLab";
import JournalsPanel from "@/components/JournalsPanel";
import ReportsPanel from "@/components/ReportsPanel";
import SettingsPanel from "@/components/SettingsPanel";

const TABS = [
  { id: "chat", label: "Myth Chat", short: "Chat", Icon: MessageSquare },
  { id: "datalab", label: "Data Lab", short: "Data Lab", Icon: BarChart3 },
  { id: "journals", label: "Second Brain", short: "Jurnal", Icon: BookOpen },
  { id: "reports", label: "Laporan", short: "Laporan", Icon: FileText },
  { id: "settings", label: "Pengaturan", short: "Atur", Icon: SettingsIcon },
] as const;

type TabId = (typeof TABS)[number]["id"];
const LS_TAB = "myth_tab";

const SUBTITLES: Record<TabId, string> = {
  chat: "Orkestrator tool gabungan: analisis data, RAG jurnal, memori, web aman, dan sandbox.",
  datalab: "Profil data, grafik, Auto-ML dengan model card, Olah Data, sandbox, dan laporan ilmiah.",
  journals: "Pustaka jurnal dengan pencarian semantik dan sitasi per halaman.",
  reports: "Semua laporan DOCX/PDF/Markdown yang tersimpan beserta verifikasi angka.",
  settings: "Status engine, preferensi default, dan daftar model dari semua provider.",
};

export default function Home() {
  const [tab, setTab] = useState<TabId>("chat");

  useEffect(() => {
    try {
      const saved = localStorage.getItem(LS_TAB) as TabId | null;
      if (saved && TABS.some((t) => t.id === saved)) setTab(saved);
    } catch {
      // abaikan
    }
  }, []);

  const changeTab = (next: TabId) => {
    setTab(next);
    try {
      localStorage.setItem(LS_TAB, next);
    } catch {
      // abaikan
    }
  };

  const active = TABS.find((t) => t.id === tab) || TABS[0];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-60 flex-col border-r border-slate-800 bg-slate-950/95 px-3 py-5 lg:flex">
        <div className="px-2">
          <p className="text-[11px] font-semibold uppercase tracking-[0.25em] text-cyan-400">Local-first AI</p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-white">Myth AI</h1>
          <p className="mt-1 text-xs text-slate-500">Second Brain × Data Lab</p>
        </div>

        <nav className="mt-6 flex flex-1 flex-col gap-1" aria-label="Navigasi utama">
          {TABS.map((item) => {
            const Icon = item.Icon;
            const isActive = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => changeTab(item.id)}
                aria-current={isActive ? "page" : undefined}
                className={`flex w-full items-center gap-2.5 rounded-xl px-3 py-2.5 text-sm font-medium transition ${
                  isActive
                    ? "border border-cyan-500/40 bg-cyan-500/10 text-cyan-100"
                    : "border border-transparent text-slate-400 hover:bg-slate-900 hover:text-slate-100"
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-[11px] leading-relaxed text-slate-500">
          Akses lokal / WiFi yang sama. Laptop harus menyala saat dipakai.
          <br />
          Ollama · 9Router · OpenRouter
        </div>
      </aside>

      <div className="lg:pl-60">
        <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/90 backdrop-blur">
          <div className="mx-auto max-w-7xl px-4 py-3 sm:px-6">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2 lg:hidden">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 text-xs font-bold text-cyan-300">M</span>
                <span className="text-base font-bold text-white">Myth AI</span>
              </div>
              <div className="hidden min-w-0 lg:block">
                <h2 className="truncate text-lg font-semibold text-white">{active.label}</h2>
                <p className="truncate text-xs text-slate-400">{SUBTITLES[tab]}</p>
              </div>
              <span className="hidden shrink-0 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-300 sm:block lg:hidden">
                Second Brain × Data Lab
              </span>
            </div>
            <p className="mt-2 text-xs text-slate-400 lg:hidden">{SUBTITLES[tab]}</p>
            <nav className="mt-3 flex gap-1.5 overflow-x-auto pb-0.5 lg:hidden" aria-label="Navigasi utama mobile">
              {TABS.map((item) => {
                const Icon = item.Icon;
                const isActive = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => changeTab(item.id)}
                    aria-current={isActive ? "page" : undefined}
                    className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                      isActive
                        ? "border-cyan-500/40 bg-cyan-500/10 text-cyan-100"
                        : "border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" aria-hidden />
                    {item.short}
                  </button>
                );
              })}
            </nav>
          </div>
        </header>

        <main className="mx-auto max-w-7xl px-3 py-4 sm:px-6 sm:py-5">
          {tab === "chat" && <ChatPanel />}
          {tab === "datalab" && <DataLab />}
          {tab === "journals" && <JournalsPanel />}
          {tab === "reports" && <ReportsPanel />}
          {tab === "settings" && <SettingsPanel />}
        </main>
      </div>
    </div>
  );
}
