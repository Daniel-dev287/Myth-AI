"use client";

import { useEffect, useState } from "react";
import { Activity, BarChart3, BookOpen, FileText, LogOut, MessageSquare, Settings, Sparkles } from "lucide-react";
import ChatPanel from "@/components/ChatPanel";
import DataLab from "@/components/DataLab";
import JournalsPanel from "@/components/JournalsPanel";
import LoginScreen from "@/components/LoginScreen";
import ReportsPanel from "@/components/ReportsPanel";
import SettingsPanel from "@/components/SettingsPanel";
import { UNAUTHORIZED_EVENT } from "@/lib/api";

const TABS = [
  { id: "chat", label: "Myth Chat", short: "Chat", section: "Ruang Kerja", Icon: MessageSquare },
  { id: "datalab", label: "Data Lab", short: "Data Lab", section: "Ruang Kerja", Icon: BarChart3 },
  { id: "journals", label: "Second Brain", short: "Jurnal", section: "Ruang Kerja", Icon: BookOpen },
  { id: "reports", label: "Laporan", short: "Laporan", section: "Ruang Kerja", Icon: FileText },
  { id: "settings", label: "Pengaturan", short: "Atur", section: "Sistem", Icon: Settings },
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
  const [authStatus, setAuthStatus] = useState<"checking" | "anonymous" | "authenticated">("checking");
  const [engine, setEngine] = useState<"loading" | "online" | "offline">("loading");
  const [dbOnline, setDbOnline] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const checkSession = async () => {
      try {
        const res = await fetch("/api/auth/me", { cache: "no-store" });
        if (cancelled) return;
        const data = (await res.json()) as { authenticated?: boolean };
        setAuthStatus(res.ok && data.authenticated ? "authenticated" : "anonymous");
      } catch {
        if (!cancelled) setAuthStatus("anonymous");
      }
    };
    const onUnauthorized = () => setAuthStatus("anonymous");
    void checkSession();
    window.addEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
    return () => {
      cancelled = true;
      window.removeEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
    };
  }, []);

  useEffect(() => {
    const fromUrl = new URLSearchParams(window.location.search).get("tab") as TabId | null;
    if (fromUrl && TABS.some((t) => t.id === fromUrl)) {
      setTab(fromUrl);
      return;
    }
    try {
      const saved = localStorage.getItem(LS_TAB) as TabId | null;
      if (saved && TABS.some((t) => t.id === saved)) setTab(saved);
    } catch {
      // localStorage tidak tersedia
    }
  }, []);

  useEffect(() => {
    if (authStatus !== "authenticated") {
      setEngine("loading");
      setDbOnline(false);
      return;
    }
    let cancelled = false;
    fetch("/api/health", { cache: "no-store" })
      .then(async (res) => {
        if (!res.ok) throw new Error("offline");
        const data = (await res.json()) as { status?: string; db?: boolean };
        if (cancelled) return;
        setEngine(data.status === "ok" ? "online" : "offline");
        setDbOnline(Boolean(data.db));
      })
      .catch(() => {
        if (!cancelled) setEngine("offline");
      });
    return () => {
      cancelled = true;
    };
  }, [authStatus]);

  const changeTab = (next: TabId) => {
    setTab(next);
    try {
      localStorage.setItem(LS_TAB, next);
      const url = new URL(window.location.href);
      url.searchParams.set("tab", next);
      window.history.replaceState(null, "", url.toString());
    } catch {
      // abaikan
    }
  };

  const logout = async () => {
    try {
      await fetch("/api/auth/logout", { method: "POST", cache: "no-store" });
    } catch {
      // Tetap kembalikan UI ke layar login meski respons logout gagal.
    }
    setAuthStatus("anonymous");
    setEngine("loading");
    setDbOnline(false);
  };

  const active = TABS.find((t) => t.id === tab) || TABS[0];
  const workTabs = TABS.filter((t) => t.section === "Ruang Kerja");
  const systemTabs = TABS.filter((t) => t.section === "Sistem");

  const statusPill = (
    <span className="pill">
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          engine === "online" ? "bg-cyan-300 shadow-[0_0_8px_rgba(199,243,107,0.9)]" : engine === "offline" ? "bg-rose-400" : "bg-slate-500 pulse-dot"
        }`}
        aria-hidden
      />
      {engine === "online" ? "Engine aktif" : engine === "offline" ? "Engine offline" : "Memeriksa engine"}
      {engine === "online" && (
        <span className="text-slate-500">
          <span className="mx-1 text-slate-700">·</span>
          {dbOnline ? "MySQL" : "DB offline"}
        </span>
      )}
    </span>
  );

  if (authStatus !== "authenticated") {
    if (authStatus === "checking") {
      return (
        <div className="flex min-h-screen items-center justify-center text-slate-100">
          <div className="panel px-6 py-5 text-sm text-slate-400">Memeriksa sesi Myth AI...</div>
        </div>
      );
    }
    return <LoginScreen onAuthenticated={() => setAuthStatus("authenticated")} />;
  }

  return (
    <div className="min-h-screen text-slate-100">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-[264px] flex-col border-r border-white/[0.06] bg-[#0a0c10]/80 px-4 py-5 backdrop-blur-xl lg:flex">
        <div className="flex items-center gap-3 px-1">
          <span className="brand-mark h-10 w-10 shrink-0">
            <Sparkles className="h-5 w-5" aria-hidden />
          </span>
          <div className="min-w-0">
            <p className="text-[17px] font-semibold leading-tight tracking-tight text-white">Myth AI</p>
            <p className="mt-0.5 truncate text-[11px] text-slate-500">Second Brain × Data Lab</p>
          </div>
        </div>

        <nav className="mt-7 flex flex-1 flex-col gap-6" aria-label="Navigasi utama">
          <div>
            <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-600">Ruang Kerja</p>
            <div className="space-y-1">
              {workTabs.map((item) => {
                const Icon = item.Icon;
                const isActive = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => changeTab(item.id)}
                    aria-current={isActive ? "page" : undefined}
                    className={`nav-item ${isActive ? "nav-item-active" : ""}`}
                  >
                    <Icon className="h-[17px] w-[17px] shrink-0" aria-hidden />
                    {item.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-600">Sistem</p>
            <div className="space-y-1">
              {systemTabs.map((item) => {
                const Icon = item.Icon;
                const isActive = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => changeTab(item.id)}
                    aria-current={isActive ? "page" : undefined}
                    className={`nav-item ${isActive ? "nav-item-active" : ""}`}
                  >
                    <Icon className="h-[17px] w-[17px] shrink-0" aria-hidden />
                    {item.label}
                  </button>
                );
              })}
            </div>
          </div>
        </nav>

        <div className="surface-chip space-y-2.5 p-3.5">
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-300">
              <Activity className="h-3.5 w-3.5 text-cyan-300" aria-hidden />
              Engine lokal
            </span>
            <span className="flex items-center gap-1.5 text-[10.5px] text-slate-400">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  engine === "online" ? "bg-cyan-300 shadow-[0_0_8px_rgba(199,243,107,0.9)]" : engine === "offline" ? "bg-rose-400" : "bg-slate-500 pulse-dot"
                }`}
                aria-hidden
              />
              {engine === "online" ? (dbOnline ? "Aktif" : "DB offline") : engine === "offline" ? "Offline" : "Memeriksa"}
            </span>
          </div>
          <p className="text-[11px] leading-relaxed text-slate-500">
            Akses lewat WiFi yang sama. Laptop harus menyala selama dipakai.
          </p>
          <p className="border-t border-white/[0.06] pt-2.5 text-[10.5px] tracking-wide text-slate-600">
            Ollama <span className="text-slate-800">·</span> 9Router <span className="text-slate-800">·</span> OpenRouter
          </p>
        </div>
      </aside>

      <div className="lg:pl-[264px]">
        <header className="glass-bar sticky top-0 z-20">
          <div className="mx-auto max-w-[1440px] px-4 py-3.5 sm:px-6 lg:px-8 lg:py-4">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 lg:hidden">
                <span className="brand-mark h-8 w-8">
                  <Sparkles className="h-4 w-4" aria-hidden />
                </span>
                <div>
                  <p className="text-[15px] font-semibold leading-tight tracking-tight text-white">Myth AI</p>
                  <p className="text-[10px] text-slate-500">Second Brain × Data Lab</p>
                </div>
              </div>
              <div className="hidden min-w-0 lg:block">
                <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-600">
                  {active.section} <span className="mx-1 text-slate-800">/</span> <span className="text-cyan-300/80">{active.label}</span>
                </p>
                <h2 className="mt-0.5 truncate text-[21px] font-semibold tracking-tight text-white">{active.label}</h2>
                <p className="mt-0.5 truncate text-[13px] text-slate-400">{SUBTITLES[tab]}</p>
              </div>
              <div className="flex shrink-0 items-center gap-2">
                {statusPill}
                {authStatus === "authenticated" && (
                  <button
                    type="button"
                    onClick={() => void logout()}
                    className="btn-secondary px-2.5 py-2 text-xs sm:px-3"
                    title="Keluar dari Myth AI"
                    aria-label="Keluar dari Myth AI"
                  >
                    <LogOut className="h-4 w-4" aria-hidden />
                    <span className="hidden sm:inline">Keluar</span>
                  </button>
                )}
              </div>
            </div>

            <p className="mt-2.5 text-xs leading-relaxed text-slate-400 lg:hidden">{SUBTITLES[tab]}</p>

            <nav className="mt-3 grid grid-cols-5 gap-1 lg:hidden" aria-label="Navigasi utama mobile">
              {TABS.map((item) => {
                const Icon = item.Icon;
                const isActive = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => changeTab(item.id)}
                    aria-current={isActive ? "page" : undefined}
                    className={`flex min-w-0 flex-col items-center justify-center gap-1 rounded-xl border px-1 py-2 text-[10.5px] font-medium leading-none transition ${
                      isActive
                        ? "border-cyan-500/40 bg-cyan-500/10 text-cyan-200"
                        : "border-white/[0.07] bg-white/[0.025] text-slate-400 hover:text-slate-100"
                    }`}
                  >
                    <Icon className={`h-4 w-4 ${isActive ? "text-cyan-300" : ""}`} aria-hidden />
                    <span className="truncate">{item.short}</span>
                  </button>
                );
              })}
            </nav>
          </div>
        </header>

        <main className="mx-auto max-w-[1440px] px-3 py-4 sm:px-6 sm:py-6 lg:px-8">
          <div key={tab} className="fade-up">
            {tab === "chat" && <ChatPanel />}
            {tab === "datalab" && <DataLab />}
            {tab === "journals" && <JournalsPanel />}
            {tab === "reports" && <ReportsPanel />}
            {tab === "settings" && <SettingsPanel />}
          </div>
        </main>
      </div>
    </div>
  );
}
