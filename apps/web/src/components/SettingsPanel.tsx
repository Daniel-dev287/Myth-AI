"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { CheckCircle2, RefreshCw, Save, Server } from "lucide-react";
import { ErrorBanner, Notice, SectionCard, Spinner, StatCard } from "./ui";
import {
  api, BTN_PRIMARY, BTN_SECONDARY, INPUT, LABEL, providerLabel,
  type AppSettings, type HealthInfo, type ProviderModel,
} from "@/lib/api";

export default function SettingsPanel() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [defaultProvider, setDefaultProvider] = useState("");
  const [defaultModel, setDefaultModel] = useState("");
  const [chartTheme, setChartTheme] = useState("dark");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [h, m, s] = await Promise.all([
        api<HealthInfo>("/health"),
        api<{ models: ProviderModel[] }>("/models"),
        api<{ settings: AppSettings }>("/settings"),
      ]);
      setHealth(h);
      const visible = m.models.filter((item) => item.provider !== "openrouter" && item.provider !== "ollama");
      setModels(visible);
      const storedProvider = s.settings.default_provider || "";
      const validProvider = storedProvider === "9router" || visible.some((item) => item.provider === storedProvider)
        ? storedProvider
        : "9router";
      const storedModel = s.settings.default_model || "";
      const validModel = validProvider && visible.some((item) => item.provider === validProvider && item.id === storedModel)
        ? storedModel
        : visible.find((item) => item.provider === validProvider)?.id || "";
      setDefaultProvider(validProvider);
      setDefaultModel(validModel);
      setChartTheme(s.settings.chart_theme || "dark");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat pengaturan");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const providers = useMemo(() => Array.from(new Set(["9router", ...models.map((m) => m.provider)])).filter((p) => p !== "openrouter" && p !== "ollama"), [models]);
  const modelsForProvider = useMemo(() => models.filter((m) => m.provider === defaultProvider), [models, defaultProvider]);
  const grouped = useMemo(() => {
    const map = new Map<string, ProviderModel[]>();
    for (const m of models) {
      const list = map.get(m.provider) || [];
      list.push(m);
      map.set(m.provider, list);
    }
    return Array.from(map.entries());
  }, [models]);

  const changeProvider = (value: string) => {
    setDefaultProvider(value);
    setSaved("");
    if (!value) {
      setDefaultModel("");
      return;
    }
    const list = models.filter((m) => m.provider === value);
    if (!list.some((m) => m.id === defaultModel)) setDefaultModel(list[0]?.id || "");
  };

  const save = async () => {
    setSaving(true);
    setError("");
    setSaved("");
    try {
      const entries: [string, unknown][] = [
        ["default_provider", defaultProvider],
        ["default_model", defaultProvider ? defaultModel : ""],
        ["chart_theme", chartTheme],
      ];
      for (const [key, value] of entries) {
        await api("/settings", { method: "PUT", body: JSON.stringify({ key, value }) });
      }
      setSaved("Pengaturan berhasil disimpan.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menyimpan pengaturan");
    } finally {
      setSaving(false);
    }
  };

  if (loading && !health) {
    return <div className="panel p-5"><Spinner label="Memuat status engine..." /></div>;
  }

  return (
    <div className="space-y-4">
      {error && <ErrorBanner message={error} onClose={() => setError("")} />}

      <SectionCard
        title="Status engine"
        subtitle="Myth AI berjalan lokal di laptop ini; akses perangkat lain lewat WiFi yang sama"
        actions={
          <button type="button" onClick={() => void load()} className={BTN_SECONDARY}>
            <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} aria-hidden /> Muat ulang
          </button>
        }
      >
        {health ? (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <StatCard label="Engine" value={<span className="inline-flex items-center gap-1.5 text-emerald-300"><CheckCircle2 className="h-4 w-4" aria-hidden /> {health.status}</span>} hint="FastAPI /health" />
              <StatCard label="MySQL" value={health.db ? "Terhubung" : "Tidak terhubung"} hint="penyimpanan metadata" />
              <StatCard label="Provider" value={<span className="text-sm">9Router</span>} hint="localhost:20128" />
              <StatCard label="Jurnal terindeks" value={health.journals} hint="RAG Second Brain" />
            </div>
            <p className="mt-3 text-xs text-slate-500">
              Provider aktif: {health.providers.filter((p) => p !== "openrouter").map(providerLabel).join(", ")} · {models.length} model terdeteksi.
              {health.model_defaults.provider || health.model_defaults.model
                ? ` Default API: ${health.model_defaults.provider || "-"} / ${health.model_defaults.model || "-"}.`
                : " Tidak ada default paksa; pilih model per permintaan."}
            </p>
          </>
        ) : (
          <p className="text-sm text-slate-400">Status engine tidak tersedia.</p>
        )}
        <div className="mt-3">
          <Notice>
            Akses LAN: buka <span className="font-mono">http://&lt;IP-laptop&gt;:3000</span> dari perangkat lain saat laptop menyala.
            Kunci API (9Router/OpenRouter) diatur di server melalui <span className="font-mono">apps/api/.env</span> dan tidak ditampilkan di UI.
          </Notice>
        </div>
      </SectionCard>

      <SectionCard title="Preferensi default" subtitle="Opsional — chat di UI selalu memilih model secara setara; default hanya dipakai bila permintaan API tidak menyebut model">
        {saved && (
          <div className="mb-3 flex items-center gap-2 rounded-xl border border-emerald-400/25 bg-emerald-400/10 px-4 py-2.5 text-sm text-emerald-200">
            <CheckCircle2 className="h-4 w-4" aria-hidden /> {saved}
          </div>
        )}
        <div className="grid gap-3 sm:grid-cols-3">
          <div>
            <label className={LABEL} htmlFor="default-provider">Provider default</label>
            <select id="default-provider" value={defaultProvider} onChange={(e) => changeProvider(e.target.value)} className={INPUT}>
              <option value="">Tidak ada default paksa</option>
              {providers.map((p) => <option key={p} value={p}>{providerLabel(p)}</option>)}
            </select>
          </div>
          <div>
            <label className={LABEL} htmlFor="default-model">Model default</label>
            <select
              id="default-model"
              value={defaultModel}
              onChange={(e) => { setDefaultModel(e.target.value); setSaved(""); }}
              disabled={!defaultProvider}
              className={`${INPUT} disabled:opacity-50`}
            >
              {!defaultProvider && <option value="">—</option>}
              {defaultProvider && modelsForProvider.length === 0 && <option value={defaultModel}>{defaultModel || "Tidak ada model"}</option>}
              {modelsForProvider.map((m) => <option key={m.id} value={m.id}>{m.id}</option>)}
            </select>
          </div>
          <div>
            <label className={LABEL} htmlFor="chart-theme">Tema grafik</label>
            <select id="chart-theme" value={chartTheme} onChange={(e) => { setChartTheme(e.target.value); setSaved(""); }} className={INPUT}>
              <option value="dark">Gelap</option>
              <option value="light">Terang</option>
            </select>
          </div>
        </div>
        <div className="mt-4">
          <button type="button" onClick={() => void save()} disabled={saving} className={BTN_PRIMARY}>
            {saving ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Save className="h-4 w-4" aria-hidden />}
            {saving ? "Menyimpan..." : "Simpan Pengaturan"}
          </button>
        </div>
      </SectionCard>

      <SectionCard title="Model tersedia" subtitle="Semua provider diposisikan setara; pilih yang diinginkan di header Myth Chat">
        {models.length === 0 ? (
          <p className="text-sm text-slate-400">Belum ada model terdeteksi. Pastikan 9Router berjalan di localhost:20128.</p>
        ) : (
          <div className="space-y-3">
            {grouped.map(([prov, list]) => (
              <details key={prov} className="surface-chip px-4 py-3">
                <summary className="flex cursor-pointer items-center gap-2 text-sm font-medium text-slate-200">
                  <Server className="h-4 w-4 text-cyan-300" aria-hidden />
                  {providerLabel(prov)}
                  <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-400">{list.length} model</span>
                </summary>
                <ul className="mt-3 grid gap-1 text-xs text-slate-400 sm:grid-cols-2">
                  {list.map((m) => <li key={m.id} className="break-all rounded-lg border border-white/[0.05] bg-black/25 px-2 py-1 font-mono">{m.id}</li>)}
                </ul>
              </details>
            ))}
          </div>
        )}
      </SectionCard>
    </div>
  );
}
