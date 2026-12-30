"use client";

import { useCallback, useEffect, useState } from "react";
import {
  FileText, GitBranch, History, Layers, Play, RefreshCw, RotateCcw, ShieldCheck,
} from "lucide-react";
import { EmptyState, ErrorBanner, Notice, SectionCard, Spinner, StatCard } from "./ui";
import {
  api, BTN_PRIMARY, BTN_SECONDARY, formatDate, formatNumber, type DatasetVersion, type LineageEvent,
  type LineagePayload, type ManifestCheck, type ManifestReplayResult, type ManifestVerifyResult,
  type ReproManifestItem,
} from "@/lib/api";

const EVENT_LABELS: Record<string, string> = {
  upload: "Unggah dataset",
  refinery: "Olah Data",
  automl: "Auto-ML",
  evaluate: "Evaluasi data tambahan",
  sandbox: "Sandbox Python",
  report: "Laporan",
  restore: "Restore versi",
};

const RUN_TYPE_LABELS: Record<string, string> = {
  automl: "Auto-ML",
  refinery: "Olah Data",
  report: "Laporan",
  automl_replay: "Replay Auto-ML",
  refinery_replay: "Replay Olah Data",
  report_replay: "Replay Laporan",
};

function eventLabel(event: string): string {
  return EVENT_LABELS[event] || event;
}

function runTypeLabel(runType: string): string {
  return RUN_TYPE_LABELS[runType] || runType;
}

function paramSummary(params?: Record<string, unknown>): string {
  if (!params) return "";
  const parts: string[] = [];
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined || value === "") continue;
    if (typeof value === "object") continue;
    const text = String(value);
    if (["sha256", "code_sha256"].includes(key)) {
      parts.push(`${key}: ${text.slice(0, 12)}…`);
    } else if (["description"].includes(key)) {
      continue;
    } else {
      parts.push(`${key}: ${text.length > 48 ? `${text.slice(0, 48)}…` : text}`);
    }
    if (parts.length >= 5) break;
  }
  return parts.join(" · ");
}

function checkLabel(kind: string): string {
  if (kind === "manifest") return "Hash manifest";
  if (kind === "dataset") return "Versi dataset";
  if (kind === "artifact") return "Artefak";
  return kind;
}

function ManifestChecks({ checks }: { checks: ManifestCheck[] }) {
  return (
    <div className="overflow-x-auto rounded-xl border border-white/[0.07]">
      <table className="w-full min-w-[520px] text-left text-[11px]">
        <thead className="bg-white/[0.03] text-slate-500">
          <tr>
            <th className="px-3 py-2 font-medium">Jenis</th>
            <th className="px-3 py-2 font-medium">Target</th>
            <th className="px-3 py-2 font-medium">Status</th>
            <th className="px-3 py-2 font-medium">Catatan</th>
          </tr>
        </thead>
        <tbody>
          {checks.map((c, i) => (
            <tr key={`${c.kind}-${c.target}-${i}`} className="border-t border-white/[0.05]">
              <td className="px-3 py-2 text-slate-300">{checkLabel(c.kind)}</td>
              <td className="px-3 py-2 font-mono text-slate-400">{c.target}</td>
              <td className={`px-3 py-2 font-medium ${c.ok ? "text-emerald-300" : "text-rose-300"}`}>{c.ok ? "Sesuai" : "Tidak sesuai"}</td>
              <td className="px-3 py-2 text-slate-500">
                {c.note || (c.ok ? "" : `diharapkan ${c.expected ? String(c.expected).slice(0, 16) : "-"}…, aktual ${c.actual ? String(c.actual).slice(0, 16) : "tidak ada"}…`)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function LineagePanel({
  datasetId,
  refreshKey = 0,
  onRestored,
}: {
  datasetId: string;
  refreshKey?: number;
  onRestored?: () => void;
}) {
  const [lineage, setLineage] = useState<LineagePayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [restoringId, setRestoringId] = useState<number | null>(null);

  const [manifests, setManifests] = useState<ReproManifestItem[]>([]);
  const [loadingManifests, setLoadingManifests] = useState(false);
  const [manifestError, setManifestError] = useState("");
  const [details, setDetails] = useState<Record<number, { markdown: string; manifest: Record<string, unknown> }>>({});
  const [verifyResults, setVerifyResults] = useState<Record<number, ManifestVerifyResult>>({});
  const [replayResults, setReplayResults] = useState<Record<number, ManifestReplayResult>>({});
  const [busyId, setBusyId] = useState<number | null>(null);
  const [busyAction, setBusyAction] = useState("");

  const loadLineage = useCallback(async () => {
    if (!datasetId) return;
    setLoading(true);
    setError("");
    try {
      const res = await api<LineagePayload>(`/datasets/${datasetId}/lineage`);
      setLineage(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat lineage dataset");
    } finally {
      setLoading(false);
    }
  }, [datasetId]);

  const loadManifests = useCallback(async () => {
    if (!datasetId) return;
    setLoadingManifests(true);
    setManifestError("");
    try {
      const res = await api<{ manifests: ReproManifestItem[] }>(`/research/manifests?dataset_id=${encodeURIComponent(datasetId)}`);
      setManifests(res.manifests);
    } catch (e) {
      setManifestError(e instanceof Error ? e.message : "Gagal memuat manifest reproduksibilitas");
    } finally {
      setLoadingManifests(false);
    }
  }, [datasetId]);

  useEffect(() => {
    setLineage(null);
    setManifests([]);
    setDetails({});
    setVerifyResults({});
    setReplayResults({});
    setNotice("");
    setError("");
    setManifestError("");
    void loadLineage();
    void loadManifests();
  }, [datasetId, refreshKey, loadLineage, loadManifests]);

  const refreshAll = async () => {
    await Promise.all([loadLineage(), loadManifests()]);
  };

  const restoreVersion = async (version: DatasetVersion) => {
    if (!window.confirm(`Restore dataset ke versi ${version.version_number}? Sistem akan membuat versi baru dari isi versi tersebut.`)) return;
    setRestoringId(version.id);
    setError("");
    setNotice("");
    try {
      const res = await api<{ restored: boolean; lineage: LineagePayload }>(
        `/datasets/${datasetId}/versions/${version.id}/restore`,
        { method: "POST" },
      );
      if (res.lineage) setLineage(res.lineage);
      else await loadLineage();
      setNotice(`Dataset berhasil di-restore dari versi ${version.version_number}. Versi baru dibuat agar riwayat tetap utuh.`);
      onRestored?.();
      await loadLineage();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal restore versi dataset");
    } finally {
      setRestoringId(null);
    }
  };

  const openDetail = async (id: number) => {
    if (details[id]) {
      setDetails((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      return;
    }
    setBusyId(id);
    setBusyAction("detail");
    setManifestError("");
    try {
      const res = await api<{ markdown: string; manifest: Record<string, unknown> }>(`/research/manifests/${id}`);
      setDetails((prev) => ({ ...prev, [id]: { markdown: res.markdown, manifest: res.manifest } }));
    } catch (e) {
      setManifestError(e instanceof Error ? e.message : "Gagal memuat detail manifest");
    } finally {
      setBusyId(null);
      setBusyAction("");
    }
  };

  const verifyManifest = async (id: number) => {
    setBusyId(id);
    setBusyAction("verify");
    setManifestError("");
    try {
      const res = await api<ManifestVerifyResult>(`/research/manifests/${id}/verify`, { method: "POST" });
      setVerifyResults((prev) => ({ ...prev, [id]: res }));
    } catch (e) {
      setManifestError(e instanceof Error ? e.message : "Gagal memeriksa integritas manifest");
    } finally {
      setBusyId(null);
      setBusyAction("");
    }
  };

  const replayManifest = async (id: number) => {
    setBusyId(id);
    setBusyAction("replay");
    setManifestError("");
    try {
      const res = await api<ManifestReplayResult>(`/research/manifests/${id}/replay`, { method: "POST" });
      setReplayResults((prev) => ({ ...prev, [id]: res }));
      await loadManifests();
    } catch (e) {
      setManifestError(e instanceof Error ? e.message : "Gagal menjalankan replay manifest");
    } finally {
      setBusyId(null);
      setBusyAction("");
    }
  };

  if (!datasetId) return null;

  const current = lineage?.current_version || null;
  const versions = [...(lineage?.versions || [])].reverse();
  const events = [...(lineage?.events || [])].reverse();

  return (
    <div className="space-y-4">
      <Notice>
        <strong>Lineage &amp; Reproduksibilitas.</strong> Setiap unggahan, Olah Data, Auto-ML, evaluasi, sandbox, laporan, dan
        restore versi dicatat sebagai peristiwa lineage. Versi dataset disimpan dengan hash SHA-256; manifest merekam
        konfigurasi, versi library, lingkungan, artefak, dan metrik sehingga dapat diverifikasi integritasnya dan di-replay.
      </Notice>

      {error && <ErrorBanner message={error} onClose={() => setError("")} />}
      {notice && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">{notice}</div>
      )}

      <SectionCard
        title="Versi dataset"
        subtitle={current ? `Versi aktif: v${current.version_number} · SHA-256 ${current.sha256.slice(0, 16)}…` : "Memuat versi dataset"}
        actions={
          <button type="button" onClick={() => void refreshAll()} className={BTN_SECONDARY}>
            <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} aria-hidden /> Muat ulang
          </button>
        }
      >
        {loading && !lineage && <Spinner label="Memuat lineage dataset..." />}
        {lineage && (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <StatCard label="Total versi" value={formatNumber(versions.length)} />
              <StatCard label="Versi aktif" value={current ? `v${current.version_number}` : "-"} />
              <StatCard label="Baris aktif" value={formatNumber(current?.rows)} />
              <StatCard label="Kolom aktif" value={formatNumber(current?.cols)} />
            </div>
            <div className="mt-4 space-y-2">
              {versions.map((v) => (
                <div key={v.id} className={`surface-chip flex flex-wrap items-center justify-between gap-3 px-4 py-3 ${v.is_current ? "border-cyan-400/25" : ""}`}>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded-full border border-cyan-400/30 bg-cyan-400/10 px-2 py-0.5 text-[11px] font-medium text-cyan-200">v{v.version_number}</span>
                      {v.is_current && (
                        <span className="rounded-full border border-emerald-400/30 bg-emerald-400/10 px-2 py-0.5 text-[10px] text-emerald-300">aktif</span>
                      )}
                      <span className="text-xs font-medium text-slate-200">{eventLabel(v.change_type)}</span>
                      <span className="text-[11px] text-slate-500">{formatDate(v.created_at)}</span>
                    </div>
                    {v.change_summary && <p className="mt-1 text-xs text-slate-400">{v.change_summary}</p>}
                    <p className="mt-1 font-mono text-[10.5px] text-slate-500">
                      sha256 {v.sha256.slice(0, 24)}… · {formatNumber(v.rows)} baris × {formatNumber(v.cols)} kolom
                      {v.parent_version_id ? ` · induk #${v.parent_version_id}` : ""}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => void restoreVersion(v)}
                    disabled={v.is_current || restoringId === v.id}
                    className={`${BTN_SECONDARY} px-2.5 py-1.5 text-xs disabled:cursor-not-allowed disabled:opacity-40`}
                  >
                    {restoringId === v.id ? <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden /> : <RotateCcw className="h-3.5 w-3.5" aria-hidden />}
                    {v.is_current ? "Versi aktif" : "Restore"}
                  </button>
                </div>
              ))}
            </div>
          </>
        )}
      </SectionCard>

      <SectionCard title="Manifest & uji reproduksibilitas" subtitle="Periksa integritas hash file/artefak, lalu replay konfigurasi tersimpan dan bandingkan metrik">
        {manifestError && <div className="mb-3"><ErrorBanner message={manifestError} onClose={() => setManifestError("")} /></div>}
        {loadingManifests && manifests.length === 0 && <Spinner label="Memuat manifest..." />}
        {!loadingManifests && !manifestError && manifests.length === 0 && (
          <EmptyState icon={<Layers className="h-6 w-6" aria-hidden />} title="Belum ada manifest reproduksibilitas">
            Jalankan Auto-ML atau Olah Data pada dataset ini. Manifest berisi konfigurasi, lingkungan, artefak, dan metrik yang dapat diverifikasi.
          </EmptyState>
        )}
        <div className="space-y-3">
          {manifests.map((m) => {
            const verified = verifyResults[m.id];
            const replayed = replayResults[m.id];
            const detail = details[m.id];
            const isBusy = busyId === m.id;
            const cfg = (m.manifest?.config || {}) as Record<string, unknown>;
            const timing = (m.manifest?.timing || {}) as Record<string, unknown>;
            return (
              <article key={m.id} className="rounded-2xl border border-white/[0.07] bg-black/25 p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded-full border border-violet-400/30 bg-violet-400/10 px-2.5 py-0.5 text-[11px] font-medium text-violet-200">
                        {runTypeLabel(m.run_type)}
                      </span>
                      <span className="text-xs text-slate-300">Run #{m.run_id}</span>
                      <span className="text-[11px] text-slate-500">{formatDate(m.created_at)}</span>
                    </div>
                    <p className="mt-1.5 font-mono text-[10.5px] text-slate-500">
                      manifest #{m.id} · sha256 {m.manifest_sha256.slice(0, 24)}…
                      {m.dataset_version_id ? ` · versi dataset #${m.dataset_version_id}` : ""}
                      {typeof timing.duration_ms === "number" ? ` · ${formatNumber(timing.duration_ms, 0)} ms` : ""}
                    </p>
                    {Object.keys(cfg).length > 0 && (
                      <p className="mt-1 text-[11px] text-slate-500">{paramSummary(cfg)}</p>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button type="button" onClick={() => void openDetail(m.id)} disabled={isBusy} className={`${BTN_SECONDARY} px-2.5 py-1.5 text-xs`}>
                      <FileText className="h-3.5 w-3.5" aria-hidden /> {detail ? "Tutup" : "Manifest"}
                    </button>
                    <button type="button" onClick={() => void verifyManifest(m.id)} disabled={isBusy} className={`${BTN_SECONDARY} px-2.5 py-1.5 text-xs`}>
                      {isBusy && busyAction === "verify" ? <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden /> : <ShieldCheck className="h-3.5 w-3.5" aria-hidden />}
                      Periksa integritas
                    </button>
                    {!m.run_type.endsWith("_replay") && (
                      <button type="button" onClick={() => void replayManifest(m.id)} disabled={isBusy} className={`${BTN_PRIMARY} px-2.5 py-1.5 text-xs`}>
                        {isBusy && busyAction === "replay" ? <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden /> : <Play className="h-3.5 w-3.5" aria-hidden />}
                        Replay
                      </button>
                    )}
                  </div>
                </div>

                {verified && (
                  <div className={`mt-3 rounded-xl border px-3 py-2.5 text-xs ${verified.ok ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200" : "border-rose-500/30 bg-rose-500/10 text-rose-200"}`}>
                    <p className="font-medium">
                      {verified.ok
                        ? `Integritas terverifikasi: ${verified.checks.length} pemeriksaan sesuai (${formatDate(verified.checked_at)}).`
                        : `Integritas bermasalah: ${verified.mismatches.length} dari ${verified.checks.length} pemeriksaan tidak sesuai.`}
                    </p>
                    <div className="mt-2">
                      <ManifestChecks checks={verified.checks} />
                    </div>
                  </div>
                )}

                {replayed && (
                  <div className="mt-3 space-y-2 rounded-xl border border-white/[0.08] bg-white/[0.02] p-3">
                    <p className={`text-xs font-medium ${replayed.all_metrics_match ? "text-emerald-300" : "text-amber-300"}`}>
                      {replayed.all_metrics_match
                        ? `Replay cocok: ${replayed.comparison.length} metrik identik dengan run awal.`
                        : replayed.comparison.length === 0
                          ? "Replay selesai, tetapi manifest tidak memiliki metrik numerik untuk dibandingkan."
                          : "Replay selesai, tetapi ada metrik yang berbeda dari run awal."}
                    </p>
                    {replayed.comparison.length > 0 && (
                      <div className="overflow-x-auto rounded-xl border border-white/[0.07]">
                        <table className="w-full min-w-[420px] text-left text-[11px]">
                          <thead className="bg-white/[0.03] text-slate-500">
                            <tr>
                              <th className="px-3 py-2 font-medium">Metrik</th>
                              <th className="px-3 py-2 font-medium">Run awal</th>
                              <th className="px-3 py-2 font-medium">Replay</th>
                              <th className="px-3 py-2 font-medium">Selisih</th>
                            </tr>
                          </thead>
                          <tbody>
                            {replayed.comparison.map((row) => (
                              <tr key={row.metric} className="border-t border-white/[0.05]">
                                <td className="px-3 py-2 text-slate-300">{row.metric}</td>
                                <td className="px-3 py-2 font-mono text-slate-400">{formatNumber(row.original, 6)}</td>
                                <td className="px-3 py-2 font-mono text-slate-400">{formatNumber(row.replay, 6)}</td>
                                <td className={`px-3 py-2 font-mono ${Math.abs(row.delta) <= 1e-6 ? "text-emerald-300" : "text-amber-300"}`}>
                                  {row.delta > 0 ? "+" : ""}{formatNumber(row.delta, 6)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    {replayed.replay_manifest?.manifest_id && (
                      <p className="text-[11px] text-slate-500">
                        Replay disimpan sebagai manifest #{replayed.replay_manifest.manifest_id} (sha256 {String(replayed.replay_manifest.manifest_sha256 || "").slice(0, 16)}…).
                      </p>
                    )}
                    {replayed.note && <p className="text-[11px] text-slate-500">{replayed.note}</p>}
                  </div>
                )}

                {detail && (
                  <pre className="mt-3 max-h-80 overflow-auto rounded-xl border border-white/[0.07] bg-black/40 p-3 text-[11px] leading-relaxed text-slate-300 whitespace-pre-wrap">
                    {detail.markdown}
                  </pre>
                )}
              </article>
            );
          })}
        </div>
      </SectionCard>

      <SectionCard title="Riwayat lineage" subtitle={`${events.length} peristiwa tercatat untuk dataset ini`}>
        {loading && !lineage && <Spinner label="Memuat riwayat lineage..." />}
        {lineage && events.length === 0 && (
          <EmptyState icon={<History className="h-6 w-6" aria-hidden />} title="Belum ada peristiwa lineage" />
        )}
        {lineage && events.length > 0 && (
          <ol className="space-y-2">
            {events.map((event: LineageEvent) => {
              const summary = paramSummary(event.params);
              return (
                <li key={event.id} className="rounded-2xl border border-white/[0.07] border-l-2 border-l-slate-500/50 bg-black/25 p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-200">
                        <GitBranch className="h-3.5 w-3.5 text-cyan-300" aria-hidden />
                        {eventLabel(event.event_type)}
                      </span>
                      {event.version_id && (
                        <span className="rounded-full border border-white/[0.1] bg-white/[0.04] px-2 py-0.5 text-[10px] text-slate-400">
                          versi #{event.version_id}
                        </span>
                      )}
                      {event.source_run_type && (
                        <span className="text-[10.5px] text-slate-500">run {event.source_run_type}{event.source_run_id ? ` #${event.source_run_id}` : ""}</span>
                      )}
                    </div>
                    <span className="text-[11px] text-slate-500">{formatDate(event.created_at)}</span>
                  </div>
                  {event.description && <p className="mt-1.5 text-xs text-slate-400">{event.description}</p>}
                  {summary && <p className="mt-1 text-[11px] text-slate-500">{summary}</p>}
                  {typeof event.rows_after === "number" && (
                    <p className="mt-1 text-[11px] text-slate-500">
                      Baris: {event.rows_before ?? "-"} → {event.rows_after}
                      {typeof event.cols_after === "number" ? ` · Kolom: ${event.cols_before ?? "-"} → ${event.cols_after}` : ""}
                    </p>
                  )}
                </li>
              );
            })}
          </ol>
        )}
      </SectionCard>
    </div>
  );
}
