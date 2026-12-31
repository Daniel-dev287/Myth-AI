"use client";

import { AlertTriangle, CheckCircle2, Info, Loader2, Wrench } from "lucide-react";
import type { ReactNode } from "react";
import {
  CARD, CLAIM_STATUS_STYLE, LEVEL_STYLE, UNCERTAINTY_STYLE, FriendlyApiError,
  type ClaimItem, type FriendlyErrorInfo, type Verification,
} from "@/lib/api";

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm text-slate-400">
      <Loader2 className="h-4 w-4 animate-spin text-cyan-300" aria-hidden />
      {label}
    </span>
  );
}

export function ErrorBanner({ message, onClose }: { message: string; onClose?: () => void }) {
  if (!message) return null;
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-rose-400/25 bg-rose-500/[0.08] px-4 py-3 text-sm text-rose-200">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-300" aria-hidden />
      <p className="flex-1 whitespace-pre-wrap leading-relaxed">{message}</p>
      {onClose && (
        <button type="button" onClick={onClose} className="shrink-0 text-xs text-rose-300 underline underline-offset-2 hover:text-rose-100" aria-label="Tutup pesan galat">
          Tutup
        </button>
      )}
    </div>
  );
}

export function FriendlyError({ error, onClose, onAutoFix, fixing }: {
  error: Error | string | null;
  onClose?: () => void;
  onAutoFix?: (fixes: NonNullable<FriendlyErrorInfo["fixes"]>) => void;
  fixing?: boolean;
}) {
  if (!error) return null;
  const message = typeof error === "string" ? error : error.message;
  const info = error instanceof FriendlyApiError ? error.friendly : null;
  const fixes = info?.fixes ?? [];
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-rose-400/25 bg-rose-500/[0.08] px-4 py-3 text-sm text-rose-200">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-300" aria-hidden />
      <div className="flex-1 space-y-2">
        <p className="whitespace-pre-wrap leading-relaxed">{message}</p>
        {info?.suggestion && (
          <p className="leading-relaxed text-slate-300">
            <span className="font-medium text-slate-100">Saran: </span>{info.suggestion}
          </p>
        )}
        {fixes.length > 0 && onAutoFix && (
          <button
            type="button"
            disabled={fixing}
            onClick={() => onAutoFix(fixes)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-300/30 bg-rose-400/10 px-3 py-1.5 text-xs font-medium text-rose-100 transition hover:bg-rose-400/20 disabled:opacity-50"
          >
            <Wrench className="h-3.5 w-3.5" aria-hidden />
            {fixing ? "Menerapkan perbaikan..." : "Perbaiki otomatis"}
          </button>
        )}
      </div>
      {onClose && (
        <button type="button" onClick={onClose} className="shrink-0 text-xs text-rose-300 underline underline-offset-2 hover:text-rose-100" aria-label="Tutup pesan galat">
          Tutup
        </button>
      )}
    </div>
  );
}

export function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-white/[0.07] bg-white/[0.03] px-4 py-3 text-sm leading-relaxed text-slate-300">
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-300" aria-hidden />
      <div className="flex-1">{children}</div>
    </div>
  );
}

export function StatCard({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="stat-tile">
      <p className="text-[10.5px] font-semibold uppercase tracking-[0.12em] text-slate-500">{label}</p>
      <p className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-50 tabular-nums">{value}</p>
      {hint && <p className="mt-1 truncate text-[11px] text-slate-500" title={hint}>{hint}</p>}
    </div>
  );
}

export function SectionCard({ title, subtitle, actions, children }: { title?: string; subtitle?: string; actions?: ReactNode; children: ReactNode }) {
  return (
    <section className={CARD}>
      {(title || actions) && (
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            {title && <h3 className="text-[15px] font-semibold tracking-tight text-slate-50">{title}</h3>}
            {subtitle && <p className="mt-1 text-xs leading-relaxed text-slate-400">{subtitle}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function ClaimBadge({ claim }: { claim: ClaimItem }) {
  const cls = CLAIM_STATUS_STYLE[claim.status] || CLAIM_STATUS_STYLE.belum_cukup_bukti;
  return (
    <span className={`inline-flex shrink-0 items-center rounded-full border px-2 py-0.5 text-[10px] font-medium ${cls}`}>
      {claim.status_label || claim.status}
    </span>
  );
}

export function VerificationBadge({ verification, showClaims = true }: { verification?: Verification | null; showClaims?: boolean }) {
  if (!verification) return null;
  const level = verification.level || "perlu ditinjau";
  const cls = LEVEL_STYLE[level] || LEVEL_STYLE["perlu ditinjau"];
  const pct = Math.round((verification.ratio ?? 0) * 100);
  const Icon = level === "tinggi" ? CheckCircle2 : AlertTriangle;
  const summary = verification.claim_summary;
  const uncertainty = summary?.uncertainty_level || verification.uncertainty_level || "";
  const uncertaintyCls = UNCERTAINTY_STYLE[uncertainty] || UNCERTAINTY_STYLE.belum_cukup_bukti;
  const claims = verification.claims || [];
  const hasClaimData = Boolean(summary && summary.total > 0) || claims.length > 0;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${cls}`}>
          <Icon className="h-3.5 w-3.5" aria-hidden />
          Verifikasi angka: {level} ({pct}% didukung, {verification.supported}/{verification.total})
        </span>
        {hasClaimData && summary && (
          <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${uncertaintyCls}`}>
            Klaim: {summary.uncertainty_label || uncertainty} · {summary.didukung ?? 0}/{summary.total} didukung
            {summary.tidak_didukung > 0 ? ` · ${summary.tidak_didukung} tidak didukung` : ""}
          </span>
        )}
      </div>
      {verification.unsupported?.length > 0 && (
        <p className="text-[11px] text-slate-500">
          Angka belum ada di bukti tool: {verification.unsupported.slice(0, 12).join(", ")}
        </p>
      )}
      {verification.claim_error && (
        <p className="text-[11px] text-amber-300">Verifikasi klaim tidak lengkap: {verification.claim_error}</p>
      )}
      {showClaims && claims.length > 0 && (
        <details className="rounded-xl border border-white/[0.07] bg-black/20 px-3 py-2 text-[11px] text-slate-400">
          <summary className="cursor-pointer select-none font-medium text-slate-300">
            Rincian verifikasi klaim &amp; sitasi ({claims.length} klaim
            {verification.citation_checks?.length ? `, ${verification.citation_checks.length} sitasi` : ""})
          </summary>
          <div className="mt-2 space-y-2">
            {claims.map((claim, idx) => (
              <div key={`${idx}-${claim.text.slice(0, 24)}`} className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2.5">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <p className="min-w-0 flex-1 leading-relaxed text-slate-300">{claim.text}</p>
                  <ClaimBadge claim={claim} />
                </div>
                <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[10.5px] text-slate-500">
                  {claim.section && <span>Bagian: {claim.section}</span>}
                  {typeof claim.numeric_ok === "boolean" && (
                    <span className={claim.numeric_ok ? "text-emerald-300" : "text-rose-300"}>
                      Angka: {claim.numeric_ok ? "sesuai bukti" : "belum sesuai bukti"}
                    </span>
                  )}
                  {typeof claim.confidence === "number" && <span>Keyakinan: {Math.round(claim.confidence * 100)}%</span>}
                  {claim.evidence_kind && <span>Jenis bukti: {claim.evidence_kind}</span>}
                </div>
                {claim.citations && claim.citations.length > 0 && (
                  <ul className="mt-1.5 space-y-1 text-[10.5px] text-slate-500">
                    {claim.citations.map((c, ci) => (
                      <li key={`${ci}-${c.raw}`}>
                        Sitasi [{c.raw}]: {c.status}
                        {c.title ? ` → ${c.title}` : ""}
                        {typeof c.match_score === "number" ? ` (kecocokan ${(c.match_score * 100).toFixed(0)}%)` : ""}
                      </li>
                    ))}
                  </ul>
                )}
                {claim.evidence && claim.evidence.length > 0 && (
                  <div className="mt-1.5 space-y-1.5">
                    {claim.evidence.slice(0, 2).map((ev, ei) => (
                      <blockquote key={`${ei}-${ev.doc_id}`} className="border-l-2 border-cyan-400/40 pl-2 text-[10.5px] leading-relaxed text-slate-400">
                        “{ev.quote.slice(0, 260)}{ev.quote.length > 260 ? "…" : ""}”
                        <span className="mt-0.5 block text-slate-500">
                          {ev.doc_title || ev.doc_id || "Bukti tersimpan"}{ev.page ? ` · hlm. ${ev.page}` : ""}
                        </span>
                      </blockquote>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

export function EmptyState({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2.5 rounded-2xl border border-dashed border-white/[0.09] bg-white/[0.015] px-6 py-12 text-center">
      {icon && (
        <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-white/[0.08] bg-white/[0.04] text-cyan-300">
          {icon}
        </div>
      )}
      <p className="text-sm font-semibold tracking-tight text-slate-200">{title}</p>
      {children && <div className="max-w-lg text-xs leading-relaxed text-slate-500">{children}</div>}
    </div>
  );
}
