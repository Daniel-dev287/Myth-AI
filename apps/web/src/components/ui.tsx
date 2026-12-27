"use client";

import { AlertTriangle, CheckCircle2, Info, Loader2 } from "lucide-react";
import type { ReactNode } from "react";
import { CARD, LEVEL_STYLE, type Verification } from "@/lib/api";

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

export function VerificationBadge({ verification }: { verification?: Verification | null }) {
  if (!verification) return null;
  const level = verification.level || "perlu ditinjau";
  const cls = LEVEL_STYLE[level] || LEVEL_STYLE["perlu ditinjau"];
  const pct = Math.round((verification.ratio ?? 0) * 100);
  const Icon = level === "tinggi" ? CheckCircle2 : AlertTriangle;
  return (
    <div className="space-y-1.5">
      <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${cls}`}>
        <Icon className="h-3.5 w-3.5" aria-hidden />
        Verifikasi angka: {level} ({pct}% didukung, {verification.supported}/{verification.total})
      </span>
      {verification.unsupported?.length > 0 && (
        <p className="text-[11px] text-slate-500">
          Angka belum ada di bukti tool: {verification.unsupported.slice(0, 12).join(", ")}
        </p>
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
