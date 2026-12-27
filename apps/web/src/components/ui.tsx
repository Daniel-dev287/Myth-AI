"use client";

import { AlertTriangle, CheckCircle2, Info, Loader2 } from "lucide-react";
import type { ReactNode } from "react";
import { CARD, LEVEL_STYLE, type Verification } from "@/lib/api";

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm text-slate-400">
      <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
      {label}
    </span>
  );
}

export function ErrorBanner({ message, onClose }: { message: string; onClose?: () => void }) {
  if (!message) return null;
  return (
    <div className="flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <p className="flex-1 whitespace-pre-wrap">{message}</p>
      {onClose && (
        <button type="button" onClick={onClose} className="text-xs text-rose-300 underline" aria-label="Tutup pesan galat">
          Tutup
        </button>
      )}
    </div>
  );
}

export function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2 rounded-xl border border-sky-500/30 bg-sky-500/10 px-4 py-3 text-sm text-sky-100">
      <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div className="flex-1">{children}</div>
    </div>
  );
}

export function StatCard({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-3">
      <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">{label}</p>
      <p className="mt-1 text-xl font-semibold text-slate-100">{value}</p>
      {hint && <p className="mt-0.5 text-xs text-slate-500">{hint}</p>}
    </div>
  );
}

export function SectionCard({ title, subtitle, actions, children }: { title?: string; subtitle?: string; actions?: ReactNode; children: ReactNode }) {
  return (
    <section className={CARD}>
      {(title || actions) && (
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            {title && <h3 className="text-base font-semibold text-slate-100">{title}</h3>}
            {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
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
    <div className="space-y-1">
      <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${cls}`}>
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
    <div className="flex flex-col items-center justify-center gap-2 rounded-2xl border border-dashed border-slate-800 bg-slate-950/40 px-6 py-10 text-center">
      {icon && <div className="text-slate-500">{icon}</div>}
      <p className="text-sm font-semibold text-slate-300">{title}</p>
      {children && <div className="max-w-lg text-xs leading-relaxed text-slate-500">{children}</div>}
    </div>
  );
}
