"use client";

import { FormEvent, useState } from "react";
import { Eye, EyeOff, Loader2, LockKeyhole, LogIn, Sparkles } from "lucide-react";

type Props = {
  onAuthenticated: (expiresAt?: string) => void;
};

export default function LoginScreen({ onAuthenticated }: Props) {
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!password.trim()) {
      setError("Password tidak boleh kosong.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
        cache: "no-store",
      });
      const data = (await res.json()) as { detail?: unknown; expires_at?: string };
      if (!res.ok) {
        const detail = typeof data.detail === "string" ? data.detail : `Login gagal (${res.status}).`;
        setError(detail);
        return;
      }
      onAuthenticated(data.expires_at);
    } catch {
      setError("Tidak dapat menghubungi server Myth AI.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center px-4 py-10 text-slate-100">
      <div className="w-full max-w-md">
        <div className="panel p-7 sm:p-8">
          <div className="flex items-center gap-3">
            <span className="brand-mark h-11 w-11 shrink-0">
              <Sparkles className="h-5 w-5" aria-hidden />
            </span>
            <div>
              <h1 className="text-xl font-semibold tracking-tight text-white">Myth AI</h1>
              <p className="mt-0.5 text-xs text-slate-400">Second Brain × Data Lab</p>
            </div>
          </div>

          <div className="mt-7">
            <h2 className="text-[15px] font-semibold text-slate-50">Masuk ke Myth AI</h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-400">
              Masukkan password admin yang diatur di server. Sesi berlaku sesuai konfigurasi
              <span className="font-mono text-slate-300"> SESSION_DAYS</span>.
            </p>
          </div>

          <form className="mt-5 space-y-4" onSubmit={(event) => void submit(event)}>
            <div>
              <label className="field-label" htmlFor="admin-password">Password admin</label>
              <div className="relative">
                <LockKeyhole className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" aria-hidden />
                <input
                  id="admin-password"
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  className="field pl-9 pr-11"
                  placeholder="••••••••"
                  autoComplete="current-password"
                  autoFocus
                  disabled={loading}
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((value) => !value)}
                  className="absolute right-2 top-1/2 -translate-y-1/2 rounded-lg p-1.5 text-slate-500 transition hover:bg-white/[0.06] hover:text-slate-200"
                  aria-label={showPassword ? "Sembunyikan password" : "Tampilkan password"}
                >
                  {showPassword ? <EyeOff className="h-4 w-4" aria-hidden /> : <Eye className="h-4 w-4" aria-hidden />}
                </button>
              </div>
            </div>

            {error && (
              <div className="rounded-xl border border-rose-400/25 bg-rose-500/[0.08] px-3.5 py-2.5 text-xs leading-relaxed text-rose-200" role="alert">
                {error}
              </div>
            )}

            <button type="submit" disabled={loading} className="btn-primary w-full">
              {loading ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <LogIn className="h-4 w-4" aria-hidden />}
              {loading ? "Memeriksa password..." : "Masuk"}
            </button>
          </form>

          <p className="mt-5 border-t border-white/[0.06] pt-4 text-[11px] leading-relaxed text-slate-500">
            Akses hanya untuk jaringan LAN yang kamu percayai. API internal tetap berada di
            <span className="font-mono text-slate-400"> 127.0.0.1:8000</span> dan tidak diekspos ke perangkat lain.
          </p>
        </div>
      </div>
    </div>
  );
}
