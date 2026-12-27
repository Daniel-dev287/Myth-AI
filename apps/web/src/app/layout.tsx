import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Myth AI — Second Brain & Data Lab",
  description: "Asisten analisis data lokal dengan RAG jurnal, Auto-ML, Olah Data, dan laporan ilmiah.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="id" className="h-full antialiased">
      <body className="min-h-full bg-slate-950 text-slate-100">{children}</body>
    </html>
  );
}
