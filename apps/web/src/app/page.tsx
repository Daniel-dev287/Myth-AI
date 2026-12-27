const modules = [
  { name: "Myth Chat", desc: "Orkestrator tool gabungan: analisis data, RAG jurnal, memori, web aman, dan sandbox Python." },
  { name: "Second Brain", desc: "Pustaka jurnal dengan sitasi halaman, memori jangka panjang, riwayat percakapan, dan pencarian semantik." },
  { name: "Data Lab", desc: "Profil data, grafik, Auto-ML dengan model card, Olah Data/Refinery, dan laporan DOCX + PDF." },
];

export default function Home() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col justify-center gap-10 px-6 py-16">
      <header className="space-y-3">
        <p className="text-sm font-medium uppercase tracking-[0.3em] text-cyan-400">Local-first AI Workbench</p>
        <h1 className="text-4xl font-semibold tracking-tight sm:text-6xl">Myth AI</h1>
        <p className="max-w-2xl text-slate-300">
          Gabungan Second Brain dan Data Lab: analisis data yang terverifikasi, Auto-ML dengan penjelasan ilmiah,
          dan RAG jurnal lengkap dengan sitasi. Model lokal Ollama dan 9Router/OpenRouter dapat dipilih setara.
        </p>
      </header>
      <section className="grid gap-4 sm:grid-cols-3">
        {modules.map((m) => (
          <article key={m.name} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
            <h2 className="mb-2 text-lg font-semibold text-white">{m.name}</h2>
            <p className="text-sm leading-relaxed text-slate-400">{m.desc}</p>
          </article>
        ))}
      </section>
      <footer className="text-xs text-slate-500">
        Fase 0–1 selesai: monorepo, engine Python (FastAPI), RAG jurnal, MySQL, dan provider LLM. UI lengkap menyusul di Fase 3.
      </footer>
    </main>
  );
}
