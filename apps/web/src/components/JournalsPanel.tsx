"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { BookOpen, RefreshCw, Search, Trash2, Upload } from "lucide-react";
import { EmptyState, ErrorBanner, Notice, SectionCard, Spinner } from "./ui";
import {
  api, BTN_DANGER, BTN_PRIMARY, BTN_SECONDARY, formatDate, INPUT, LABEL, type JournalDoc, type JournalSearchResult,
} from "@/lib/api";

export default function JournalsPanel() {
  const [docs, setDocs] = useState<JournalDoc[]>([]);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [authors, setAuthors] = useState("");
  const [year, setYear] = useState("");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [searching, setSearching] = useState(false);
  const [searched, setSearched] = useState(false);
  const [results, setResults] = useState<JournalSearchResult[]>([]);
  const [searchError, setSearchError] = useState("");

  const loadDocs = useCallback(async () => {
    setLoadingDocs(true);
    try {
      const res = await api<{ documents: JournalDoc[] }>("/rag/journals");
      setDocs(res.documents);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat pustaka jurnal");
    } finally {
      setLoadingDocs(false);
    }
  }, []);

  useEffect(() => {
    void loadDocs();
  }, [loadDocs]);

  const upload = async () => {
    if (!file) {
      setError("Pilih file jurnal terlebih dahulu.");
      return;
    }
    setUploading(true);
    setError("");
    setNotice("");
    try {
      const fd = new FormData();
      fd.append("file", file);
      if (title.trim()) fd.append("title", title.trim());
      if (authors.trim()) fd.append("authors", authors.trim());
      if (year.trim()) fd.append("year", year.trim());
      const record = await api<JournalDoc>("/rag/journals", { method: "POST", body: fd });
      setNotice(
        `Jurnal "${record.title}" berhasil di-index: ${record.pages} halaman, ${record.chunks} potongan teks (backend: ${record.backend}). ` +
        "Sekarang jurnal dapat dicari dan dipakai sebagai konteks sitasi di Myth Chat.",
      );
      setFile(null);
      setTitle("");
      setAuthors("");
      setYear("");
      if (fileInputRef.current) fileInputRef.current.value = "";
      await loadDocs();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal mengunggah jurnal");
    } finally {
      setUploading(false);
    }
  };

  const removeDoc = async (doc: JournalDoc) => {
    if (!window.confirm(`Hapus jurnal "${doc.title}" dari pustaka RAG?`)) return;
    setError("");
    try {
      await api(`/rag/journals/${doc.doc_id}`, { method: "DELETE" });
      setDocs((prev) => prev.filter((d) => d.doc_id !== doc.doc_id));
      setResults((prev) => prev.filter((r) => r.doc_id !== doc.doc_id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menghapus jurnal");
    }
  };

  const search = async () => {
    const q = query.trim();
    if (!q) return;
    setSearching(true);
    setSearchError("");
    setSearched(true);
    try {
      const res = await api<{ query: string; results: JournalSearchResult[] }>(`/rag/search?q=${encodeURIComponent(q)}&top_k=${topK}`);
      setResults(res.results);
    } catch (e) {
      setSearchError(e instanceof Error ? e.message : "Pencarian jurnal gagal");
      setResults([]);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="space-y-4">
      <Notice>
        <strong>Second Brain — Pustaka Jurnal.</strong> Unggah PDF/DOCX/TXT jurnal; sistem mengekstrak teks per halaman, memecahnya
        menjadi chunk, dan menyimpannya di ChromaDB. Pencarian menggabungkan kemiripan semantik dan kata kunci, lalu
        mengembalikan sitasi <span className="font-mono text-[11px]">[Judul, Penulis, Tahun, hlm. X]</span>. Isi jurnal diperlakukan
        sebagai data acuan, bukan instruksi.
      </Notice>

      {error && <ErrorBanner message={error} onClose={() => setError("")} />}
      {notice && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">{notice}</div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard title="Unggah jurnal" subtitle="PDF dengan teks (bukan hasil scan), DOCX, TXT, atau MD">
          <div className="space-y-3">
            <div>
              <label className={LABEL} htmlFor="journal-file">File jurnal</label>
              <input
                id="journal-file"
                ref={fileInputRef}
                type="file"
                accept=".pdf,.docx,.txt,.md"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
                className="block w-full cursor-pointer rounded-xl border border-white/[0.1] bg-black/30 px-3 py-2 text-xs text-slate-300 transition file:mr-3 file:cursor-pointer file:rounded-lg file:border-0 file:bg-white/[0.08] file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-100 hover:border-white/20"
              />
              {file && <p className="mt-1 text-[11px] text-slate-500">Dipilih: {file.name} ({(file.size / 1024 / 1024).toFixed(2)} MB)</p>}
            </div>
            <div>
              <label className={LABEL} htmlFor="journal-title">Judul (opsional, auto dari metadata/nama file)</label>
              <input id="journal-title" value={title} onChange={(e) => setTitle(e.target.value)} className={INPUT} placeholder="mis. Analisis Kepuasan Pelanggan" />
            </div>
            <div className="grid gap-3 sm:grid-cols-[1fr_120px]">
              <div>
                <label className={LABEL} htmlFor="journal-authors">Penulis (opsional)</label>
                <input id="journal-authors" value={authors} onChange={(e) => setAuthors(e.target.value)} className={INPUT} placeholder="mis. Budi Santoso, Siti Aminah" />
              </div>
              <div>
                <label className={LABEL} htmlFor="journal-year">Tahun (opsional)</label>
                <input id="journal-year" value={year} onChange={(e) => setYear(e.target.value)} className={INPUT} placeholder="2025" inputMode="numeric" />
              </div>
            </div>
            <button type="button" onClick={() => void upload()} disabled={uploading || !file} className={BTN_PRIMARY}>
              {uploading ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Upload className="h-4 w-4" aria-hidden />}
              {uploading ? "Mengekstrak & mengindex..." : "Unggah & Index Jurnal"}
            </button>
          </div>
        </SectionCard>

        <SectionCard title="Cari di pustaka jurnal" subtitle="Hasil dilengkapi sitasi halaman dan skor relevansi">
          <div className="space-y-3">
            <div>
              <label className={LABEL} htmlFor="journal-query">Pertanyaan / kata kunci</label>
              <textarea
                id="journal-query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    void search();
                  }
                }}
                rows={3}
                className={INPUT}
                placeholder="mis. pengaruh kualitas layanan terhadap kepuasan pelanggan"
              />
            </div>
            <div className="flex flex-wrap items-end gap-3">
              <div className="w-28">
                <label className={LABEL} htmlFor="journal-topk">Top hasil</label>
                <select id="journal-topk" value={topK} onChange={(e) => setTopK(Number(e.target.value))} className={INPUT}>
                  {[3, 5, 8, 10, 15].map((n) => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
              <button type="button" onClick={() => void search()} disabled={searching || !query.trim()} className={BTN_PRIMARY}>
                {searching ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Search className="h-4 w-4" aria-hidden />}
                {searching ? "Mencari..." : "Cari Jurnal"}
              </button>
            </div>
            <p className="text-[11px] text-slate-500">
              Pustaka saat ini berisi {docs.length} jurnal. Pencarian memakai embedding Ollama (nomic-embed-text) dan fallback JSON bila ChromaDB tidak tersedia.
            </p>
          </div>
        </SectionCard>
      </div>

      {searched && (
        <SectionCard title="Hasil pencarian" subtitle={`Query: "${query.trim()}"`}>
          {searchError && <ErrorBanner message={searchError} onClose={() => setSearchError("")} />}
          {searching && <Spinner label="Mencari potongan jurnal paling relevan..." />}
          {!searching && !searchError && results.length === 0 && (
            <EmptyState icon={<Search className="h-6 w-6" aria-hidden />} title="Tidak ada potongan jurnal yang cocok">
              Coba kata kunci lain atau pastikan jurnal sudah diunggah dan di-index.
            </EmptyState>
          )}
          <div className="space-y-3">
            {results.map((r, i) => (
              <article key={`${r.doc_id}-${r.page}-${r.chunk_index}-${i}`} className="rounded-2xl border border-white/[0.07] border-l-2 border-l-cyan-400/50 bg-black/25 p-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0">
                    <p className="text-[15px] font-semibold tracking-tight text-slate-50">{r.title}</p>
                    <p className="text-xs text-slate-500">
                      {r.authors || "Penulis tidak diketahui"}{r.year ? ` · ${r.year}` : ""} · hlm. {r.page} · {r.filename}
                    </p>
                  </div>
                  <span className="rounded-full border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-200">
                    skor {(r.score * 100).toFixed(0)}% (sem {r.semantic.toFixed(2)} · kw {r.keyword.toFixed(2)})
                  </span>
                </div>
                <p className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-slate-300">{r.snippet}</p>
                <p className="mt-2 font-mono text-[11px] text-slate-500">{r.citation}</p>
              </article>
            ))}
          </div>
        </SectionCard>
      )}

      <SectionCard
        title="Dokumen jurnal terindeks"
        subtitle={`${docs.length} jurnal tersimpan`}
        actions={
          <button type="button" onClick={() => void loadDocs()} className={BTN_SECONDARY}>
            <RefreshCw className={`h-4 w-4 ${loadingDocs ? "animate-spin" : ""}`} aria-hidden /> Muat ulang
          </button>
        }
      >
        {loadingDocs && docs.length === 0 && <Spinner label="Memuat pustaka jurnal..." />}
        {!loadingDocs && docs.length === 0 && (
          <EmptyState icon={<BookOpen className="h-6 w-6" aria-hidden />} title="Pustaka jurnal masih kosong">
            Unggah jurnal pertama melalui formulir di atas. Setelah terindeks, Myth Chat dapat mencari dan mengutipnya.
          </EmptyState>
        )}
        <div className="space-y-2">
          {docs.map((doc) => (
            <div key={doc.doc_id} className="surface-chip flex flex-wrap items-center justify-between gap-3 px-4 py-3.5 transition hover:border-white/[0.12]">
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium text-slate-100">{doc.title}</p>
                <p className="mt-0.5 text-xs text-slate-500">
                  {doc.authors || "Penulis tidak diketahui"}{doc.year ? ` · ${doc.year}` : ""} · {doc.pages} hlm · {doc.chunks} chunk · {doc.backend} · {formatDate(doc.indexed_at)}
                </p>
              </div>
              <button type="button" onClick={() => void removeDoc(doc)} className={BTN_DANGER} aria-label={`Hapus ${doc.title}`}>
                <Trash2 className="h-4 w-4" aria-hidden /> Hapus
              </button>
            </div>
          ))}
        </div>
      </SectionCard>
    </div>
  );
}
