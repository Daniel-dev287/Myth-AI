"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  BookOpen, FileText, Quote, RefreshCw, Save, Search, ShieldCheck, Trash2, Upload,
} from "lucide-react";
import { EmptyState, ErrorBanner, Notice, SectionCard, Spinner, VerificationBadge } from "./ui";
import {
  api, BTN_DANGER, BTN_PRIMARY, BTN_SECONDARY, formatDate, INPUT, LABEL, type DatasetItem,
  type EvidenceSnippet, type JournalDetail, type JournalDoc, type JournalSearchResult, type Verification,
} from "@/lib/api";

type ViewMode = "library" | "verify" | "evidence";

const META_FIELDS: { key: keyof JournalDoc; label: string; placeholder: string }[] = [
  { key: "title", label: "Judul", placeholder: "Judul jurnal" },
  { key: "authors", label: "Penulis", placeholder: "Budi Santoso, Siti Aminah" },
  { key: "year", label: "Tahun", placeholder: "2025" },
  { key: "doi", label: "DOI", placeholder: "10.1234/abcd.2025" },
  { key: "journal", label: "Nama jurnal", placeholder: "Jurnal Riset Manajemen" },
  { key: "volume", label: "Volume", placeholder: "12" },
  { key: "issue", label: "Nomor", placeholder: "3" },
  { key: "page_range", label: "Rentang halaman", placeholder: "101-115" },
  { key: "url", label: "URL", placeholder: "https://..." },
];

function metaFormFrom(doc: JournalDoc): Record<string, string> {
  const out: Record<string, string> = {};
  for (const f of META_FIELDS) out[f.key as string] = String(doc[f.key] || "");
  out.abstract = String(doc.abstract || "");
  return out;
}

function truncate(text: string, max = 220): string {
  const clean = (text || "").replace(/\s+/g, " ").trim();
  return clean.length > max ? `${clean.slice(0, max)}…` : clean;
}

export default function JournalsPanel() {
  const [view, setView] = useState<ViewMode>("library");
  const [docs, setDocs] = useState<JournalDoc[]>([]);
  const [showVersions, setShowVersions] = useState(false);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [authors, setAuthors] = useState("");
  const [year, setYear] = useState("");
  const [doi, setDoi] = useState("");
  const [journal, setJournal] = useState("");
  const [volume, setVolume] = useState("");
  const [issue, setIssue] = useState("");
  const [pageRange, setPageRange] = useState("");
  const [url, setUrl] = useState("");
  const [abstract, setAbstract] = useState("");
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
  const [savingEvidence, setSavingEvidence] = useState<string>("");

  const [detail, setDetail] = useState<JournalDetail | null>(null);
  const [detailId, setDetailId] = useState("");
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [editMeta, setEditMeta] = useState<Record<string, string>>({});
  const [savingMeta, setSavingMeta] = useState(false);

  const [verifyText, setVerifyText] = useState("");
  const [verifyDataset, setVerifyDataset] = useState("");
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<Verification | null>(null);
  const [verifyError, setVerifyError] = useState("");

  const [evidence, setEvidence] = useState<EvidenceSnippet[]>([]);
  const [loadingEvidence, setLoadingEvidence] = useState(false);
  const [evDocId, setEvDocId] = useState("");
  const [evQuote, setEvQuote] = useState("");
  const [evPage, setEvPage] = useState("");
  const [evSection, setEvSection] = useState("");
  const [evNote, setEvNote] = useState("");
  const [evTags, setEvTags] = useState("");
  const [savingManualEvidence, setSavingManualEvidence] = useState(false);

  const loadDocs = useCallback(async () => {
    setLoadingDocs(true);
    try {
      const res = await api<{ documents: JournalDoc[] }>("/rag/journals?include_versions=true");
      setDocs(res.documents);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat pustaka jurnal");
    } finally {
      setLoadingDocs(false);
    }
  }, []);

  const loadEvidence = useCallback(async () => {
    setLoadingEvidence(true);
    try {
      const res = await api<{ snippets: EvidenceSnippet[] }>("/rag/evidence");
      setEvidence(res.snippets);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat bukti tersimpan");
    } finally {
      setLoadingEvidence(false);
    }
  }, []);

  useEffect(() => {
    void loadDocs();
  }, [loadDocs]);

  useEffect(() => {
    if (view !== "evidence") return;
    void loadEvidence();
  }, [view, loadEvidence]);

  useEffect(() => {
    if (view !== "verify" || datasets.length > 0) return;
    api<{ datasets: DatasetItem[] }>("/datasets")
      .then((res) => setDatasets(res.datasets))
      .catch(() => setDatasets([]));
  }, [view, datasets.length]);

  const visibleDocs = showVersions ? docs : docs.filter((d) => d.is_current !== false);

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
      const fields: [string, string][] = [
        ["title", title], ["authors", authors], ["year", year], ["doi", doi], ["journal", journal],
        ["volume", volume], ["issue", issue], ["page_range", pageRange], ["url", url], ["abstract", abstract],
      ];
      for (const [key, value] of fields) if (value.trim()) fd.append(key, value.trim());
      const record = await api<JournalDoc>("/rag/journals", { method: "POST", body: fd });
      if (record.duplicate) {
        setNotice(
          `File identik sudah ada di pustaka: "${record.title}" (versi ${record.version || 1}). Metadata tidak diduplikasi.`,
        );
      } else {
        const versionNote = (record.version || 1) > 1
          ? ` Versi ${record.version} disimpan; versi lama ditandai bukan current.`
          : "";
        setNotice(
          `Jurnal "${record.title}" berhasil di-index: ${record.pages} halaman, ${record.chunks} potongan teks (backend: ${record.backend}).${versionNote} ` +
          "Sekarang jurnal dapat dicari, dikutip, dan dipakai sebagai bukti verifikasi klaim.",
        );
      }
      setFile(null);
      setTitle("");
      setAuthors("");
      setYear("");
      setDoi("");
      setJournal("");
      setVolume("");
      setIssue("");
      setPageRange("");
      setUrl("");
      setAbstract("");
      if (fileInputRef.current) fileInputRef.current.value = "";
      await loadDocs();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal mengunggah jurnal");
    } finally {
      setUploading(false);
    }
  };

  const openDetail = async (docId: string) => {
    if (detailId === docId && detail) {
      setDetailId("");
      setDetail(null);
      return;
    }
    setDetailId(docId);
    setLoadingDetail(true);
    setError("");
    try {
      const res = await api<JournalDetail>(`/rag/journals/${docId}`);
      setDetail(res);
      setEditMeta(metaFormFrom(res.document));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat detail jurnal");
      setDetail(null);
    } finally {
      setLoadingDetail(false);
    }
  };

  const saveMetadata = async () => {
    if (!detail) return;
    setSavingMeta(true);
    setError("");
    try {
      const updated = await api<JournalDoc>(`/rag/journals/${detail.document.doc_id}`, {
        method: "PATCH",
        body: JSON.stringify(editMeta),
      });
      setDetail({ ...detail, document: updated });
      setNotice(`Metadata "${updated.title}" diperbarui.`);
      await loadDocs();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memperbarui metadata");
    } finally {
      setSavingMeta(false);
    }
  };

  const removeDoc = async (doc: JournalDoc, allVersions = false) => {
    const label = allVersions ? `SEMUA versi jurnal "${doc.title}"` : `jurnal "${doc.title}"`;
    if (!window.confirm(`Hapus ${label} dari pustaka RAG?`)) return;
    setError("");
    try {
      await api(`/rag/journals/${doc.doc_id}${allVersions ? "?all_versions=true" : ""}`, { method: "DELETE" });
      setDocs((prev) => prev.filter((d) => d.doc_id !== doc.doc_id));
      setResults((prev) => prev.filter((r) => r.doc_id !== doc.doc_id));
      if (detailId === doc.doc_id) {
        setDetailId("");
        setDetail(null);
      }
      await loadDocs();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menghapus jurnal");
    }
  };

  const saveEvidence = async (payload: {
    doc_id?: string; chunk_id?: string; page?: number; section?: string; quote: string; note?: string; tags?: string[];
  }, key: string) => {
    setSavingEvidence(key);
    setError("");
    try {
      await api<EvidenceSnippet>("/rag/evidence", { method: "POST", body: JSON.stringify(payload) });
      setNotice("Kutipan disimpan sebagai bukti riset. Lihat tab Bukti Tersimpan.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menyimpan bukti");
    } finally {
      setSavingEvidence("");
    }
  };

  const saveManualEvidence = async () => {
    if (!evQuote.trim()) {
      setError("Kutipan bukti tidak boleh kosong.");
      return;
    }
    setSavingManualEvidence(true);
    setError("");
    try {
      await api<EvidenceSnippet>("/rag/evidence", {
        method: "POST",
        body: JSON.stringify({
          doc_id: evDocId || undefined,
          quote: evQuote.trim(),
          page: evPage ? Number(evPage) : undefined,
          section: evSection.trim() || undefined,
          note: evNote.trim() || undefined,
          tags: evTags.split(",").map((t) => t.trim()).filter(Boolean),
        }),
      });
      setEvQuote("");
      setEvPage("");
      setEvSection("");
      setEvNote("");
      setEvTags("");
      setNotice("Bukti manual berhasil disimpan.");
      await loadEvidence();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menyimpan bukti manual");
    } finally {
      setSavingManualEvidence(false);
    }
  };

  const removeEvidence = async (item: EvidenceSnippet) => {
    if (!window.confirm("Hapus bukti tersimpan ini?")) return;
    setError("");
    try {
      await api(`/rag/evidence/${item.id}`, { method: "DELETE" });
      setEvidence((prev) => prev.filter((e) => e.id !== item.id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menghapus bukti");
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

  const verifyClaims = async () => {
    const text = verifyText.trim();
    if (!text) {
      setVerifyError("Masukkan teks atau klaim yang akan diverifikasi.");
      return;
    }
    setVerifying(true);
    setVerifyError("");
    try {
      const res = await api<Verification>("/research/verify", {
        method: "POST",
        body: JSON.stringify({ text, dataset_id: verifyDataset || undefined }),
      });
      setVerifyResult(res);
    } catch (e) {
      setVerifyError(e instanceof Error ? e.message : "Verifikasi klaim gagal");
      setVerifyResult(null);
    } finally {
      setVerifying(false);
    }
  };

  const viewButton = (id: ViewMode, label: string, Icon: typeof BookOpen) => (
    <button
      key={id}
      type="button"
      onClick={() => setView(id)}
      className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
        view === id
          ? "border-cyan-400/30 bg-cyan-400/10 text-cyan-200"
          : "border-white/[0.08] bg-white/[0.02] text-slate-400 hover:text-slate-200"
      }`}
    >
      <Icon className="h-3.5 w-3.5" aria-hidden /> {label}
    </button>
  );

  return (
    <div className="space-y-4">
      <Notice>
        <strong>Second Brain — Research Intelligence.</strong> Kelola pustaka jurnal dengan metadata bibliografi (DOI, jurnal,
        volume, nomor, halaman), versi dokumen, dan bukti kutipan. Sistem mengekstrak teks per halaman, memecah per bagian,
        lalu memakai embedding leksikal lokal untuk pencarian. Verifikasi klaim menandai klaim yang didukung bukti, sitasi
        yang tidak ditemukan, dan angka yang belum sesuai bukti tool.
      </Notice>

      <div className="flex flex-wrap gap-2">
        {viewButton("library", "Pustaka & Pencarian", BookOpen)}
        {viewButton("verify", "Verifikasi Klaim & Sitasi", ShieldCheck)}
        {viewButton("evidence", `Bukti Tersimpan (${evidence.length || "…"})`, Quote)}
      </div>

      {error && <ErrorBanner message={error} onClose={() => setError("")} />}
      {notice && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">{notice}</div>
      )}

      {view === "library" && (
        <>
          <div className="grid gap-4 lg:grid-cols-2">
            <SectionCard title="Unggah jurnal" subtitle="PDF dengan teks (bukan hasil scan), DOCX, TXT, atau MD. DOI sama → versi baru.">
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
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label className={LABEL} htmlFor="journal-title">Judul (opsional)</label>
                    <input id="journal-title" value={title} onChange={(e) => setTitle(e.target.value)} className={INPUT} placeholder="Analisis Kepuasan Pelanggan" />
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="journal-doi">DOI (opsional)</label>
                    <input id="journal-doi" value={doi} onChange={(e) => setDoi(e.target.value)} className={INPUT} placeholder="10.1234/abcd.2025" />
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="journal-authors">Penulis (opsional)</label>
                    <input id="journal-authors" value={authors} onChange={(e) => setAuthors(e.target.value)} className={INPUT} placeholder="Budi Santoso, Siti Aminah" />
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="journal-year">Tahun (opsional)</label>
                    <input id="journal-year" value={year} onChange={(e) => setYear(e.target.value)} className={INPUT} placeholder="2025" inputMode="numeric" />
                  </div>
                </div>
                <details className="rounded-xl border border-white/[0.07] bg-black/20 px-3 py-2">
                  <summary className="cursor-pointer select-none text-xs font-medium text-slate-300">
                    Metadata bibliografi lanjutan (jurnal, volume, nomor, halaman, URL, abstrak)
                  </summary>
                  <div className="mt-3 space-y-3">
                    <div className="grid gap-3 sm:grid-cols-2">
                      <div>
                        <label className={LABEL} htmlFor="journal-name">Nama jurnal</label>
                        <input id="journal-name" value={journal} onChange={(e) => setJournal(e.target.value)} className={INPUT} placeholder="Jurnal Riset Manajemen" />
                      </div>
                      <div>
                        <label className={LABEL} htmlFor="journal-url">URL</label>
                        <input id="journal-url" value={url} onChange={(e) => setUrl(e.target.value)} className={INPUT} placeholder="https://doi.org/..." />
                      </div>
                    </div>
                    <div className="grid gap-3 sm:grid-cols-3">
                      <div>
                        <label className={LABEL} htmlFor="journal-volume">Volume</label>
                        <input id="journal-volume" value={volume} onChange={(e) => setVolume(e.target.value)} className={INPUT} placeholder="12" />
                      </div>
                      <div>
                        <label className={LABEL} htmlFor="journal-issue">Nomor</label>
                        <input id="journal-issue" value={issue} onChange={(e) => setIssue(e.target.value)} className={INPUT} placeholder="3" />
                      </div>
                      <div>
                        <label className={LABEL} htmlFor="journal-pages">Rentang halaman</label>
                        <input id="journal-pages" value={pageRange} onChange={(e) => setPageRange(e.target.value)} className={INPUT} placeholder="101-115" />
                      </div>
                    </div>
                    <div>
                      <label className={LABEL} htmlFor="journal-abstract">Abstrak</label>
                      <textarea id="journal-abstract" value={abstract} onChange={(e) => setAbstract(e.target.value)} rows={3} className={INPUT} placeholder="Ringkasan abstrak jurnal (opsional)" />
                    </div>
                  </div>
                </details>
                <button type="button" onClick={() => void upload()} disabled={uploading || !file} className={BTN_PRIMARY}>
                  {uploading ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Upload className="h-4 w-4" aria-hidden />}
                  {uploading ? "Mengekstrak & mengindex..." : "Unggah & Index Jurnal"}
                </button>
              </div>
            </SectionCard>

            <SectionCard title="Cari di pustaka jurnal" subtitle="Hasil dilengkapi sitasi halaman, DOI, versi, dan tombol simpan bukti">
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
                  Pustaka saat ini berisi {visibleDocs.length} jurnal aktif ({docs.length} total termasuk versi lama). Pencarian memakai embedding leksikal lokal dan fallback JSON bila ChromaDB tidak tersedia.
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
                {results.map((r, i) => {
                  const key = `${r.doc_id}-${r.page}-${r.chunk_index}-${i}`;
                  return (
                    <article key={key} className="rounded-2xl border border-white/[0.07] border-l-2 border-l-cyan-400/50 bg-black/25 p-4">
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="min-w-0">
                          <p className="text-[15px] font-semibold tracking-tight text-slate-50">{r.title}</p>
                          <p className="text-xs text-slate-500">
                            {r.authors || "Penulis tidak diketahui"}{r.year ? ` · ${r.year}` : ""} · hlm. {r.page} · versi {r.version || 1} · {r.filename}
                          </p>
                          {(r.journal || r.doi) && (
                            <p className="mt-0.5 text-[11px] text-slate-500">
                              {r.journal || ""}{r.journal && r.doi ? " · " : ""}{r.doi ? `DOI ${r.doi}` : ""}
                            </p>
                          )}
                        </div>
                        <span className="rounded-full border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-200">
                          skor {(r.score * 100).toFixed(0)}% (sem {r.semantic.toFixed(2)} · kw {r.keyword.toFixed(2)})
                        </span>
                      </div>
                      <p className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-slate-300">{r.snippet}</p>
                      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                        <p className="font-mono text-[11px] text-slate-500">{r.citation}</p>
                        <button
                          type="button"
                          onClick={() => void saveEvidence({
                            doc_id: r.doc_id, chunk_id: `${r.doc_id}-${r.page}-${r.chunk_index}`,
                            page: r.page, quote: r.snippet, note: `Hasil pencarian: ${query.trim()}`,
                          }, key)}
                          disabled={savingEvidence === key}
                          className={`${BTN_SECONDARY} px-2.5 py-1.5 text-xs`}
                        >
                          {savingEvidence === key ? <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden /> : <Quote className="h-3.5 w-3.5" aria-hidden />}
                          Simpan bukti
                        </button>
                      </div>
                    </article>
                  );
                })}
              </div>
            </SectionCard>
          )}

          <SectionCard
            title="Dokumen jurnal terindeks"
            subtitle={`${visibleDocs.length} jurnal aktif · ${docs.length} total versi`}
            actions={
              <>
                <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-400">
                  <input type="checkbox" checked={showVersions} onChange={(e) => setShowVersions(e.target.checked)} className="h-3.5 w-3.5 accent-cyan-500" />
                  Tampilkan versi lama
                </label>
                <button type="button" onClick={() => void loadDocs()} className={BTN_SECONDARY}>
                  <RefreshCw className={`h-4 w-4 ${loadingDocs ? "animate-spin" : ""}`} aria-hidden /> Muat ulang
                </button>
              </>
            }
          >
            {loadingDocs && docs.length === 0 && <Spinner label="Memuat pustaka jurnal..." />}
            {!loadingDocs && visibleDocs.length === 0 && (
              <EmptyState icon={<BookOpen className="h-6 w-6" aria-hidden />} title="Pustaka jurnal masih kosong">
                Unggah jurnal pertama melalui formulir di atas. Setelah terindeks, Myth Chat dapat mencari dan mengutipnya.
              </EmptyState>
            )}
            <div className="space-y-2">
              {visibleDocs.map((doc) => {
                const active = detailId === doc.doc_id;
                return (
                  <div key={doc.doc_id} className="surface-chip px-4 py-3.5 transition hover:border-white/[0.12]">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <p className="truncate text-sm font-medium text-slate-100">{doc.title}</p>
                          <span className="rounded-full border border-white/[0.1] bg-white/[0.04] px-2 py-0.5 text-[10px] text-slate-400">
                            versi {doc.version || 1}{doc.is_current === false ? " · lama" : ""}
                          </span>
                        </div>
                        <p className="mt-0.5 text-xs text-slate-500">
                          {doc.authors || "Penulis tidak diketahui"}{doc.year ? ` · ${doc.year}` : ""} · {doc.pages} hlm · {doc.chunks} chunk · {doc.backend} · {formatDate(doc.indexed_at)}
                        </p>
                        {(doc.journal || doc.doi || doc.volume) && (
                          <p className="mt-0.5 text-[11px] text-slate-500">
                            {doc.journal || ""}
                            {doc.volume ? ` · Vol. ${doc.volume}${doc.issue ? ` No. ${doc.issue}` : ""}` : ""}
                            {doc.page_range ? ` · hlm. ${doc.page_range}` : ""}
                            {doc.doi ? ` · DOI ${doc.doi}` : ""}
                          </p>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <button type="button" onClick={() => void openDetail(doc.doc_id)} className={`${BTN_SECONDARY} px-2.5 py-1.5 text-xs`}>
                          <FileText className="h-3.5 w-3.5" aria-hidden /> {active ? "Tutup" : "Detail"}
                        </button>
                        <button type="button" onClick={() => void removeDoc(doc)} className={`${BTN_DANGER} px-2.5 py-1.5 text-xs`} aria-label={`Hapus ${doc.title}`}>
                          <Trash2 className="h-3.5 w-3.5" aria-hidden /> Hapus
                        </button>
                      </div>
                    </div>

                    {active && (
                      <div className="mt-4 space-y-4 border-t border-white/[0.07] pt-4">
                        {loadingDetail && !detail && <Spinner label="Memuat detail jurnal..." />}
                        {detail && detail.document.doc_id === doc.doc_id && (
                          <>
                            <div className="grid gap-4 lg:grid-cols-[1fr_1fr]">
                              <div className="space-y-2.5">
                                <p className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-500">Metadata</p>
                                <div className="grid gap-2.5 sm:grid-cols-2">
                                  {META_FIELDS.map((f) => (
                                    <div key={f.key as string} className={(f.key === "title" || f.key === "authors" || f.key === "journal") ? "sm:col-span-2" : ""}>
                                      <label className={LABEL} htmlFor={`edit-${doc.doc_id}-${f.key as string}`}>{f.label}</label>
                                      <input
                                        id={`edit-${doc.doc_id}-${f.key as string}`}
                                        value={editMeta[f.key as string] || ""}
                                        onChange={(e) => setEditMeta((prev) => ({ ...prev, [f.key as string]: e.target.value }))}
                                        className={INPUT}
                                        placeholder={f.placeholder}
                                      />
                                    </div>
                                  ))}
                                </div>
                                <div>
                                  <label className={LABEL} htmlFor={`edit-${doc.doc_id}-abstract`}>Abstrak</label>
                                  <textarea
                                    id={`edit-${doc.doc_id}-abstract`}
                                    value={editMeta.abstract || ""}
                                    onChange={(e) => setEditMeta((prev) => ({ ...prev, abstract: e.target.value }))}
                                    rows={3}
                                    className={INPUT}
                                  />
                                </div>
                                <div className="flex flex-wrap items-center gap-2">
                                  <button type="button" onClick={() => void saveMetadata()} disabled={savingMeta} className={BTN_PRIMARY}>
                                    {savingMeta ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Save className="h-4 w-4" aria-hidden />}
                                    {savingMeta ? "Menyimpan..." : "Simpan metadata"}
                                  </button>
                                  {detail.versions.length > 1 && (
                                    <button type="button" onClick={() => void removeDoc(doc, true)} className={BTN_DANGER}>
                                      <Trash2 className="h-4 w-4" aria-hidden /> Hapus semua versi DOI
                                    </button>
                                  )}
                                </div>
                              </div>
                              <div className="space-y-2.5">
                                <p className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-500">Versi dokumen ({detail.versions.length})</p>
                                <div className="space-y-1.5">
                                  {detail.versions.map((v) => (
                                    <button
                                      key={v.doc_id}
                                      type="button"
                                      onClick={() => void openDetail(v.doc_id)}
                                      className={`w-full rounded-xl border px-3 py-2 text-left text-xs transition ${
                                        v.doc_id === detail.document.doc_id
                                          ? "border-cyan-400/30 bg-cyan-400/10"
                                          : "border-white/[0.07] bg-black/20 hover:border-white/[0.15]"
                                      }`}
                                    >
                                      <span className="flex flex-wrap items-center justify-between gap-2">
                                        <span className="font-medium text-slate-200">Versi {v.version || 1}{v.is_current !== false ? " (aktif)" : ""}</span>
                                        <span className="text-slate-500">{formatDate(v.indexed_at)}</span>
                                      </span>
                                      <span className="mt-0.5 block truncate text-slate-500">{v.title} · {v.file_sha256 ? v.file_sha256.slice(0, 12) : "-"}</span>
                                    </button>
                                  ))}
                                </div>
                                <p className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-500">Potongan teks ({detail.chunks.length})</p>
                                <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
                                  {detail.chunks.map((chunk) => {
                                    const key = `chunk-${chunk.id}`;
                                    return (
                                      <div key={chunk.id} className="rounded-xl border border-white/[0.06] bg-black/25 p-2.5 text-[11px] text-slate-400">
                                        <div className="flex flex-wrap items-center justify-between gap-2">
                                          <span className="text-slate-300">hlm. {chunk.page}{chunk.section ? ` · ${chunk.section}` : ""}</span>
                                          <button
                                            type="button"
                                            onClick={() => void saveEvidence({
                                              doc_id: detail.document.doc_id, chunk_id: chunk.id, page: chunk.page,
                                              section: chunk.section || undefined, quote: chunk.text.slice(0, 2000),
                                              note: `Dari ${detail.document.title}`,
                                            }, key)}
                                            disabled={savingEvidence === key}
                                            className="inline-flex items-center gap-1 text-cyan-300 hover:text-cyan-200 disabled:opacity-50"
                                          >
                                            {savingEvidence === key ? <RefreshCw className="h-3 w-3 animate-spin" aria-hidden /> : <Quote className="h-3 w-3" aria-hidden />}
                                            Simpan bukti
                                          </button>
                                        </div>
                                        <p className="mt-1.5 line-clamp-3 whitespace-pre-wrap leading-relaxed">{truncate(chunk.text, 420)}</p>
                                      </div>
                                    );
                                  })}
                                </div>
                              </div>
                            </div>
                          </>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </SectionCard>
        </>
      )}

      {view === "verify" && (
        <div className="space-y-4">
          <SectionCard
            title="Verifikasi klaim & sitasi"
            subtitle="Tempel teks laporan atau jawaban. Sistem memecah klaim, mencocokkan sitasi [Judul, Tahun, hlm. X] dengan pustaka jurnal, memeriksa angka terhadap bukti data (opsional), dan memakai bukti tersimpan."
          >
            <div className="space-y-3">
              <div>
                <label className={LABEL} htmlFor="verify-text">Teks / klaim</label>
                <textarea
                  id="verify-text"
                  value={verifyText}
                  onChange={(e) => setVerifyText(e.target.value)}
                  rows={7}
                  className={INPUT}
                  placeholder="Contoh: Kualitas layanan meningkatkan kepuasan pelanggan sebesar 35 persen [Analisis Korelasi Layanan, 2025, hlm. 1]."
                />
              </div>
              <div className="flex flex-wrap items-end gap-3">
                <div className="min-w-[240px] flex-1">
                  <label className={LABEL} htmlFor="verify-dataset">Bukti data dataset (opsional)</label>
                  <select id="verify-dataset" value={verifyDataset} onChange={(e) => setVerifyDataset(e.target.value)} className={INPUT}>
                    <option value="">Tanpa bukti data (hanya jurnal & bukti tersimpan)</option>
                    {datasets.map((d) => (
                      <option key={d.id} value={d.id}>{d.name} · {d.rows} baris × {d.cols} kolom</option>
                    ))}
                  </select>
                </div>
                <button type="button" onClick={() => void verifyClaims()} disabled={verifying || !verifyText.trim()} className={BTN_PRIMARY}>
                  {verifying ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <ShieldCheck className="h-4 w-4" aria-hidden />}
                  {verifying ? "Memverifikasi..." : "Verifikasi Klaim"}
                </button>
              </div>
              {verifyError && <ErrorBanner message={verifyError} onClose={() => setVerifyError("")} />}
            </div>
          </SectionCard>

          {verifyResult && (
            <SectionCard title="Hasil verifikasi" subtitle="Status klaim, kecocokan sitasi, dan bukti pendukung">
              <VerificationBadge verification={verifyResult} />
              {verifyResult.claim_summary && (
                <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-5">
                  {[
                    ["Total klaim", verifyResult.claim_summary.total],
                    ["Didukung", verifyResult.claim_summary.didukung],
                    ["Sebagian", verifyResult.claim_summary.sebagian],
                    ["Perlu ditinjau", verifyResult.claim_summary.perlu_ditinjau],
                    ["Tidak didukung", verifyResult.claim_summary.tidak_didukung],
                  ].map(([label, value]) => (
                    <div key={String(label)} className="rounded-xl border border-white/[0.07] bg-black/20 px-3 py-2">
                      <p className="text-[10px] uppercase tracking-wide text-slate-500">{label}</p>
                      <p className="mt-0.5 text-lg font-semibold text-slate-100">{String(value)}</p>
                    </div>
                  ))}
                </div>
              )}
            </SectionCard>
          )}
        </div>
      )}

      {view === "evidence" && (
        <div className="space-y-4">
          <SectionCard title="Tambah bukti manual" subtitle="Simpan kutipan dari jurnal atau catatan sebagai bukti yang dapat dirujuk verifikasi klaim">
            <div className="space-y-3">
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className={LABEL} htmlFor="ev-doc">Dokumen sumber (opsional)</label>
                  <select id="ev-doc" value={evDocId} onChange={(e) => setEvDocId(e.target.value)} className={INPUT}>
                    <option value="">Catatan / sumber manual tanpa dokumen</option>
                    {docs.filter((d) => d.is_current !== false).map((d) => (
                      <option key={d.doc_id} value={d.doc_id}>{d.title}{d.doi ? ` (${d.doi})` : ""}</option>
                    ))}
                  </select>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className={LABEL} htmlFor="ev-page">Halaman</label>
                    <input id="ev-page" value={evPage} onChange={(e) => setEvPage(e.target.value)} className={INPUT} placeholder="1" inputMode="numeric" />
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ev-section">Bagian</label>
                    <input id="ev-section" value={evSection} onChange={(e) => setEvSection(e.target.value)} className={INPUT} placeholder="Hasil" />
                  </div>
                </div>
              </div>
              <div>
                <label className={LABEL} htmlFor="ev-quote">Kutipan bukti</label>
                <textarea id="ev-quote" value={evQuote} onChange={(e) => setEvQuote(e.target.value)} rows={3} className={INPUT} placeholder="Tempel kutipan langsung dari sumber..." />
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className={LABEL} htmlFor="ev-note">Catatan</label>
                  <input id="ev-note" value={evNote} onChange={(e) => setEvNote(e.target.value)} className={INPUT} placeholder="Konteks penggunaan bukti" />
                </div>
                <div>
                  <label className={LABEL} htmlFor="ev-tags">Tag (pisahkan koma)</label>
                  <input id="ev-tags" value={evTags} onChange={(e) => setEvTags(e.target.value)} className={INPUT} placeholder="kepuasan, layanan" />
                </div>
              </div>
              <button type="button" onClick={() => void saveManualEvidence()} disabled={savingManualEvidence || !evQuote.trim()} className={BTN_PRIMARY}>
                {savingManualEvidence ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Quote className="h-4 w-4" aria-hidden />}
                {savingManualEvidence ? "Menyimpan..." : "Simpan Bukti"}
              </button>
            </div>
          </SectionCard>

          <SectionCard
            title="Bukti riset tersimpan"
            subtitle={`${evidence.length} kutipan bukti`}
            actions={
              <button type="button" onClick={() => void loadEvidence()} className={BTN_SECONDARY}>
                <RefreshCw className={`h-4 w-4 ${loadingEvidence ? "animate-spin" : ""}`} aria-hidden /> Muat ulang
              </button>
            }
          >
            {loadingEvidence && evidence.length === 0 && <Spinner label="Memuat bukti..." />}
            {!loadingEvidence && evidence.length === 0 && (
              <EmptyState icon={<Quote className="h-6 w-6" aria-hidden />} title="Belum ada bukti tersimpan">
                Simpan kutipan dari hasil pencarian, detail dokumen, atau formulir bukti manual di atas.
              </EmptyState>
            )}
            <div className="space-y-2">
              {evidence.map((item) => (
                <article key={item.id} className="rounded-2xl border border-white/[0.07] border-l-2 border-l-emerald-400/50 bg-black/25 p-4">
                  <blockquote className="whitespace-pre-wrap text-sm leading-relaxed text-slate-300">“{item.quote}”</blockquote>
                  <p className="mt-2 text-xs text-slate-500">
                    {item.doc_title || item.doc_id || "Sumber manual"}
                    {item.doi ? ` · DOI ${item.doi}` : ""}
                    {item.page ? ` · hlm. ${item.page}` : ""}
                    {item.section ? ` · ${item.section}` : ""}
                    {item.version ? ` · versi ${item.version}` : ""}
                    {item.created_at ? ` · ${formatDate(item.created_at)}` : ""}
                  </p>
                  {item.note && <p className="mt-1 text-xs text-slate-400">{item.note}</p>}
                  {item.tags?.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {item.tags.map((tag) => (
                        <span key={tag} className="rounded-full border border-white/[0.1] bg-white/[0.04] px-2 py-0.5 text-[10px] text-slate-400">{tag}</span>
                      ))}
                    </div>
                  )}
                  <div className="mt-3 flex justify-end">
                    <button type="button" onClick={() => void removeEvidence(item)} className={`${BTN_DANGER} px-2.5 py-1.5 text-xs`}>
                      <Trash2 className="h-3.5 w-3.5" aria-hidden /> Hapus
                    </button>
                  </div>
                </article>
              ))}
            </div>
          </SectionCard>
        </div>
      )}
    </div>
  );
}
