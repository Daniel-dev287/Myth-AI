"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen, Database, Download, FileText, Plus, RefreshCw, Send, ShieldCheck, Sparkles, Trash2, Wrench,
} from "lucide-react";
import Markdown from "./Markdown";
import { ErrorBanner, Spinner, VerificationBadge } from "./ui";
import {
  api, artifactUrl, BTN_PRIMARY, BTN_SECONDARY, CARD, isImagePath, postJson, providerLabel,
  type AppSettings, type ArtifactItem, type ChatMessage, type ChatResponse, type Conversation, type DatasetItem,
  type ProviderModel, type SourceItem, type ToolCall,
} from "@/lib/api";

const LS_PROVIDER = "myth_provider";
const LS_MODEL = "myth_model";

const SUGGESTIONS = [
  "Jelaskan kemampuanmu dan tool apa saja yang bisa kamu pakai.",
  "Cari jurnal di pustaka tentang topik analisis data dan berikan sitasinya.",
  "Profil dataset yang sedang saya pilih dan sebutkan masalah kualitas datanya.",
];

function pretty(value: unknown, max = 1400): string {
  if (value === undefined) return "";
  let text: string;
  if (typeof value === "string") text = value;
  else {
    try {
      text = JSON.stringify(value, null, 2);
    } catch {
      text = String(value);
    }
  }
  if (text.length > max) return text.slice(0, max) + `\n... (dipotong, total ${text.length} karakter)`;
  return text;
}

function dedupeSources(sources: SourceItem[]): SourceItem[] {
  const seen = new Set<string>();
  return sources.filter((s) => {
    const key = `${s.doc_id || s.title || ""}|${s.page || ""}|${s.title || ""}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function dedupeArtifacts(items: ArtifactItem[]): ArtifactItem[] {
  const seen = new Set<string>();
  return items.filter((a) => {
    if (!a.path) return false;
    const key = `${a.path}|${a.tool || ""}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

export default function ChatPanel() {
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<number | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [provider, setProvider] = useState("ollama");
  const [model, setModel] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [loadingConversation, setLoadingConversation] = useState(false);
  const [loadingModels, setLoadingModels] = useState(false);
  const [initializing, setInitializing] = useState(true);
  const [error, setError] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);

  const selectModel = useCallback((nextProvider: string, nextModel: string) => {
    setProvider(nextProvider);
    setModel(nextModel);
    try {
      localStorage.setItem(LS_PROVIDER, nextProvider);
      localStorage.setItem(LS_MODEL, nextModel);
    } catch {
      // localStorage tidak tersedia
    }
  }, []);

  const pickDefaultModel = useCallback((items: ProviderModel[], preferredProvider: string, preferredModel: string) => {
    if (!items.length) return;
    const exact = items.find((m) => m.provider === preferredProvider && m.id === preferredModel);
    if (exact) {
      selectModel(exact.provider, exact.id);
      return;
    }
    const byModel = preferredModel ? items.find((m) => m.id === preferredModel) : undefined;
    if (byModel) {
      selectModel(byModel.provider, byModel.id);
      return;
    }
    const byProvider = preferredProvider ? items.find((m) => m.provider === preferredProvider) : undefined;
    if (byProvider) {
      selectModel(byProvider.provider, byProvider.id);
      return;
    }
    const first = items.find((m) => m.provider === "ollama") || items[0];
    selectModel(first.provider, first.id);
  }, [selectModel]);

  const loadConversation = useCallback(async (id: number) => {
    setLoadingConversation(true);
    setError("");
    try {
      const data = await api<{ conversation: Conversation; messages: ChatMessage[] }>(`/conversations/${id}/messages`);
      setActiveId(id);
      setMessages(data.messages);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat percakapan");
    } finally {
      setLoadingConversation(false);
    }
  }, []);

  const refreshModels = useCallback(async (announce = true) => {
    setLoadingModels(true);
    try {
      const data = await api<{ models: ProviderModel[] }>("/models");
      setModels(data.models);
      if (announce) {
        const exists = data.models.some((m) => m.provider === provider && m.id === model);
        if (!exists && data.models.length) pickDefaultModel(data.models, provider, model);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat daftar model");
    } finally {
      setLoadingModels(false);
    }
  }, [model, pickDefaultModel, provider]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [modelRes, datasetRes, convRes, settingsRes] = await Promise.all([
          api<{ models: ProviderModel[] }>("/models"),
          api<{ datasets: DatasetItem[] }>("/datasets"),
          api<{ conversations: Conversation[] }>("/conversations"),
          api<{ settings: AppSettings }>("/settings"),
        ]);
        if (cancelled) return;
        setModels(modelRes.models);
        setDatasets(datasetRes.datasets);
        setConversations(convRes.conversations);
        let savedProvider = "";
        let savedModel = "";
        try {
          savedProvider = localStorage.getItem(LS_PROVIDER) || "";
          savedModel = localStorage.getItem(LS_MODEL) || "";
        } catch {
          // abaikan
        }
        pickDefaultModel(
          modelRes.models,
          savedProvider || settingsRes.settings.default_provider || "",
          savedModel || settingsRes.settings.default_model || "",
        );
        if (convRes.conversations.length > 0) {
          const firstId = convRes.conversations[0].id;
          setActiveId(firstId);
          setLoadingConversation(true);
          try {
            const data = await api<{ conversation: Conversation; messages: ChatMessage[] }>(`/conversations/${firstId}/messages`);
            if (!cancelled) setMessages(data.messages);
          } finally {
            if (!cancelled) setLoadingConversation(false);
          }
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : "Gagal memuat data awal");
      } finally {
        if (!cancelled) setInitializing(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [pickDefaultModel]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, sending]);

  const groupedModels = useMemo(() => {
    const groups = new Map<string, ProviderModel[]>();
    for (const item of models) {
      const list = groups.get(item.provider) || [];
      list.push(item);
      groups.set(item.provider, list);
    }
    return Array.from(groups.entries());
  }, [models]);

  const groupedDatasets = useMemo(() => {
    return datasets;
  }, [datasets]);

  const newChat = () => {
    setActiveId(null);
    setMessages([]);
    setError("");
  };

  const removeConversation = async (id: number) => {
    if (!window.confirm("Hapus percakapan ini beserta riwayatnya?")) return;
    try {
      await api(`/conversations/${id}`, { method: "DELETE" });
      const remaining = conversations.filter((c) => c.id !== id);
      setConversations(remaining);
      if (activeId === id) {
        if (remaining.length) await loadConversation(remaining[0].id);
        else {
          setActiveId(null);
          setMessages([]);
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menghapus percakapan");
    }
  };

  const send = async () => {
    const text = input.trim();
    if (!text || sending) return;
    if (!model) {
      setError("Pilih model terlebih dahulu.");
      return;
    }
    setError("");
    setInput("");
    setSending(true);
    setMessages((prev) => [...prev, { role: "user", content: text }, { role: "assistant", content: "", pending: true }]);
    try {
      let convId = activeId;
      if (convId === null) {
        const created = await api<Conversation>("/conversations", {
          method: "POST",
          body: JSON.stringify({ title: text.slice(0, 60) }),
        });
        convId = created.id;
        setActiveId(convId);
      }
      const res = await postJson<ChatResponse>("/chat", {
        message: text,
        provider,
        model,
        conversation_id: convId,
        dataset_id: datasetId || undefined,
      });
      setMessages((prev) => {
        const copy = [...prev];
        const last = copy[copy.length - 1];
        if (last && last.pending) {
          copy[copy.length - 1] = {
            role: "assistant",
            content: res.content || "(Tidak ada jawaban akhir dari model.)",
            metadata: res as unknown as Record<string, unknown>,
          };
        }
        return copy;
      });
      const convRes = await api<{ conversations: Conversation[] }>("/conversations");
      setConversations(convRes.conversations);
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Gagal mengirim pesan";
      setError(msg);
      setMessages((prev) => {
        const copy = [...prev];
        const last = copy[copy.length - 1];
        if (last && last.pending) {
          copy[copy.length - 1] = { role: "assistant", content: `Gagal memproses pesan: ${msg}`, error: true };
        }
        return copy;
      });
    } finally {
      setSending(false);
    }
  };

  const modelValue = `${provider}::${model}`;

  return (
    <div className="grid gap-4 lg:grid-cols-[250px_minmax(0,1fr)]">
      <aside className={`${CARD} hidden max-h-[calc(100vh-7rem)] flex-col gap-3 p-3 lg:flex`}>
        <button type="button" onClick={newChat} className={`${BTN_PRIMARY} w-full`}>
          <Plus className="h-4 w-4" aria-hidden /> Percakapan Baru
        </button>
        <p className="px-1 text-[11px] font-semibold uppercase tracking-wide text-slate-500">Riwayat</p>
        <div className="flex-1 space-y-1 overflow-y-auto pr-1">
          {conversations.length === 0 && <p className="px-1 text-xs text-slate-500">Belum ada riwayat percakapan.</p>}
          {conversations.map((c) => (
            <div
              key={c.id}
              className={`group flex items-center gap-1 rounded-lg border px-2 py-2 text-sm transition ${
                activeId === c.id
                  ? "border-cyan-500/40 bg-cyan-500/10 text-cyan-100"
                  : "border-transparent text-slate-300 hover:border-slate-700 hover:bg-slate-800/60"
              }`}
            >
              <button type="button" onClick={() => void loadConversation(c.id)} className="min-w-0 flex-1 text-left">
                <span className="block truncate">{c.title || "Percakapan tanpa judul"}</span>
                <span className="block text-[11px] text-slate-500">{c.message_count || 0} pesan</span>
              </button>
              <button
                type="button"
                onClick={() => void removeConversation(c.id)}
                className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-rose-500/20 hover:text-rose-300 group-hover:opacity-100"
                aria-label="Hapus percakapan"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden />
              </button>
            </div>
          ))}
        </div>
      </aside>

      <section className={`${CARD} flex min-h-[calc(100vh-7rem)] flex-col gap-4 p-0`}>
        <header className="flex flex-wrap items-center gap-2 border-b border-slate-800 px-4 py-3">
          <button type="button" onClick={newChat} className={`${BTN_SECONDARY} px-3 py-2 lg:hidden`} aria-label="Percakapan baru">
            <Plus className="h-4 w-4" aria-hidden />
          </button>
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
            <label className="sr-only" htmlFor="chat-model">Model</label>
            <select
              id="chat-model"
              value={modelValue}
              onChange={(e) => {
                const value = e.target.value;
                const idx = value.indexOf("::");
                if (idx > 0) selectModel(value.slice(0, idx), value.slice(idx + 2));
              }}
              className="max-w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500 sm:max-w-[330px]"
            >
              {models.length === 0 && <option value="::">Belum ada model</option>}
              {groupedModels.map(([prov, list]) => (
                <optgroup key={prov} label={providerLabel(prov)}>
                  {list.map((m) => (
                    <option key={`${prov}-${m.id}`} value={`${prov}::${m.id}`}>{m.id}</option>
                  ))}
                </optgroup>
              ))}
            </select>
            <button
              type="button"
              onClick={() => void refreshModels()}
              className="rounded-lg border border-slate-700 p-1.5 text-slate-400 transition hover:border-slate-500 hover:text-slate-200"
              aria-label="Muat ulang daftar model"
              title="Muat ulang daftar model"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loadingModels ? "animate-spin" : ""}`} aria-hidden />
            </button>
            <label className="sr-only" htmlFor="chat-dataset">Dataset aktif</label>
            <select
              id="chat-dataset"
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="max-w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500 sm:max-w-[230px]"
            >
              <option value="">Tanpa dataset</option>
              {groupedDatasets.map((d) => (
                <option key={d.id} value={d.id}>{d.name} ({d.rows}×{d.cols})</option>
              ))}
            </select>
          </div>
          <label className="sr-only" htmlFor="chat-conversation-mobile">Percakapan</label>
          <select
            id="chat-conversation-mobile"
            value={activeId ?? ""}
            onChange={(e) => {
              const val = e.target.value;
              if (!val) newChat();
              else void loadConversation(Number(val));
            }}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 lg:hidden"
          >
            <option value="">Percakapan baru</option>
            {conversations.map((c) => (
              <option key={c.id} value={c.id}>{c.title || `Percakapan #${c.id}`}</option>
            ))}
          </select>
        </header>

        {error && <div className="px-4"><ErrorBanner message={error} onClose={() => setError("")} /></div>}

        <div className="flex-1 space-y-4 overflow-y-auto px-4 pb-2" style={{ maxHeight: "calc(100vh - 19rem)" }}>
          {initializing && <Spinner label="Memuat model dan riwayat..." />}
          {loadingConversation && <Spinner label="Memuat percakapan..." />}
          {!initializing && !loadingConversation && messages.length === 0 && (
            <div className="mx-auto flex max-w-xl flex-col items-center gap-3 py-10 text-center">
              <div className="rounded-2xl border border-cyan-500/30 bg-cyan-500/10 p-3 text-cyan-300">
                <Sparkles className="h-7 w-7" aria-hidden />
              </div>
              <h2 className="text-xl font-semibold text-slate-100">Mulai percakapan dengan Myth AI</h2>
              <p className="text-sm text-slate-400">
                Pilih model (Ollama lokal, 9Router, atau OpenRouter) dan opsional dataset aktif.
                Tool analisis data, RAG jurnal, memori, web aman, dan sandbox akan dipanggil otomatis sesuai kebutuhan.
              </p>
              <div className="mt-2 flex flex-wrap justify-center gap-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => setInput(s)}
                    className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-200"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m, idx) => (
            <MessageBubble key={m.id ?? `${idx}-${m.role}`} message={m} />
          ))}
          <div ref={bottomRef} />
        </div>

        <footer className="border-t border-slate-800 p-3">
          {datasetId && (
            <p className="mb-2 flex items-center gap-1.5 text-[11px] text-cyan-300">
              <Database className="h-3.5 w-3.5" aria-hidden />
              Dataset aktif: {datasets.find((d) => d.id === datasetId)?.name || datasetId} — konteks profil dan tool dataset disertakan.
            </p>
          )}
          <div className="flex items-end gap-2">
            <label className="sr-only" htmlFor="chat-input">Pesan</label>
            <textarea
              id="chat-input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void send();
                }
              }}
              rows={2}
              placeholder="Tulis pertanyaan... (Enter kirim, Shift+Enter baris baru)"
              className="max-h-40 min-h-[2.75rem] flex-1 resize-y rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 outline-none placeholder:text-slate-500 focus:border-cyan-500"
              disabled={sending}
            />
            <button type="button" onClick={() => void send()} disabled={sending || !input.trim()} className={`${BTN_PRIMARY} h-11 px-4`}>
              {sending ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Send className="h-4 w-4" aria-hidden />}
              <span className="hidden sm:inline">{sending ? "Memproses" : "Kirim"}</span>
            </button>
          </div>
          <p className="mt-2 text-[11px] text-slate-500">
            Model dipilih setara; tidak ada default paksa. Jawaban dapat keliru — periksa verifikasi angka dan sitasi jurnal.
          </p>
        </footer>
      </section>
    </div>
  );
}

function MessageBubble({ message }: { message: ChatMessage }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[92%] rounded-2xl rounded-br-sm border border-cyan-500/30 bg-cyan-500/10 px-4 py-2.5 text-sm text-cyan-50 sm:max-w-[80%]">
          <p className="whitespace-pre-wrap">{message.content}</p>
        </div>
      </div>
    );
  }
  const meta = (message.metadata || {}) as Partial<ChatResponse>;
  const toolCalls: ToolCall[] = Array.isArray(meta.tool_calls) ? meta.tool_calls : [];
  const artifacts = dedupeArtifacts(Array.isArray(meta.artifacts) ? meta.artifacts : []);
  const sources = dedupeSources(Array.isArray(meta.sources) ? meta.sources : []);
  const verification = meta.verification;

  return (
    <div className="flex gap-3">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-slate-700 bg-slate-950 text-xs font-bold text-cyan-300">
        M
      </div>
      <div className={`min-w-0 flex-1 rounded-2xl rounded-tl-sm border px-4 py-3 text-sm ${
        message.error ? "border-rose-500/30 bg-rose-500/5" : "border-slate-800 bg-slate-950/60"
      }`}>
        {message.pending ? (
          <div className="flex items-center gap-2 text-slate-400">
            <Spinner label="Myth sedang berpikir dan memanggil tool bila perlu..." />
          </div>
        ) : (
          <>
            {message.error ? (
              <p className="whitespace-pre-wrap text-rose-200">{message.content}</p>
            ) : (
              <Markdown content={message.content} />
            )}

            <div className="mt-3 space-y-3 empty:hidden">
              {verification && <VerificationBadge verification={verification} />}

              {artifacts.length > 0 && (
                <div className="space-y-2">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Artefak</p>
                  <div className="grid gap-2 sm:grid-cols-2">
                    {artifacts.map((a, i) => {
                      const path = a.path || "";
                      const isArtifact = path.startsWith("artifacts/");
                      return (
                        <div key={`${path}-${i}`} className="rounded-xl border border-slate-800 bg-slate-900/70 p-2">
                          {isImagePath(path) && isArtifact ? (
                            // eslint-disable-next-line @next/next/no-img-element
                            <img src={artifactUrl(path)} alt={a.tool || "grafik"} className="max-h-72 w-full rounded-lg object-contain" />
                          ) : null}
                          <div className="mt-1 flex items-center gap-1.5 text-xs">
                            {isArtifact ? (
                              <a href={artifactUrl(path)} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 break-all text-cyan-300 hover:underline">
                                <Download className="h-3.5 w-3.5 shrink-0" aria-hidden />
                                {path.split("/").pop()}
                              </a>
                            ) : (
                              <span className="inline-flex items-center gap-1 break-all text-slate-400">
                                <FileText className="h-3.5 w-3.5 shrink-0" aria-hidden />
                                {path}
                              </span>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {sources.length > 0 && (
                <div className="space-y-1.5">
                  <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    <BookOpen className="h-3.5 w-3.5" aria-hidden /> Sumber jurnal
                  </p>
                  <div className="space-y-1.5">
                    {sources.map((s, i) => (
                      <div key={i} className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs">
                        <p className="font-medium text-slate-200">
                          {s.title || "Tanpa judul"}
                          {s.authors ? ` — ${s.authors}` : ""}{s.year ? ` (${s.year})` : ""}
                          {s.page ? `, hlm. ${s.page}` : ""}
                        </p>
                        {s.snippet && <p className="mt-1 line-clamp-3 text-slate-400">{s.snippet}</p>}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {toolCalls.length > 0 && (
                <details className="rounded-xl border border-slate-800 bg-slate-900/50 px-3 py-2 text-xs">
                  <summary className="flex cursor-pointer items-center gap-1.5 text-slate-400">
                    <Wrench className="h-3.5 w-3.5" aria-hidden />
                    {toolCalls.length} tool dijalankan
                    <ShieldCheck className="ml-auto h-3.5 w-3.5 text-slate-500" aria-hidden />
                  </summary>
                  <div className="mt-2 space-y-2">
                    {toolCalls.map((tc, i) => (
                      <div key={tc.call_id || i} className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
                        <p className="font-mono text-[11px] text-slate-200">
                          <span className={tc.result?.ok ? "text-emerald-400" : "text-rose-400"}>{tc.result?.ok ? "OK" : "GAGAL"}</span>
                          {" "}· {tc.name}
                        </p>
                        <p className="mt-1 text-[11px] text-slate-500">Argumen:</p>
                        <pre className="mt-0.5 max-h-32 overflow-auto whitespace-pre-wrap break-all font-mono text-[11px] text-slate-400">{pretty(tc.arguments, 500)}</pre>
                        {tc.result?.ok ? (
                          <details className="mt-1">
                            <summary className="cursor-pointer text-[11px] text-slate-500">Hasil tool</summary>
                            <pre className="mt-1 max-h-56 overflow-auto whitespace-pre-wrap break-all font-mono text-[11px] text-slate-400">{pretty(tc.result.data, 1400)}</pre>
                          </details>
                        ) : (
                          <p className="mt-1 text-[11px] text-rose-300">{tc.result?.error || "Tool gagal"}</p>
                        )}
                      </div>
                    ))}
                  </div>
                </details>
              )}

              {(meta.provider || meta.model) && (
                <p className="text-[11px] text-slate-600">
                  {meta.provider ? providerLabel(meta.provider) : ""}{meta.model ? ` · ${meta.model}` : ""}
                  {meta.status && meta.status !== "succeeded" ? ` · status: ${meta.status}` : ""}
                </p>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
