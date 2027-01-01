"""Pemilihan tool & intent: normalisasi tool call, kata kunci, _select_tool_names."""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from config import get_settings
from db_tools import set_current_conversation_id
from file_tools import SandboxError, resolve_sandbox_path
from providers import get_provider
from schemas import TaskState, ToolResult, TurnResult
from tool_executor import ToolRegistry
from utils import trim_messages, wrap_untrusted_content

logger = logging.getLogger(__name__)

READ_ONLY_KEYWORDS = (
    "baca", "baca file", "cek file", "lihat file", "liat file",
    "tampilkan", "jelaskan isi", "rangkum isi", "apa isi",
    "isi dari file", "kasih tau isi", "tunjukkan isi",
    "baca dokumen", "buka file", "cek isi", "tampilkan isi",
    "lihat isi", "liat isi",
)


STRONG_EDIT_VERBS = (
    "edit", "ubah", "perbaiki", "revisi", "tulis ulang",
    "simpan", "simpan ulang", "simpan ke", "simpan di",
    "overwrite", "timpa", "tambah", "tambahkan",
    "update", "append",
)


CREATE_KEYWORDS = (
    "buat file", "bikin file", "buatkan file", "bikinin file", "file baru",
    "tulis", "tuliskan", "tulis ke", "tulis di",
    "susun", "susunkan", "karang", "generate",
    "bikinin", "buatkan", "bikin ", "buat ",
    "essai", "esai", "makalah", "materi lengkap", "materi full",
    "rangkuman", "artikel",
)


ANALYSIS_KEYWORDS = (
    "analisis", "analisa", "statistik", "grafik", "chart", "plot", "dashboard",
    "visualisasi", "histogram", "scatter", "heatmap", "box plot", "korelasi",
    "regresi", "anova", "chi-square", "uji t", "normalitas",
)


EXPLICIT_CREATE_KEYWORDS = (
    "buat file", "bikin file", "buatkan file", "bikinin file", "file baru",
    "tulis", "tuliskan", "simpan", "overwrite", "timpa",
    "edit", "ubah", "perbaiki", "revisi", "update", "append", "tambahkan",
)


_REF_FILE_RE = re.compile(
    r"(?<![\w/])([A-Za-z0-9_][A-Za-z0-9_\-./]*\.(?:txt|md|csv|xlsx|xls|pdf|docx|pptx))\b",
    re.IGNORECASE,
)


CLAIMS_DONE_PHRASES = (
    "sudah dibuat", "udah dibuat", "udah nih", "sudah jadi",
    "udah jadi", "baru aja aku buat", "berhasil dibuat",
    "sudah aku buat", "udah aku buat", "udah aku tulis",
    "sudah aku tulis", "file udah jadi", "file sudah jadi",
)


PROMISE_FILE_PHRASES = (
    "aku buatin", "aku buat sekarang", "sebentar aku tulis",
    "aku tulis sekarang", "aku susun", "format esai",
    "berikut esainya", "ini esainya", "aku siapkan",
    "langsung aku buat", "akan aku buat", "aku buatkan",
    "esainya aku buat", "esai aku buat", "materi aku buat",
    "aku tulis", "aku buat ya", "aku buat dulu",
)


MAX_WEB_SEARCH_PER_TURN = 2


MAX_EMPTY_RETRIES = 4


MAX_FILE_NUDGES = 3


CORE_TOOL_NAMES = ("list_files", "read_file")


ANALYSIS_TOOL_NAMES = ("analyze_pipeline", "analyze_data", "query_data", "plot_data", "analyze_stats", "dataset_profile", "automl_train", "refinery_run", "run_python_sandbox")


FILE_TOOL_NAMES = ("write_file", "create_folder")


MEMORY_TOOL_NAMES = ("remember", "recall_memory", "list_memories")


RAG_TOOL_NAMES = ("index_documents", "search_knowledge", "search_journals")


WEB_TOOL_NAMES = ("web_search", "web_fetch")


HISTORY_TOOL_NAMES = ("search_chat_history",)


DATA_FILE_RE = re.compile(r"\.(?:csv|xlsx|xls)\b", re.IGNORECASE)


NEGATED_EDIT_RE = re.compile(
    r"\b(?:jangan|jgn|gak|nggak|tidak|tanpa)\s+(?:pernah\s+)?"
    r"(?:(?:meng)?(?:ubah|edit|menimpa|timpa|memodifikasi|modifikasi|menyentuh)"
    r"|(?:buat|bikin|tulis|tuliskan|write_file))\b[^.,;\n]*",
    re.IGNORECASE,
)


DOC_FILE_RE = re.compile(r"\.(?:pdf|docx|pptx)\b", re.IGNORECASE)


_TOOL_INTENT_PATTERNS = (
    ("file", re.compile(
        r"\b(tulis|tuliskan|simpan|edit|ubah|perbaiki|revisi|overwrite|timpa|append|tambahkan|"
        r"file|folder|direktori|mkdir|esai|makalah|artikel|materi|baca|ringkas)\b"
        r"|\.(?:txt|md)\b", re.IGNORECASE,
    )),
    ("analysis", re.compile(
        r"\b(analisis|analisa|statistik|grafik|chart|plot|dashboard|visualisasi|histogram|scatter|"
        r"heatmap|box\s*plot|korelasi|regresi|anova|chi-square|uji\s*t|normalitas|export|ekspor|"
        r"pipeline|laporan|rekap|dataset|excel|sheet|kolom|missing|duplikat|signifikan|p-value|"
        r"rata-rata|median|modus|distribusi|tren|trend|bandingkan|perbandingan|komparasi|"
        r"realisasi|target)\b", re.IGNORECASE,
    )),
    ("web", re.compile(
        r"\b(internet|web|online|url|http|https|link|berita|terbaru|google|browsing|search)\b"
        r"|https?://", re.IGNORECASE,
    )),
    ("memory", re.compile(
        r"\b(memori|memory|ingat|inget|ingatan|lupa|nama\s+saya|siapa\s+aku|preferensi\s+saya|"
        r"profil\s+saya)\b", re.IGNORECASE,
    )),
    ("rag", re.compile(
        r"\b(index|indeks|rag|pengetahuan|knowledge|koleksi\s+dokumen|cari\s+di\s+dokumen|jurnal|paper|literatur|sitasi|referensi|"
        r"tanya\s+dokumen)\b", re.IGNORECASE,
    )),
    ("history", re.compile(
        r"\b(riwayat|histori|obrolan\s+sebelumnya|chat\s+sebelumnya|percakapan\s+sebelumnya|"
        r"sebelumnya\s+kita)\b", re.IGNORECASE,
    )),
)


def _extract_filename_from_user(user_input: str) -> str:
    m = re.search(r'([a-zA-Z0-9_\-]+)[.,]\s*(txt|md)\b', user_input or "", re.I)
    if m:
        return f"{m.group(1)}.{m.group(2).lower()}"
    low = (user_input or "").lower()
    if "kurs" in low or "rupiah" in low or "dolar" in low:
        return "esai_kurs_rupiah.txt"
    if "infrastruktur" in low:
        return "esai_infrastruktur.txt"
    if "ekonomi" in low:
        return "esai_ekonomi.txt"
    return "esai_otomatis.txt"


def _referenced_files(user_input: str) -> List[str]:
    text = re.sub(r"https?://\S+", " ", user_input or "")
    found: List[str] = []
    seen = set()
    for match in _REF_FILE_RE.finditer(text):
        name = match.group(1).lstrip("./")
        key = name.lower()
        if not name or key in seen:
            continue
        seen.add(key)
        found.append(name)
    return found


def _find_missing_referenced_files(user_input: str, root=None) -> List[str]:
    names = _referenced_files(user_input)
    if not names:
        return []
    base = root or get_settings().workplace_dir
    missing: List[str] = []
    for name in names:
        try:
            target = resolve_sandbox_path(name, base)
            exists = target.is_file()
        except SandboxError:
            exists = False
        if not exists:
            missing.append(name)
    return missing


def _normalize_tool_call(call: Any) -> Dict[str, Any]:
    call_id = None
    fname = ""
    fargs: Any = {}
    ctype = "function"

    if isinstance(call, dict):
        call_id = call.get("id")
        ctype = call.get("type", "function") or "function"
        fn = call.get("function")
        if isinstance(fn, dict):
            fname = fn.get("name", "") or call.get("name", "")
            fargs = fn.get("arguments", {})
        else:
            fname = call.get("name", "")
            fargs = call.get("arguments", {})
    else:
        call_id = getattr(call, "id", None)
        ctype = getattr(call, "type", "function") or "function"
        fn = getattr(call, "function", None)
        if fn is not None:
            if isinstance(fn, dict):
                fname = fn.get("name", "")
                fargs = fn.get("arguments", {})
            else:
                fname = getattr(fn, "name", "")
                fargs = getattr(fn, "arguments", {})
        else:
            fname = getattr(call, "name", "")
            fargs = getattr(call, "arguments", {})

    if isinstance(fargs, str):
        try:
            parsed = json.loads(fargs)
            if isinstance(parsed, (dict, list)):
                fargs = parsed
        except Exception:
            pass
    elif fargs is None:
        fargs = {}
    elif not isinstance(fargs, (dict, list, str, int, float, bool)):
        fargs = str(fargs)

    return {
        "id": str(call_id) if call_id is not None else f"call_{uuid.uuid4().hex[:10]}",
        "type": ctype,
        "function": {
            "name": str(fname or ""),
            "arguments": fargs,
        },
    }


def _strip_negated_edit_intent(text: str) -> str:
    return NEGATED_EDIT_RE.sub(" ", text or "")


def _recent_tool_names(messages: List[Dict[str, Any]], window: int = 12) -> set:
    names = set()
    for msg in messages[-window:]:
        if not isinstance(msg, dict):
            continue
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {}) if isinstance(call, dict) else {}
            name = fn.get("name") or (call.get("name") if isinstance(call, dict) else None)
            if name:
                names.add(str(name))
        if msg.get("role") == "tool":
            name = msg.get("tool_name") or msg.get("name")
            if name:
                names.add(str(name))
    return names


def _select_tool_names(
    user_input: str,
    messages: List[Dict[str, Any]],
    used_names: Optional[set] = None,
) -> set:
    text = user_input or ""
    selected = set(CORE_TOOL_NAMES)
    intents = {
        name for name, pattern in _TOOL_INTENT_PATTERNS if pattern.search(text)
    }
    if DATA_FILE_RE.search(text):
        intents.add("analysis")
    if DOC_FILE_RE.search(text):
        intents.add("doc")
    if "analysis" in intents:
        selected.update(ANALYSIS_TOOL_NAMES)
    if "file" in intents:
        selected.update(FILE_TOOL_NAMES)
    if "doc" in intents:
        selected.add("read_document")
    if "web" in intents:
        selected.update(WEB_TOOL_NAMES)
    if "memory" in intents:
        selected.update(MEMORY_TOOL_NAMES)
    if "rag" in intents:
        selected.update(RAG_TOOL_NAMES)
        selected.add("read_document")
    if "history" in intents:
        selected.update(HISTORY_TOOL_NAMES)
    if used_names:
        selected.update(used_names)
    selected.update(_recent_tool_names(messages))
    return selected
