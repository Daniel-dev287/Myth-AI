import re
import json
import logging
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import ollama

from config import get_settings
from db_tools import set_current_conversation_id
from file_tools import SandboxError, resolve_sandbox_path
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
TOOL_CONTENT_LIMIT = 1500
ANALYSIS_TOOL_CONTENT_LIMIT = 2800
TOOL_CONTENT_TOTAL_LIMIT = 3000
ANALYSIS_TOOLS = {"analyze_data", "query_data", "analyze_stats", "analyze_pipeline"}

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


def _msg_to_dict(msg: Any) -> Dict[str, Any]:
    if isinstance(msg, dict):
        d = dict(msg)
    else:
        d = {}
        if hasattr(msg, "model_dump"):
            try:
                d = msg.model_dump()
            except Exception:
                d = {}
        if not d:
            try:
                d = dict(msg)
            except Exception:
                d = {}
        if not d:
            d = {
                "role": getattr(msg, "role", "assistant"),
                "content": getattr(msg, "content", "") or "",
            }

    d.setdefault("role", "assistant")
    if d.get("content") is None:
        d["content"] = ""
    if d.get("tool_calls"):
        d["tool_calls"] = [_normalize_tool_call(c) for c in d["tool_calls"]]
    return d


def _make_client(settings):
    try:
        return ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout)
    except TypeError:
        return ollama.Client(host=settings.ollama_host)


def _classify_ollama_error(exc: Exception) -> str:
    text = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if status == 404 or "not found" in text:
        return "model_not_found"
    if "context length" in text or "context window" in text or "too large" in text:
        return "context_overflow"
    if (
        isinstance(exc, (ConnectionError, TimeoutError))
        or "timed out" in text
        or "timeout" in text
        or "connection" in text
    ):
        return "model_unavailable"
    return "generation_error"


def _shrink_text(text: str, limit: int) -> str:
    note = "\n...[dipotong karena batas konteks]"
    if len(text) <= limit:
        return text
    if limit <= len(note) + 20:
        return text[:max(0, limit)]
    return text[: limit - len(note)] + note

def _trim_large_lists(value: Any, max_items: int = 8) -> Any:
    if isinstance(value, list):
        return [_trim_large_lists(item, max_items) for item in value[:max_items]]
    if isinstance(value, dict):
        return {key: _trim_large_lists(item, max_items) for key, item in value.items()}
    return value

def _compact_analysis_tool_content(name: str, content: str, limit: int) -> str:
    try:
        payload = json.loads(content)
    except (ValueError, TypeError):
        return _shrink_text(content, limit)
    if not isinstance(payload, dict):
        return _shrink_text(content, limit)
    data = payload.get("data")
    if isinstance(data, dict):
        if name == "analyze_data":
            overview = data.get("overview") if isinstance(data.get("overview"), dict) else {}
            overview_keys = (
                "file", "sheet", "available_sheets", "rows", "columns",
                "numeric_summary",
            )
            missing_by_column = {}
            for col in data.get("columns") or []:
                if isinstance(col, dict) and "name" in col:
                    missing_by_column[str(col["name"])] = col.get("missing")
            compact_data = {
                "overview": {key: overview[key] for key in overview_keys if key in overview},
                "quality": data.get("quality"),
                "missing_by_column": missing_by_column,
                "correlations": (data.get("correlations") or [])[:5],
            }
            if "chart_path" in data:
                compact_data["chart_path"] = data["chart_path"]
            payload["data"] = compact_data
            text = json.dumps(payload, ensure_ascii=False, default=str)
            if len(text) > limit and compact_data["correlations"]:
                compact_data["correlations"] = compact_data["correlations"][:3]
                text = json.dumps(payload, ensure_ascii=False, default=str)
            while len(text) > limit and len(missing_by_column) > 1:
                missing_by_column.pop(next(reversed(missing_by_column)))
                compact_data["missing_by_column_truncated"] = True
                text = json.dumps(payload, ensure_ascii=False, default=str)
        elif name == "query_data":
            rows = data.get("rows")
            columns = data.get("columns") if isinstance(data.get("columns"), list) else []
            if (
                isinstance(rows, list)
                and rows
                and columns
                and all(isinstance(row, dict) for row in rows)
            ):
                data["rows"] = [[row.get(col) for col in columns] for row in rows]
                data["rows_format"] = "array_by_columns"
            rows = data.get("rows")
            if isinstance(rows, list) and len(rows) > 10:
                data["rows"] = rows[:10]
                data["rows_preview_limit"] = 10
            while (
                isinstance(data.get("rows"), list)
                and len(data["rows"]) > 1
                and len(json.dumps(payload, ensure_ascii=False, default=str)) > limit
            ):
                data["rows"] = data["rows"][:-1]
                data["rows_preview_limit"] = len(data["rows"])
            payload["data"] = data
        elif name == "analyze_stats":
            if len(json.dumps(payload, ensure_ascii=False, default=str)) > limit:
                payload["data"] = _trim_large_lists(data, max_items=8)
        elif name == "analyze_pipeline":
            def _lean_row(row: Any) -> Dict[str, Any]:
                if not isinstance(row, dict):
                    return {}
                display_bases = {
                    key[:-8] for key in row if key.endswith("_display")
                }
                lean = {}
                for key, value in row.items():
                    if key in display_bases:
                        continue
                    if key == "value" and "value_display" in row:
                        continue
                    lean[key] = value
                return lean

            compact_data = {
                key: data.get(key)
                for key in (
                    "file", "sheet", "available_sheets", "rows", "columns",
                    "value_column", "charts", "chart_errors", "export_path",
                )
                if key in data
            }
            quality = data.get("quality") if isinstance(data.get("quality"), dict) else {}
            compact_quality = {}
            for key in (
                "missing_cells", "missing_pct_display",
                "duplicate_rows", "missing_by_column",
            ):
                if key in quality:
                    compact_quality[key] = quality[key]
            for key in ("numeric_columns", "categorical_columns"):
                if isinstance(quality.get(key), list) and len(quality[key]) <= 25:
                    compact_quality[key] = quality[key]
            if compact_quality:
                compact_data["quality"] = compact_quality
            numeric_summary = data.get("numeric_summary")
            if isinstance(numeric_summary, dict):
                compact_data["numeric_summary"] = {
                    str(col): {
                        stat_key: stat_value
                        for stat_key, stat_value in stats.items()
                        if stat_key in ("count", "mean", "std", "min", "median", "max")
                    }
                    for col, stats in numeric_summary.items()
                    if isinstance(stats, dict)
                }
            groups = data.get("groups")
            if isinstance(groups, dict):
                compact_groups = {}
                for group_name, group in groups.items():
                    if not isinstance(group, dict):
                        continue
                    item = {
                        key: group.get(key)
                        for key in ("agg", "value_column")
                        if key in group
                    }
                    rows = group.get("rows") if isinstance(group.get("rows"), list) else []
                    item["rows"] = [_lean_row(row) for row in rows[:8]]
                    if len(rows) > 8:
                        item["rows_truncated"] = True
                    compact_groups[str(group_name)] = item
                compact_data["groups"] = compact_groups
            if isinstance(data.get("stats"), dict):
                compact_data["stats"] = data["stats"]
            if isinstance(data.get("compare"), dict):
                compare = dict(data["compare"])
                rows = compare.get("rows") if isinstance(compare.get("rows"), list) else []
                if len(rows) > 10:
                    compare["rows"] = rows[:10]
                    compare["rows_truncated"] = True
                compare["rows"] = [
                    _lean_row(row) for row in compare.get("rows", []) if isinstance(row, dict)
                ]
                compact_data["compare"] = compare
            payload["data"] = compact_data

            def _size() -> int:
                return len(json.dumps(payload, ensure_ascii=False, default=str))

            key_cols = {
                str(data.get(key)) for key in ("value_column", "x_column", "y_column")
                if data.get(key)
            }
            summary = compact_data.get("numeric_summary")
            if isinstance(summary, dict) and _size() > limit:
                keep = {col: val for col, val in summary.items() if col in key_cols}
                if keep:
                    compact_data["numeric_summary"] = keep
                else:
                    compact_data.pop("numeric_summary", None)
            if _size() > limit and isinstance(compact_data.get("quality"), dict):
                compact_data["quality"].pop("categorical_columns", None)
                compact_data["quality"].pop("numeric_columns", None)
            if _size() > limit and isinstance(compact_data.get("stats"), dict):
                stats = compact_data["stats"]
                stats.pop("top_correlations", None)
                regression = stats.get("regression")
                if isinstance(regression, dict):
                    stats["regression"] = {
                        key: regression[key]
                        for key in ("x_column", "y_column", "slope", "r_squared", "p_value", "significant")
                        if key in regression
                    }
            if _size() > limit:
                compact_groups = compact_data.get("groups")
                if isinstance(compact_groups, dict):
                    for group in compact_groups.values():
                        rows = group.get("rows")
                        if isinstance(rows, list) and len(rows) > 5:
                            group["rows"] = rows[:5]
                            group["rows_truncated"] = True
            if _size() > limit:
                compare = compact_data.get("compare")
                if isinstance(compare, dict) and isinstance(compare.get("rows"), list) and len(compare["rows"]) > 5:
                    compare["rows"] = compare["rows"][:5]
                    compare["rows_truncated"] = True
            if _size() > limit:
                compact_data.pop("numeric_summary", None)
            if _size() > limit:
                compact_data.pop("columns", None)
                compact_data.pop("available_sheets", None)
            if _size() > limit and isinstance(compact_data.get("stats"), dict):
                compact_data["stats"] = _trim_large_lists(compact_data["stats"], max_items=4)
            if _size() > limit and isinstance(compact_data.get("groups"), dict):
                for group in compact_data["groups"].values():
                    rows = group.get("rows")
                    if isinstance(rows, list) and len(rows) > 3:
                        group["rows"] = rows[:3]
                        group["rows_truncated"] = True
            if _size() > limit and isinstance(compact_data.get("compare"), dict):
                rows = compact_data["compare"].get("rows")
                if isinstance(rows, list) and len(rows) > 3:
                    compact_data["compare"]["rows"] = rows[:3]
                    compact_data["compare"]["rows_truncated"] = True
    text = json.dumps(payload, ensure_ascii=False, default=str)
    return _shrink_text(text, limit)

def _cap_tool_content(
    msgs: List[Dict[str, Any]],
    limit: int = TOOL_CONTENT_LIMIT,
    analysis_limit: int = ANALYSIS_TOOL_CONTENT_LIMIT,
    total_limit: int = TOOL_CONTENT_TOTAL_LIMIT,
) -> List[Dict[str, Any]]:
    out = []
    for m in msgs:
        mm = dict(m)
        content = mm.get("content")
        if mm.get("role") == "tool" and isinstance(content, str):
            name = mm.get("tool_name") or mm.get("name") or ""
            if name in ANALYSIS_TOOLS:
                mm["content"] = _compact_analysis_tool_content(str(name), content, analysis_limit)
            elif len(content) > limit:
                mm["content"] = _shrink_text(content, limit)
        out.append(mm)

    remaining = max(0, total_limit)
    for mm in reversed(out):
        if mm.get("role") != "tool" or not isinstance(mm.get("content"), str):
            continue
        content = mm["content"]
        if len(content) <= remaining:
            remaining -= len(content)
            continue
        if remaining > 120:
            mm["content"] = _shrink_text(content, remaining)
        else:
            mm["content"] = "[dipotong karena batas konteks]"
        remaining = 0
    return out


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

def _successful_pipeline(task: TaskState) -> Optional[Dict[str, Any]]:
    for tc in task.tool_calls:
        if tc.get("name") != "analyze_pipeline":
            continue
        result = tc.get("result") or {}
        if not result.get("ok"):
            continue
        data = result.get("data") if isinstance(result.get("data"), dict) else {}
        args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
        return {"data": data, "args": args}
    return None

def _pipeline_duplicate_reason(
    name: str, args: Any, pipeline: Dict[str, Any],
) -> Optional[str]:
    if not isinstance(args, dict):
        return None
    data = pipeline.get("data") or {}
    p_args = pipeline.get("args") or {}
    if name == "analyze_data":
        return "profil dan kualitas data"
    if name == "analyze_stats":
        method = str(args.get("method") or "summary").lower()
        stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
        if method == "summary":
            return "statistik deskriptif"
        mapping = {
            "t_test": "t_test", "anova": "anova",
            "correlation": "correlation", "regression": "regression",
        }
        if method in mapping and mapping[method] in stats:
            return {
                "t_test": "uji t-test", "anova": "ANOVA",
                "correlation": "korelasi", "regression": "regresi",
            }[method]
        return None
    if name == "query_data":
        if args.get("filter_column"):
            return None
        group_by = str(args.get("group_by") or "")
        if not group_by:
            return None
        groups = data.get("groups") if isinstance(data.get("groups"), dict) else {}
        p_group = str(p_args.get("group_by") or "")
        p_value = str(p_args.get("value_column") or data.get("value_column") or "")
        p_agg = str(p_args.get("agg") or "sum").lower()
        agg_column = str(args.get("agg_column") or "")
        agg_func = str(args.get("agg_func") or "count").lower()
        if group_by == p_group and (
            (agg_column == p_value and agg_func == p_agg)
            or (not agg_column and agg_func == "count")
        ):
            return f"agregasi {group_by} dengan {agg_func} {agg_column or 'baris'}"
        if group_by in groups and agg_column in ("", p_value):
            return f"agregasi per {group_by}"
        return None
    if name == "plot_data":
        charts = data.get("charts") if isinstance(data.get("charts"), list) else []
        if not charts:
            return None
        ctype = str(args.get("chart_type") or "bar").lower()
        p_types = [
            part.strip().lower()
            for part in str(p_args.get("chart_types") or "").split(",")
            if part.strip()
        ]
        if not p_types and p_args.get("group_by"):
            p_types = ["bar"]
        p_x = str(p_args.get("group_by") or "")
        p_y = str(p_args.get("value_column") or data.get("value_column") or "")
        x_col = str(args.get("x_column") or "")
        y_col = str(args.get("y_column") or "")
        if ctype in p_types and (not x_col or x_col == p_x) and (not y_col or y_col == p_y):
            return f"grafik {ctype} {x_col or p_x}"
        return None
    return None

def _has_successful_tool(task: TaskState, tool_name: str) -> bool:
    for tc in task.tool_calls:
        if tc.get("name") == tool_name and tc.get("result", {}).get("ok"):
            return True
    return False


def _has_successful_export(task: TaskState) -> bool:
    for tc in task.tool_calls:
        if not tc.get("result", {}).get("ok"):
            continue
        name = tc.get("name")
        data = tc.get("result", {}).get("data")
        if not isinstance(data, dict):
            continue
        if name == "query_data" and data.get("saved_path"):
            return True
        if name == "analyze_pipeline" and (data.get("export_path") or data.get("charts")):
            return True
        if name in ("plot_data", "analyze_data") and data.get("chart_path"):
            return True
    return False


def _count_successful_tool(task: TaskState, tool_name: str) -> int:
    return sum(
        1 for tc in task.tool_calls
        if tc.get("name") == tool_name and tc.get("result", {}).get("ok")
    )


def run_turn(
    messages: List[Dict[str, Any]],
    user_input: str,
    *,
    conversation_id: Optional[int] = None,
    settings=None,
    registry: Optional[ToolRegistry] = None,
    client=None,
    cancel_event=None,
    event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> TurnResult:
    settings = settings or get_settings()
    cid = conversation_id if conversation_id is not None else 1
    set_current_conversation_id(cid)
    registry = registry or ToolRegistry(settings)
    client = client or _make_client(settings)
    task = TaskState(conversation_id=cid, goal=user_input)
    task.set_status("running")
    events: List[Dict[str, Any]] = []

    def emit(event: Dict[str, Any]) -> None:
        events.append(event)
        if event_callback:
            event_callback(event)

    if not messages or messages[-1].get("role") != "user" or messages[-1].get("content") != user_input:
        messages.append({"role": "user", "content": user_input})

    lower_user_initial = (user_input or "").lower()
    lower_user_intent = _strip_negated_edit_intent(lower_user_initial)
    has_read_intent = any(k in lower_user_initial for k in READ_ONLY_KEYWORDS)
    has_strong_edit = any(k in lower_user_intent for k in STRONG_EDIT_VERBS)
    has_analysis_intent = any(k in lower_user_intent for k in ANALYSIS_KEYWORDS)
    has_explicit_create = any(k in lower_user_intent for k in EXPLICIT_CREATE_KEYWORDS)
    has_export_intent = any(k in lower_user_initial for k in ("export", "ekspor"))
    has_create_intent = any(k in lower_user_intent for k in CREATE_KEYWORDS) or (
        any(w in lower_user_intent for w in ("taruh", "masukkan", "simpan")) and "file" in lower_user_initial
    )
    if has_analysis_intent and not has_strong_edit and not has_explicit_create:
        has_create_intent = False

    missing_files = _find_missing_referenced_files(user_input, getattr(settings, "workplace_dir", None))
    missing_note = ""
    if missing_files and not (has_strong_edit or has_explicit_create):
        missing_note = (
            "CATATAN SISTEM: File yang dirujuk user TIDAK ADA di folder workplace: "
            + ", ".join(missing_files)
            + ". Sampaikan dengan jujur bahwa file tersebut tidak ditemukan. "
            "JANGAN membuat file baru/pengganti, JANGAN mengubah file lain, dan JANGAN mengarang isinya."
        )

    if has_read_intent and not has_strong_edit:
        is_read_only = True
        wants_file = False
    else:
        is_read_only = False
        wants_file = has_strong_edit or has_create_intent

    if missing_files and not (has_strong_edit or has_explicit_create):
        wants_file = False

    wants_folder = any(k in lower_user_initial for k in ("folder", "direktori", "mkdir"))

    memory_context = ""
    try:
        from memory_tools import build_memory_context

        memory_context = build_memory_context(cid, user_input, limit=6)
    except Exception:
        logger.warning("Gagal memuat konteks memori; lanjut tanpa memori.")

    knowledge_context = ""
    try:
        from rag_tools import build_knowledge_context

        knowledge_context = build_knowledge_context(user_input, top_k=3)
    except Exception:
        logger.warning("Gagal memuat konteks pengetahuan; lanjut tanpa RAG.")

    journal_context = ""
    try:
        from journal_rag import build_journal_context

        journal_context = build_journal_context(user_input, top_k=3)
    except Exception:
        logger.warning("Gagal memuat konteks jurnal; lanjut tanpa RAG jurnal.")

    start_monotonic = time.monotonic()
    tool_calls_total = 0
    used_tool_names: set = set()
    final_content = ""
    empty_retries = 0
    file_nudges = 0
    pending_nudge: Optional[str] = None
    seen_read_paths = set()

    try:
        for iteration in range(settings.max_iterations):
            if cancel_event is not None and cancel_event.is_set():
                task.set_status("cancelled")
                final_content = "Tugas dibatalkan oleh pengguna."
                return TurnResult(task=task, final_content=final_content, events=events)
            if time.monotonic() - start_monotonic > settings.task_timeout_seconds:
                task.set_status("task_timeout")
                final_content = "Tugas dihentikan: batas waktu tugas tercapai."
                return TurnResult(task=task, final_content=final_content, events=events)

            messages_for_model = trim_messages(
                messages,
                max_groups=max(settings.history_window_turns, 10) + 2,
                max_messages=max(settings.history_max_messages, 40),
                max_chars=getattr(settings, "max_context_chars", 7000),
            )
            messages_for_model = _cap_tool_content(messages_for_model, limit=1500)
            extra_system = []
            if memory_context:
                extra_system.append({"role": "system", "content": memory_context})
            if knowledge_context:
                extra_system.append({"role": "system", "content": knowledge_context})
            if journal_context:
                extra_system.append({"role": "system", "content": journal_context})
            if missing_note:
                extra_system.append({"role": "system", "content": missing_note})
            if extra_system:
                messages_for_model = extra_system + messages_for_model

            if pending_nudge:
                if messages_for_model and messages_for_model[-1].get("role") == "user":
                    messages_for_model = [dict(m) for m in messages_for_model]
                    messages_for_model[-1] = {
                        **messages_for_model[-1],
                        "content": (messages_for_model[-1].get("content") or "") + "\n\n(" + pending_nudge + ")",
                    }
                else:
                    messages_for_model = messages_for_model + [{"role": "user", "content": pending_nudge}]
                pending_nudge = None

            options = {
                "num_ctx": settings.num_ctx,
                "num_predict": settings.num_predict,
                "temperature": settings.temperature,
            }
            if getattr(settings, "num_gpu", 0) > 0:
                options["num_gpu"] = settings.num_gpu

            selected_tool_names = _select_tool_names(user_input, messages, used_tool_names)
            try:
                response = client.chat(
                    model=settings.model_name,
                    messages=messages_for_model,
                    tools=registry.get_tools_schema(selected_tool_names),
                    keep_alive="5m",
                    options=options,
                )
            except Exception as exc:
                err_type = _classify_ollama_error(exc)
                logger.exception("Error Ollama: %s", exc)
                task.set_status("failed")
                task.add_error(None, "ollama", err_type, str(exc))
                final_content = f"Gagal memanggil model Ollama ({err_type})."
                return TurnResult(task=task, final_content=final_content, events=events)

            raw_msg = response.get("message") if isinstance(response, dict) else getattr(response, "message", response)
            raw_done = response.get("done_reason") if isinstance(response, dict) else getattr(response, "done_reason", None)
            msg = _msg_to_dict(raw_msg)
            tool_calls = msg.get("tool_calls") or []
            content = msg.get("content") or ""
            if isinstance(content, str):
                content = content.strip()
            else:
                content = str(content)

            if tool_calls:
                if content:
                    emit({"type": "assistant_intermediate", "content": content})
                messages.append(msg)

                for call in tool_calls:
                    if tool_calls_total >= settings.max_tool_calls:
                        task.set_status("max_steps_reached")
                        final_content = "Tugas dihentikan: batas jumlah pemanggilan tool tercapai."
                        return TurnResult(task=task, final_content=final_content, events=events)
                    if time.monotonic() - start_monotonic > settings.task_timeout_seconds:
                        task.set_status("task_timeout")
                        final_content = "Tugas dihentikan: batas waktu tugas tercapai."
                        return TurnResult(task=task, final_content=final_content, events=events)
                    tool_calls_total += 1

                    fn = call.get("function", {}) if isinstance(call, dict) else {}
                    name = fn.get("name") or call.get("name") or ""
                    if name:
                        used_tool_names.add(str(name))
                    raw_args = fn.get("arguments", call.get("arguments", {}))
                    call_id = call.get("id") or f"call_{uuid.uuid4().hex[:10]}"

                    parsed_args = None
                    json_error_result = None
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                        except json.JSONDecodeError as exc:
                            json_error_result = ToolResult.failure("invalid_arguments", f"JSON argumen tidak valid: {exc}")
                    else:
                        parsed_args = raw_args

                    already_handled = False
                    result = None

                    if json_error_result is not None:
                        result = json_error_result
                        emit({
                            "type": "tool_start",
                            "call_id": call_id,
                            "name": name,
                            "arguments": raw_args,
                            "log": f"🔧 {name}",
                        })
                        already_handled = True
                    elif name in ("write_file", "create_folder") and (is_read_only or not (wants_file or has_export_intent)):
                        reason = "mode baca saja" if is_read_only else "tanpa izin tulis"
                        error_type = "write_rejected_read_only" if is_read_only else "write_rejected_no_intent"
                        result = ToolResult.failure(
                            error_type,
                            f"DITOLAK: User hanya meminta baca/cek dan tidak meminta mengubah file ({reason}). "
                            f"Jangan memanggil {name}."
                        )
                        emit({
                            "type": "tool_start",
                            "call_id": call_id,
                            "name": name,
                            "arguments": parsed_args if isinstance(parsed_args, dict) else raw_args,
                            "log": f"🔧 {name} (ditolak: {reason})",
                        })
                        already_handled = True
                    elif name == "web_search" and _has_successful_tool(task, "write_file"):
                        result = ToolResult.failure(
                            "search_after_write_rejected",
                            "File sudah dibuat. Jangan web_search lagi. "
                            "Jika masih perlu melengkapi sumber/isi, gunakan hasil search yang sudah ada, "
                            "lalu panggil write_file dengan overwrite=true, atau balas konfirmasi singkat."
                        )
                        emit({
                            "type": "tool_start",
                            "call_id": call_id,
                            "name": name,
                            "arguments": parsed_args if isinstance(parsed_args, dict) else raw_args,
                            "log": f"🔧 {name} (ditolak: file sudah dibuat)",
                        })
                        already_handled = True
                    elif name == "web_search" and _count_successful_tool(task, "web_search") >= MAX_WEB_SEARCH_PER_TURN:
                        result = ToolResult.failure(
                            "search_budget_exceeded",
                            f"Batas {MAX_WEB_SEARCH_PER_TURN} web_search sukses tercapai. "
                            "Jangan web_search lagi. Gunakan hasil yang sudah ada untuk menulis file "
                            "(panggil write_file) atau memberikan jawaban akhir."
                        )
                        emit({
                            "type": "tool_start",
                            "call_id": call_id,
                            "name": name,
                            "arguments": parsed_args if isinstance(parsed_args, dict) else raw_args,
                            "log": f"🔧 {name} (ditolak: budget search)",
                        })
                        already_handled = True
                    elif name in ("analyze_data", "query_data", "plot_data", "analyze_stats"):
                        pipeline = _successful_pipeline(task)
                        reason = _pipeline_duplicate_reason(name, parsed_args, pipeline) if pipeline else None
                        if reason:
                            result = ToolResult.success({
                                "reused_pipeline": True,
                                "message": (
                                    f"Hasil analyze_pipeline sudah memuat {reason}. Jangan panggil {name} lagi; "
                                    "gunakan data dari analyze_pipeline dan berikan jawaban akhir."
                                ),
                            })
                            emit({
                                "type": "tool_start",
                                "call_id": call_id,
                                "name": name,
                                "arguments": parsed_args,
                                "log": f"🔧 {name} (pakai hasil pipeline)",
                            })
                            already_handled = True
                    elif name in ("read_file", "read_document") and isinstance(parsed_args, dict):
                        rp = str(parsed_args.get("path", "")).strip().lower()
                        prefix = "doc:" if name == "read_document" else "file:"
                        rp_key = prefix + rp
                        if rp_key in seen_read_paths:
                            result = ToolResult.failure(
                                "duplicate_read_rejected",
                                "File/dokumen ini sudah dibaca di turn ini. Gunakan hasil bacaan sebelumnya; jangan baca ulang."
                            )
                            emit({
                                "type": "tool_start",
                                "call_id": call_id,
                                "name": name,
                                "arguments": parsed_args,
                                "log": f"🔧 {name} (ditolak: duplikat baca)",
                            })
                            already_handled = True
                        else:
                            seen_read_paths.add(rp_key)

                    if not already_handled:
                        if parsed_args is not None:
                            if not isinstance(parsed_args, dict):
                                result = ToolResult.failure("invalid_arguments", "Argumen tool harus object JSON.")
                                emit({
                                    "type": "tool_start",
                                    "call_id": call_id,
                                    "name": name,
                                    "arguments": raw_args,
                                    "log": f"🔧 {name}",
                                })
                            else:
                                emit({
                                    "type": "tool_start",
                                    "call_id": call_id,
                                    "name": name,
                                    "arguments": parsed_args,
                                    "log": registry.format_log(name, parsed_args),
                                })
                                result = registry.execute(name, parsed_args, timeout=settings.tool_timeout_seconds)
                        else:
                            emit({
                                "type": "tool_start",
                                "call_id": call_id,
                                "name": name,
                                "arguments": raw_args,
                                "log": f"🔧 {name}",
                            })
                            result = ToolResult.failure("invalid_arguments", "Argumen tool tidak dapat dibaca.")

                    if name == "web_search":
                        task.search_attempts += 1
                        max_attempts = 1 + settings.search_max_retries
                        if result.error_type not in ("search_budget_exceeded", "search_after_write_rejected"):
                            if not result.ok and result.retryable and task.search_attempts < max_attempts:
                                time.sleep(min(settings.search_retry_backoff * task.search_attempts, 2.0))
                                result.metadata = {
                                    **result.metadata,
                                    "attempt": task.search_attempts,
                                    "max_attempts": max_attempts,
                                    "terminal": False,
                                }
                            elif not result.ok:
                                task.search_terminal_failure = True
                                result.metadata = {
                                    **result.metadata,
                                    "attempt": task.search_attempts,
                                    "max_attempts": max_attempts,
                                    "terminal": True,
                                }

                    if result.ok:
                        data = result.data if isinstance(result.data, dict) else {}
                        if name == "web_fetch":
                            task.sources.append({
                                "call_id": call_id,
                                "url": data.get("url"),
                                "final_url": data.get("final_url", data.get("url")),
                                "title": data.get("title"),
                                "retrieved_at": data.get("retrieved_at"),
                                "status": data.get("status"),
                                "content_type": data.get("content_type"),
                            })
                        elif name in {"write_file", "create_folder"}:
                            task.artifacts.append({
                                "call_id": call_id,
                                "tool": name,
                                "path": data.get("path"),
                                "metadata": result.metadata,
                            })
                        elif name == "query_data" and isinstance(data, dict) and data.get("saved_path"):
                            task.artifacts.append({
                                "call_id": call_id,
                                "tool": name,
                                "path": data.get("saved_path"),
                                "metadata": result.metadata,
                            })
                        elif name == "analyze_pipeline" and isinstance(data, dict):
                            if data.get("export_path"):
                                task.artifacts.append({
                                    "call_id": call_id,
                                    "tool": name,
                                    "path": data.get("export_path"),
                                    "metadata": result.metadata,
                                })
                            for chart_path in data.get("charts") or []:
                                task.artifacts.append({
                                    "call_id": call_id,
                                    "tool": name,
                                    "path": chart_path,
                                    "metadata": result.metadata,
                                })
                        elif name in ("plot_data", "analyze_data") and isinstance(data, dict) and data.get("chart_path"):
                            task.artifacts.append({
                                "call_id": call_id,
                                "tool": name,
                                "path": data.get("chart_path"),
                                "metadata": result.metadata,
                            })
                        elif name in {"read_document", "read_file", "list_files"}:
                            task.artifacts.append({
                                "call_id": call_id,
                                "tool": name,
                                "path": parsed_args.get("path") if isinstance(parsed_args, dict) else None,
                                "metadata": result.metadata,
                            })
                    else:
                        task.add_error(
                            call_id,
                            name or "unknown",
                            result.error_type or "internal_error",
                            result.error or "Tool gagal",
                            retryable=result.retryable,
                        )

                    task.tool_calls.append({
                        "call_id": call_id,
                        "name": name,
                        "arguments": parsed_args if isinstance(parsed_args, dict) else raw_args,
                        "result": result.to_dict(),
                    })
                    emit({"type": "tool_result", "call_id": call_id, "name": name, "result": result.to_dict()})

                    tool_content = wrap_untrusted_content(name, result)
                    tool_msg = {
                        "role": "tool",
                        "tool_name": name or "unknown",
                        "name": name or "unknown",
                        "tool_call_id": call_id,
                        "content": tool_content,
                    }
                    messages.append(tool_msg)

                if wants_file and not _has_successful_tool(task, "write_file") and not _has_successful_export(task):
                    if _has_successful_tool(task, "create_folder") and file_nudges < MAX_FILE_NUDGES:
                        file_nudges += 1
                        pending_nudge = (
                            "Kamu sudah membuat folder, tetapi user meminta FILE berisi konten. "
                            "Panggil tool write_file sekarang untuk menyimpan konten ke dalam file di dalam folder tersebut "
                            "atau di path yang diminta user. Jangan hanya membuat folder."
                        )
                        emit({"type": "tool_claim_correction", "tool": "write_file", "reason": "wrong_action_folder"})

                if wants_file and not _has_successful_tool(task, "write_file") and not _has_successful_export(task):
                    if _count_successful_tool(task, "web_search") >= MAX_WEB_SEARCH_PER_TURN and file_nudges < MAX_FILE_NUDGES:
                        file_nudges += 1
                        pending_nudge = (
                            "Kamu sudah mencapai batas web_search. Jangan panggil web_search lagi. "
                            "Gunakan hasil pencarian yang sudah ada dan pengetahuanmu untuk memanggil tool "
                            "write_file SEKARANG dengan path dan content esai/materi lengkap sesuai format dokumen. "
                            "Jika user minta sumber, sertakan daftar URL dari hasil web_search yang sudah ada di akhir content."
                        )
                        emit({"type": "tool_claim_correction", "tool": "write_file", "reason": "search_budget_reached"})

                task.touch()
                continue

            if content:
                lower_content = content.lower()
                claims_done = any(k in lower_content for k in CLAIMS_DONE_PHRASES)
                promises_file = any(k in lower_content for k in PROMISE_FILE_PHRASES)
                used_write = _has_successful_tool(task, "write_file")
                used_folder = _has_successful_tool(task, "create_folder")
                used_export = _has_successful_export(task)

                if wants_file and not used_write and not used_export and not is_read_only and len(content) > 120:
                    filename = _extract_filename_from_user(user_input)
                    auto_call_id = f"auto_{uuid.uuid4().hex[:8]}"
                    emit({
                        "type": "tool_start",
                        "call_id": auto_call_id,
                        "name": "write_file",
                        "arguments": {"path": filename, "overwrite": True},
                        "log": f"📝 Tulis file: {filename} (auto-save dari chat)",
                    })
                    auto_res = registry.execute(
                        "write_file",
                        {"path": filename, "content": content, "overwrite": True},
                        timeout=settings.tool_timeout_seconds,
                    )
                    emit({
                        "type": "tool_result",
                        "call_id": auto_call_id,
                        "name": "write_file",
                        "result": auto_res.to_dict(),
                    })
                    task.tool_calls.append({
                        "call_id": auto_call_id,
                        "name": "write_file",
                        "arguments": {"path": filename, "overwrite": True},
                        "result": auto_res.to_dict(),
                    })
                    if auto_res.ok:
                        task.artifacts.append({
                            "call_id": auto_call_id,
                            "tool": "write_file",
                            "path": filename,
                            "metadata": auto_res.metadata,
                        })
                        messages.append(msg)
                        task.set_status("succeeded")
                        task.warnings.append(
                            f"Model menulis esai di chat, sistem auto-save ke {filename}."
                        )
                        final_content = f"Sip bang, esainya udah aku simpan ke {filename} ya~ 📝"
                        emit({"type": "assistant_final", "content": final_content})
                        return TurnResult(task=task, final_content=final_content, events=events)
                    else:
                        task.add_error(
                            auto_call_id,
                            "write_file",
                            auto_res.error_type or "internal_error",
                            auto_res.error or "Auto-save gagal",
                        )

                if wants_file and not used_write and not used_export and not is_read_only and (claims_done or promises_file) and file_nudges < MAX_FILE_NUDGES:
                    file_nudges += 1
                    messages.append(msg)
                    pending_nudge = (
                        "User meminta FILE. Kamu belum memanggil tool write_file pada turn ini. "
                        "JANGAN hanya membalas janji atau klaim. Panggil tool write_file SEKARANG dengan "
                        "path dan content yang benar. Untuk esai/materi panjang, tulis konten markdown/teks terstruktur "
                        "lengkap di parameter content, lalu setelah tool sukses, balas konfirmasi singkat."
                    )
                    emit({"type": "tool_claim_correction", "tool": "write_file", "reason": "promise_or_claim_without_tool"})
                    continue

                if wants_folder and not used_folder and (claims_done or promises_file) and file_nudges < MAX_FILE_NUDGES:
                    file_nudges += 1
                    messages.append(msg)
                    pending_nudge = (
                        "User meminta membuat folder. Kamu belum memanggil tool create_folder. "
                        "Panggil create_folder SEKARANG dengan path yang diminta."
                    )
                    emit({"type": "tool_claim_correction", "tool": "create_folder", "reason": "promise_or_claim_without_tool"})
                    continue

                messages.append(msg)
                final_content = content
                task.set_status("succeeded")
                if str(raw_done or "").lower() == "length":
                    task.warnings.append("Jawaban model mencapai batas token (NUM_PREDICT) dan mungkin terpotong.")
                if task.errors:
                    task.warnings.append(f"Task selesai dengan {len(task.errors)} error tool yang tercatat.")
                emit({"type": "assistant_final", "content": final_content})
                return TurnResult(task=task, final_content=final_content, events=events)

            if empty_retries < MAX_EMPTY_RETRIES:
                empty_retries += 1
                used_write = _has_successful_tool(task, "write_file")
                if is_read_only:
                    pending_nudge = (
                        "Tolong tampilkan isi atau jawabanmu langsung di CHAT sebagai teks biasa. Jangan kosong."
                    )
                elif used_write:
                    pending_nudge = (
                        "File sudah berhasil dibuat. Cukup balas konfirmasi singkat, "
                        "JANGAN web_search lagi dan JANGAN kosong."
                    )
                elif wants_file:
                    pending_nudge = (
                        "Responsmu kosong. JANGAN panggil web_search lagi. "
                        "Tulis isi esai/materi lengkap langsung di CHAT sebagai teks biasa "
                        "(jangan dibungkus JSON tool call, jangan pakai write_file). "
                        "Sistem akan otomatis menyimpannya ke file setelah jawabanmu selesai."
                    )
                elif task.tool_calls:
                    pending_nudge = "Lanjutkan dan berikan jawaban akhir berdasarkan hasil tool di atas. Jangan kosong."
                else:
                    pending_nudge = "Jawab singkat atau panggil tool yang diperlukan. Jangan kosong."
                emit({"type": "empty_response_retry", "attempt": empty_retries})
                continue

            if _has_successful_tool(task, "write_file"):
                task.set_status("succeeded")
                task.warnings.append("File sudah dibuat, tetapi model tidak memberikan jawaban akhir (respons kosong).")
                final_content = "File sudah berhasil dibuat. (Model tidak memberi jawaban akhir tambahan.)"
                return TurnResult(task=task, final_content=final_content, events=events)

            task.set_status("failed")
            task.add_error(None, "ollama", "generation_error", "Model mengembalikan respons kosong.")
            final_content = "Model mengembalikan respons kosong; tugas tidak selesai."
            return TurnResult(task=task, final_content=final_content, events=events)

        task.set_status("max_steps_reached")
        final_content = "Tugas dihentikan: batas iterasi model tercapai."
        return TurnResult(task=task, final_content=final_content, events=events)

    except KeyboardInterrupt:
        task.set_status("cancelled")
        return TurnResult(task=task, final_content="Tugas dibatalkan oleh pengguna.", events=events)
    except Exception as exc:
        logger.exception("Unhandled orchestrator error")
        task.set_status("failed")
        task.add_error(None, "orchestrator", "internal_error", str(exc))
        return TurnResult(task=task, final_content="Terjadi kesalahan internal pada orchestrator.", events=events)