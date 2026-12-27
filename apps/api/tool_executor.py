import contextvars
import json
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from config import get_settings
from schemas import ToolResult

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.schema_path = self.settings.tools_schema_path
        self.tools_schema = self._load_schema(self.schema_path)
        self.schema_by_name: Dict[str, Dict[str, Any]] = {}
        for item in self.tools_schema:
            fn = item.get("function", {})
            name = fn.get("name")
            if not name:
                raise ValueError("Tool schema tanpa nama function.")
            if name in self.schema_by_name:
                raise ValueError(f"Duplicate tool name: {name}")
            self.schema_by_name[name] = fn.get("parameters", {})
        self.handlers: Dict[str, Callable[..., ToolResult]] = {}
        self.log_meta: Dict[str, Dict[str, str]] = {}
        self._register_defaults()

    @staticmethod
    def _load_schema(path: Path):
        if not path.exists():
            raise FileNotFoundError(f"tools_schema.json tidak ditemukan: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("tools_schema.json harus berupa list.")
        return data

    def _register_defaults(self) -> None:
        from db_tools import search_chat_history
        from document_tools import read_document
        from file_tools import create_folder, list_files, read_file, write_file
        from memory_tools import list_memories, recall_memory, remember
        from rag_tools import index_documents, search_knowledge
        from analysis_tools import analyze_data, analyze_pipeline, analyze_stats, plot_data, query_data
        from web_tools import web_fetch, web_search

        self.register("list_files", list_files, {"icon": "📂", "label": "Cek isi folder"})
        self.register("read_file", read_file, {"icon": "👀", "label": "Baca file"})
        self.register("write_file", write_file, {"icon": "📝", "label": "Tulis file"})
        self.register("create_folder", create_folder, {"icon": "📁", "label": "Buat folder"})
        self.register("read_document", read_document, {"icon": "📄", "label": "Baca dokumen"})
        self.register("web_search", web_search, {"icon": "🌐", "label": "Cari di internet"})
        self.register("web_fetch", web_fetch, {"icon": "📄", "label": "Buka halaman web"})
        self.register("search_chat_history", search_chat_history, {"icon": "🗄️", "label": "Cari riwayat obrolan"})
        self.register("remember", remember, {"icon": "🧠", "label": "Simpan memori"})
        self.register("recall_memory", recall_memory, {"icon": "🧠", "label": "Panggil memori"})
        self.register("list_memories", list_memories, {"icon": "🧠", "label": "Lihat semua memori"})
        self.register("index_documents", index_documents, {"icon": "📚", "label": "Index dokumen (RAG)"})
        self.register("search_knowledge", search_knowledge, {"icon": "📚", "label": "Cari pengetahuan (RAG)"})
        self.register("analyze_data", analyze_data, {"icon": "📊", "label": "Analisis data"})
        self.register("query_data", query_data, {"icon": "🔎", "label": "Query data"})
        self.register("plot_data", plot_data, {"icon": "📈", "label": "Buat grafik data"})
        self.register("analyze_stats", analyze_stats, {"icon": "🧮", "label": "Analisis statistik"})
        self.register("analyze_pipeline", analyze_pipeline, {"icon": "🚀", "label": "Pipeline analisis"})
        try:
            import myth_tools

            myth_tools.register(registry=self)
        except Exception:
            logger.warning("Tool tambahan Myth gagal didaftarkan.", exc_info=True)

    def register(self, name: str, func: Callable[..., ToolResult], log_meta: Optional[Dict[str, str]] = None) -> None:
        if name not in self.schema_by_name:
            raise ValueError(f"Tool '{name}' tidak ada di tools_schema.json")
        self.handlers[name] = func
        self.log_meta[name] = log_meta or {}

    def get_tools_schema(self, names=None):
        if names is None:
            return self.tools_schema
        selected = set(names)
        return [
            item for item in self.tools_schema
            if item.get("function", {}).get("name") in selected
        ]

    def validate_arguments(self, name: str, args: Any) -> Optional[ToolResult]:
        schema = self.schema_by_name.get(name)
        if schema is None:
            return ToolResult.failure("unknown_tool", f"Tool '{name}' tidak terdaftar.")
        if not isinstance(args, dict):
            return ToolResult.failure("invalid_arguments", "Argumen tool harus berupa object JSON.")
        try:
            Draft202012Validator(schema).validate(args)
        except ValidationError as exc:
            path = ".".join(str(p) for p in exc.absolute_path) or "root"
            return ToolResult.failure("invalid_arguments", f"Argumen tidak valid di {path}: {exc.message}")
        return None

    def execute(self, name: str, args: Any, timeout: Optional[float] = None) -> ToolResult:
        if name not in self.handlers or name not in self.schema_by_name:
            return ToolResult.failure("unknown_tool", f"Tool '{name}' tidak dikenal.")
        invalid = self.validate_arguments(name, args)
        if invalid is not None:
            return invalid
        fn = self.handlers[name]
        limit = timeout if timeout is not None else self.settings.tool_timeout_seconds
        try:
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tool") as pool:
                future = pool.submit(ctx.run, fn, **args)
                result = future.result(timeout=limit)
        except FutureTimeout:
            return ToolResult.failure("timeout", f"Eksekusi tool '{name}' melebihi {limit} detik.")
        except Exception:
            logger.exception("Internal tool error pada %s", name)
            return ToolResult.failure("internal_error", f"Terjadi kesalahan internal pada tool '{name}'.")
        if not isinstance(result, ToolResult):
            return ToolResult.failure("internal_error", f"Tool '{name}' tidak mengembalikan ToolResult.")
        return result

    def format_log(self, name: str, args: Dict[str, Any]) -> str:
        meta = self.log_meta.get(name, {})
        icon = meta.get("icon", "🔧")
        label = meta.get("label", name)
        if name in ("write_file", "read_file", "read_document", "create_folder", "index_documents", "analyze_data", "query_data", "plot_data", "analyze_stats", "analyze_pipeline"):
            detail = args.get("path", "")
        elif name in ("web_search", "search_chat_history", "search_knowledge", "recall_memory"):
            detail = args.get("query", "")
        elif name == "web_fetch":
            detail = args.get("url", "")
        elif name == "list_files":
            detail = args.get("subdir", ".")
        elif name == "remember":
            detail = args.get("content", "")
        else:
            detail = ""
        return f"{icon} {label}" + (f": {detail}" if detail else "")