import json
import logging
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from config import get_settings
from schemas import ToolResult

logger = logging.getLogger(__name__)

_TOOL_WORKER = Path(__file__).resolve().with_name("tool_worker.py")


def _tool_result_from_dict(data: Dict[str, Any]) -> ToolResult:
    return ToolResult(
        ok=bool(data.get("ok")),
        data=data.get("data"),
        error=data.get("error"),
        error_type=data.get("error_type"),
        metadata=data.get("metadata") or {},
        retryable=bool(data.get("retryable")),
    )


def _process_finished(proc: Any) -> bool:
    if hasattr(proc, "poll"):
        return proc.poll() is not None
    return not proc.is_alive()


def _wait_process(proc: Any, timeout: float = 1.0) -> None:
    if hasattr(proc, "wait"):
        try:
            proc.wait(timeout=timeout)
        except Exception:
            pass
    else:
        try:
            proc.join(timeout=timeout)
        except Exception:
            pass


def _terminate_process_group(proc: Any) -> None:
    """Hentikan proses worker beserta anak prosesnya, lalu pastikan benar-benar mati."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if _process_finished(proc):
            break
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, AttributeError):
            try:
                proc.terminate()
            except Exception:
                pass
        _wait_process(proc)
    if not _process_finished(proc):
        try:
            proc.kill()
        except Exception:
            pass
        _wait_process(proc)


def _fork_worker(
    handler: Callable[..., ToolResult],
    args: Dict[str, Any],
    conversation_id: Optional[int],
    conn: Any,
) -> None:
    """Target worker fork untuk handler kustom yang tidak bisa di-import ulang."""
    try:
        os.setsid()
    except OSError:
        pass
    try:
        from db_tools import set_current_conversation_id

        set_current_conversation_id(conversation_id)
        result = handler(**args)
        if not isinstance(result, ToolResult):
            result = ToolResult.failure(
                "internal_error",
                f"Tool tidak mengembalikan ToolResult: {type(result).__name__}",
            )
        conn.send(json.dumps(result.to_dict(), ensure_ascii=False, default=str))
    except Exception as exc:
        logger.exception("Worker fork tool gagal")
        conn.send(json.dumps(
            ToolResult.failure("internal_error", f"Terjadi kesalahan internal pada tool: {exc}").to_dict(),
            ensure_ascii=False,
        ))
    finally:
        conn.close()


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
        self.handler_specs: Dict[str, str] = {}
        self.handler_modes: Dict[str, str] = {}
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

    def register(
        self,
        name: str,
        func: Callable[..., ToolResult],
        log_meta: Optional[Dict[str, str]] = None,
        isolation: str = "auto",
    ) -> None:
        if name not in self.schema_by_name:
            raise ValueError(f"Tool '{name}' tidak ada di tools_schema.json")
        if isolation not in ("auto", "subprocess", "fork", "thread"):
            raise ValueError(f"Mode isolasi tool tidak dikenal: {isolation}")
        if isolation == "auto":
            # Fork memberi isolasi proses tanpa kehilangan konfigurasi/monkeypatch
            # yang sudah dimuat di proses induk. Mode subprocess tetap tersedia.
            isolation = "fork"
        self.handlers[name] = func
        self.handler_specs[name] = f"{func.__module__}:{func.__qualname__}"
        self.handler_modes[name] = isolation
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
        limit = timeout if timeout is not None else self.settings.tool_timeout_seconds
        fn = self.handlers[name]
        mode = self.handler_modes.get(name, "fork")
        try:
            from db_tools import get_current_conversation_id

            conversation_id = get_current_conversation_id()
        except Exception:
            conversation_id = None

        try:
            if mode == "fork":
                return self._execute_fork(fn, args, limit, conversation_id)
            return self._execute_subprocess(name, args, limit, conversation_id)
        except Exception:
            logger.exception("Internal tool error pada %s", name)
            return ToolResult.failure("internal_error", f"Terjadi kesalahan internal pada tool '{name}'.")

    def _execute_subprocess(
        self,
        name: str,
        args: Dict[str, Any],
        limit: float,
        conversation_id: Optional[int],
    ) -> ToolResult:
        payload = json.dumps({"name": name, "args": args, "conversation_id": conversation_id}, ensure_ascii=False)
        proc = subprocess.Popen(
            [sys.executable, str(_TOOL_WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=str(_TOOL_WORKER.parent),
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(payload, timeout=limit)
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc)
            return ToolResult.failure("timeout", f"Eksekusi tool '{name}' melebihi {limit} detik; proses dihentikan.")

        if proc.returncode != 0 or not (stdout or "").strip():
            tail = (stderr or "").strip().splitlines()[-8:]
            detail = " | ".join(tail) if tail else f"exit code {proc.returncode}"
            return ToolResult.failure("internal_error", f"Worker tool '{name}' gagal: {detail}")
        try:
            result = _tool_result_from_dict(json.loads(stdout))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            return ToolResult.failure("internal_error", f"Respons worker tool '{name}' tidak valid: {exc}")
        return result

    def _execute_fork(
        self,
        fn: Callable[..., ToolResult],
        args: Dict[str, Any],
        limit: float,
        conversation_id: Optional[int],
    ) -> ToolResult:
        ctx = multiprocessing.get_context("fork")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_fork_worker,
            args=(fn, args, conversation_id, child_conn),
            name=f"myth-tool-{fn.__name__}",
            daemon=True,
        )
        proc.start()
        child_conn.close()
        deadline = time.monotonic() + limit
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _terminate_process_group(proc)
                    return ToolResult.failure("timeout", f"Eksekusi tool melebihi {limit} detik; proses dihentikan.")
                if not parent_conn.poll(min(remaining, 0.05)):
                    if proc.exitcode is not None and not parent_conn.poll(0):
                        raise RuntimeError(f"Worker tool berhenti tanpa hasil (exit {proc.exitcode}).")
                    continue
                raw = parent_conn.recv()
                result = _tool_result_from_dict(json.loads(raw))
                proc.join(timeout=1.0)
                return result
        finally:
            parent_conn.close()
            if proc.is_alive():
                _terminate_process_group(proc)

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
