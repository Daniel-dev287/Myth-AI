"""Worker proses terpisah untuk eksekusi tool Myth AI.

Dipanggil sebagai subprocess:

    python tool_worker.py

Payload diterima sebagai JSON di stdin:

    {"name": "list_files", "args": {...}, "conversation_id": 12}

Hasil ToolResult ditulis sebagai JSON ke stdout. Semua output tool lain
(diarahkan ke stderr agar protokol stdout tetap bersih).
"""

from __future__ import annotations

import importlib
import json
import logging
import sys
from typing import Any, Callable, Dict, Optional, Tuple

from schemas import ToolResult

logger = logging.getLogger(__name__)

# Spec modul:fungsi untuk seluruh tool bawaan. Worker hanya mengimpor modul
# yang dibutuhkan, bukan seluruh registry.
WORKER_SPECS: Dict[str, Tuple[str, str]] = {
    "list_files": ("file_tools", "list_files"),
    "read_file": ("file_tools", "read_file"),
    "write_file": ("file_tools", "write_file"),
    "create_folder": ("file_tools", "create_folder"),
    "read_document": ("document_tools", "read_document"),
    "web_search": ("web_tools", "web_search"),
    "web_fetch": ("web_tools", "web_fetch"),
    "search_chat_history": ("db_tools", "search_chat_history"),
    "remember": ("memory_tools", "remember"),
    "recall_memory": ("memory_tools", "recall_memory"),
    "list_memories": ("memory_tools", "list_memories"),
    "index_documents": ("rag_tools", "index_documents"),
    "search_knowledge": ("rag_tools", "search_knowledge"),
    "analyze_data": ("analysis_tools", "analyze_data"),
    "query_data": ("analysis_tools", "query_data"),
    "plot_data": ("analysis_tools", "plot_data"),
    "analyze_stats": ("analysis_tools", "analyze_stats"),
    "analyze_pipeline": ("analysis_tools", "analyze_pipeline"),
    "search_journals": ("myth_tools", "search_journals"),
    "dataset_profile": ("myth_tools", "dataset_profile"),
    "automl_train": ("myth_tools", "automl_train"),
    "refinery_run": ("myth_tools", "refinery_run"),
    "run_python_sandbox": ("myth_tools", "run_python_sandbox"),
    "generate_report": ("myth_tools", "generate_report"),
}


def resolve_tool(name: str) -> Callable[..., ToolResult]:
    spec = WORKER_SPECS.get(name)
    if not spec:
        raise KeyError(f"Tool '{name}' tidak memiliki spec worker.")
    module_name, attr_name = spec
    module = importlib.import_module(module_name)
    fn = getattr(module, attr_name)
    if not callable(fn):
        raise TypeError(f"{module_name}.{attr_name} bukan fungsi yang bisa dipanggil.")
    return fn


def run_tool(name: str, args: Dict[str, Any], conversation_id: Optional[int] = None) -> ToolResult:
    from db_tools import set_current_conversation_id

    set_current_conversation_id(conversation_id)
    handler = resolve_tool(name)
    result = handler(**args)
    if not isinstance(result, ToolResult):
        return ToolResult.failure(
            "internal_error",
            f"Tool '{name}' tidak mengembalikan ToolResult.",
        )
    return result


def main() -> int:
    protocol_stdout = sys.stdout
    # Output library/tool tidak boleh mencampuri protokol JSON di stdout.
    sys.stdout = sys.stderr
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        if not isinstance(payload, dict):
            raise ValueError("Payload worker harus berupa object JSON.")
        name = str(payload.get("name") or "")
        args = payload.get("args")
        conversation_id = payload.get("conversation_id")
        if not isinstance(args, dict):
            raise ValueError("Argumen tool harus berupa object JSON.")
        if conversation_id is not None:
            conversation_id = int(conversation_id)
        result = run_tool(name, args, conversation_id)
    except Exception as exc:
        logger.debug("Worker tool gagal", exc_info=True)
        result = ToolResult.failure(
            "internal_error",
            f"Terjadi kesalahan internal pada worker tool: {exc}",
        )
    protocol_stdout.write(result.to_tool_content())
    protocol_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
