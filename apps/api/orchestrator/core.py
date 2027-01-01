"""Orkestrasi satu giliran percakapan (run_turn)."""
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

from orchestrator.tools import ANALYSIS_KEYWORDS, CLAIMS_DONE_PHRASES, CREATE_KEYWORDS, EXPLICIT_CREATE_KEYWORDS, MAX_EMPTY_RETRIES, MAX_FILE_NUDGES, MAX_WEB_SEARCH_PER_TURN, PROMISE_FILE_PHRASES, READ_ONLY_KEYWORDS, STRONG_EDIT_VERBS, _extract_filename_from_user, _find_missing_referenced_files, _select_tool_names, _strip_negated_edit_intent
from orchestrator.context import _cap_tool_content, _msg_to_dict
from orchestrator.pipeline import _count_successful_tool, _has_successful_export, _has_successful_tool, _pipeline_duplicate_reason, _successful_pipeline

def _make_client(settings):
    return get_provider(settings.default_provider or "9router", settings)


def _classify_llm_error(exc: Exception) -> str:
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
                "num_predict": settings.num_predict,
                "temperature": settings.temperature,
            }

            selected_tool_names = _select_tool_names(user_input, messages, used_tool_names)
            provider_name = getattr(client, "name", None) or "9router"
            try:
                response = client.chat(
                    model=settings.model_name,
                    messages=messages_for_model,
                    tools=registry.get_tools_schema(selected_tool_names),
                    options=options,
                )
            except Exception as exc:
                err_type = _classify_llm_error(exc)
                logger.exception("Error model (%s): %s", provider_name, exc)
                task.set_status("failed")
                task.add_error(None, provider_name, err_type, str(exc))
                final_content = f"Gagal memanggil model ({err_type})."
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
            task.add_error(None, getattr(client, "name", None) or "9router", "generation_error", "Model mengembalikan respons kosong.")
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
