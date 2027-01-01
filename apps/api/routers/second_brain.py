"""Endpoint Second Brain: chat, percakapan, riwayat pesan."""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

import config
import db_tools
import myth_store
from datalab import data_utils
from journal_rag import JournalStore
from providers import PROVIDERS
from tool_executor import ToolRegistry
from verification import build_verification

from . import common
from .models import ChatRequest, ConversationRequest, ConversationUpdateRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    settings = common.settings()
    provider_name = (req.provider or myth_store.get_setting("default_provider", "") or settings.default_provider or "9router").strip().lower()
    if provider_name not in PROVIDERS:
        raise HTTPException(status_code=400, detail=f"Provider tidak dikenal: {provider_name}")
    model = (req.model or myth_store.get_setting("default_model", "") or settings.default_model or "").strip()
    if not model:
        raise HTTPException(status_code=400, detail="Model wajib diisi untuk provider ini.")
    user_text = (req.message or "").strip()
    if not user_text and req.messages:
        for item in reversed(req.messages):
            if item.get("role") == "user":
                user_text = str(item.get("content") or "").strip()
                break
    if not user_text:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    persist = req.conversation_id is not None
    cid = req.conversation_id or 1
    if persist and not myth_store.get_conversation(cid):
        created = db_tools.create_conversation(title=user_text[:80])
        if created:
            cid = created

    messages: List[Dict[str, Any]] = [{"role": "system", "content": config.load_system_prompt(settings)}]
    dataset_evidence: Optional[Dict[str, Any]] = None
    if req.dataset_id:
        row, df = common.load_dataset(req.dataset_id)
        summary = data_utils.summarize_dataframe(df)
        dataset_evidence = {"dataset": row.get("name"), "rows": int(len(df)), "cols": int(len(df.columns)), "profile": row.get("profile"), "summary": summary}
        columns = ", ".join(map(str, df.columns[:60]))
        note = (
            "=== DATASET AKTIF ===\n"
            f"Dataset ID: {row['id']}\nNama: {row.get('name')}\nBaris: {len(df)}, Kolom: {len(df.columns)}\n"
            f"Kolom: {columns}\nPath file: {row.get('path')}\n"
            "Gunakan tool dataset yang relevan (dataset_profile, automl_train, refinery_run, run_python_sandbox, generate_report, "
            "analyze_data/query_data/plot_data/analyze_stats/analyze_pipeline) dan sebutkan dataset_id di argumen. "
            "Jangan mengarang angka; ambil dari hasil tool.\n\n"
            + summary[: settings.max_context_chars]
        )
        messages.append({"role": "system", "content": note})

    if req.messages:
        for item in req.messages[-settings.history_max_messages:]:
            if item.get("role") in ("user", "assistant") and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})
    elif persist:
        history = db_tools.get_recent_messages_for_context(cid, limit=settings.history_max_messages)
        for item in history:
            if item.get("role") in ("user", "assistant") and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})

    before_turn = len(messages)
    request_settings = replace(settings, model_name=model)
    main_module = common.runtime_main()
    try:
        provider = main_module.get_provider(provider_name, request_settings)
        registry = ToolRegistry(request_settings)
        result = main_module.run_turn(
            messages, user_text, conversation_id=cid, settings=request_settings,
            registry=registry, client=provider,
        )
    except Exception as exc:
        logger.exception("Chat gagal")
        raise HTTPException(status_code=502, detail=f"Gagal memproses chat: {exc}") from exc

    evidence: Dict[str, Any] = {
        "tool_calls": [tc.get("result") for tc in result.task.tool_calls],
        "sources": result.task.sources,
    }
    if dataset_evidence:
        evidence["dataset"] = dataset_evidence
    try:
        journal_store = JournalStore()
    except Exception:
        journal_store = None
    try:
        evidence_snippets = myth_store.list_evidence_snippets(limit=200)
    except Exception:
        evidence_snippets = []
    verification = build_verification(
        result.final_content, evidence, result.task.sources,
        store=journal_store, snippets=evidence_snippets,
    )

    if persist:
        new_items = messages[before_turn:]
        final_idx = None
        for i, item in enumerate(new_items):
            if item.get("role") == "assistant" and (item.get("content") or "").strip() and not item.get("tool_calls"):
                final_idx = i
        saved_final = False
        for i, item in enumerate(new_items):
            role = item.get("role")
            if role == "user":
                db_tools.save_message(cid, "user", item.get("content") or "")
            elif role == "assistant":
                meta: Optional[Dict[str, Any]] = {"tool_calls": item.get("tool_calls")} if item.get("tool_calls") else None
                if i == final_idx:
                    meta = {**(meta or {}), "provider": provider_name, "model": model, "sources": result.task.sources,
                            "artifacts": result.task.artifacts, "verification": verification}
                    saved_final = True
                db_tools.save_message(cid, "assistant", item.get("content") or "", metadata=meta)
            elif role == "tool":
                tname = item.get("tool_name") or item.get("name") or "tool"
                db_tools.save_message(
                    cid, "tool", item.get("content") or "", tool_name=tname, tool_call_id=item.get("tool_call_id"),
                    metadata={"name": tname, "tool_name": tname, "tool_call_id": item.get("tool_call_id")},
                )
        if not saved_final and result.final_content:
            db_tools.save_message(
                cid, "assistant", result.final_content,
                metadata={"provider": provider_name, "model": model, "sources": result.task.sources,
                          "artifacts": result.task.artifacts, "verification": verification},
            )
        conv = myth_store.get_conversation(cid)
        if conv and not (conv.get("title") or "").strip():
            myth_store.update_conversation(cid, title=user_text[:80])
        else:
            myth_store.update_conversation(cid)

    return {
        "content": result.final_content,
        "status": result.task.status,
        "provider": provider_name,
        "model": model,
        "conversation_id": cid,
        "events": result.events,
        "tool_calls": result.task.tool_calls,
        "artifacts": result.task.artifacts,
        "sources": result.task.sources,
        "errors": result.task.errors,
        "warnings": result.task.warnings,
        "verification": verification,
    }


@router.post("/conversations")
def create_conversation(req: ConversationRequest | None = None) -> Dict[str, Any]:
    title = (req.title if req and req.title else "Percakapan baru").strip()[:120] or "Percakapan baru"
    new_id = db_tools.create_conversation(title=title)
    if not new_id:
        raise HTTPException(status_code=503, detail="MySQL tidak tersedia untuk membuat percakapan.")
    return myth_store.get_conversation(new_id) or {"id": new_id, "title": title}


@router.get("/conversations")
def conversations() -> Dict[str, Any]:
    return {"conversations": myth_store.list_conversations()}


@router.patch("/conversations/{conversation_id}")
def rename_conversation(conversation_id: int, req: ConversationUpdateRequest) -> Dict[str, Any]:
    if not myth_store.get_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Percakapan tidak ditemukan.")
    title = (req.title or "").strip()[:120]
    if not title:
        raise HTTPException(status_code=400, detail="Judul percakapan tidak boleh kosong.")
    myth_store.update_conversation(conversation_id, title=title)
    return myth_store.get_conversation(conversation_id) or {"id": conversation_id, "title": title}


@router.get("/conversations/{conversation_id}/messages")
def conversation_detail(conversation_id: int) -> Dict[str, Any]:
    conv = myth_store.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Percakapan tidak ditemukan.")
    return {"conversation": conv, "messages": myth_store.conversation_messages(conversation_id)}


@router.delete("/conversations/{conversation_id}")
def remove_conversation(conversation_id: int) -> Dict[str, Any]:
    if not myth_store.get_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Percakapan tidak ditemukan.")
    myth_store.delete_conversation(conversation_id)
    return {"deleted": True, "id": conversation_id}
