import sys
from config import ensure_directories, get_settings, load_system_prompt
from db_tools import (
    clear_conversation_history,
    ensure_schema,
    extract_candidate_memories,
    get_or_create_default_conversation,
    get_recent_messages_for_context,
    save_message,
    set_current_conversation_id,
)
from run_turn import run_turn
from tool_executor import ToolRegistry
from utils import trim_messages


def _print_persistence_error(context: str, err: str) -> None:
    print(f"⚠️  Peringatan persistensi ({context}): {err}")

PASTE_END_MARKERS = ('"""', ".")

def _read_multiline(first_line: str = "") -> str:
    lines = [first_line] if first_line else []
    while True:
        line = input("... ")
        if line.strip() in PASTE_END_MARKERS:
            break
        lines.append(line)
    return "\n".join(lines).strip()

def _read_continuation(first_line: str) -> str:
    text = first_line
    while text.endswith("\\"):
        text = text[:-1].rstrip() + "\n" + input("... ").strip()
    return text.strip()

def chat_loop() -> None:
    settings = get_settings()
    ensure_directories(settings)

    schema_res = ensure_schema()
    if not schema_res.ok:
        print(f"⚠️  Database belum siap: {schema_res.error}")
        print("   Chat tetap bisa dipakai, tetapi riwayat tidak akan tersimpan sampai MySQL siap.")

    conversation_id = get_or_create_default_conversation()
    if conversation_id is None:
        conversation_id = 1
        print("⚠️  Tidak bisa membuat/membaca conversation di MySQL; memakai conversation_id fallback 1.")
    set_current_conversation_id(conversation_id)

    system_prompt = load_system_prompt(settings)
    history = get_recent_messages_for_context(conversation_id, limit=settings.history_max_messages) or []
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages = trim_messages(
        messages,
        max_groups=settings.history_window_turns,
        max_messages=settings.history_max_messages,
        max_chars=settings.max_context_chars,
    )

    registry = ToolRegistry(settings)

    print("=" * 60)
    print(f"  🤖 Asisten Lokal — {settings.model_name}")
    print(f"  📁 Workplace : {settings.workplace_dir}")
    print(f"  📝 Prompt    : {settings.system_prompt_path}")
    print(f"  🗄️  Conversation ID : {conversation_id}")
    print(f"  🌐 Internet  : ✅ aktif (TLS verify + SSRF protection)")
    print("=" * 60)
    print("\n🤖 Halo! Aku asisten pribadimu 😄")
    print("   Perintah: exit | clear_context | clear_history --confirm | reload | status | /paste")
    print('   Multi-baris: ketik /paste lalu tempel prompt, akhiri dengan baris """ atau .')
    print("   Sambung baris: akhiri baris dengan \\ lalu lanjut di baris berikutnya.\n")

    while True:
        try:
            user_input = input("user : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Sampai jumpa!")
            break

        if not user_input:
            continue

        if user_input == "/paste" or user_input.startswith("/paste ") or user_input.startswith('"""'):
            first_line = user_input[len("/paste"):].strip() if user_input.startswith("/paste") else ""
            try:
                user_input = _read_multiline(first_line)
            except KeyboardInterrupt:
                print("\n🤖 Paste dibatalkan.")
                continue
            except EOFError:
                print("\n\n👋 Sampai jumpa!")
                break
            if not user_input:
                print("🤖 Paste kosong dibatalkan.")
                continue
        else:
            try:
                user_input = _read_continuation(user_input)
            except (EOFError, KeyboardInterrupt):
                print("\n🤖 Input lanjutan dibatalkan.")
                continue

        cmd = user_input.lower()
        if cmd in ("exit", "quit", "keluar"):
            print("\n🤖 Sip, sampai jumpa bang! 👋")
            break

        if cmd in ("clear", "clear_context", "reset"):
            system_prompt = load_system_prompt(settings)
            messages = [{"role": "system", "content": system_prompt}]
            print("🤖 clear_context: konteks di layar direset. Riwayat di database TIDAK dihapus.")
            continue

        if cmd.startswith("clear_history"):
            if "--confirm" not in user_input.lower():
                print("🤖 Untuk menghapus riwayat DB conversation ini, jalankan: clear_history --confirm")
                continue
            res = clear_conversation_history(conversation_id)
            if not res.ok:
                print(f"⚠️  Gagal menghapus riwayat: {res.error}")
            else:
                messages = [{"role": "system", "content": load_system_prompt(settings)}]
                print("🤖 Riwayat database untuk conversation ini sudah dihapus.")
            continue

        if cmd == "reload":
            system_prompt = load_system_prompt(settings)
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] = system_prompt
            else:
                messages.insert(0, {"role": "system", "content": system_prompt})
            print("🤖 Prompt di-reload dari file; konteks percakapan aktif tetap dipertahankan. ✨")
            continue

        if cmd == "status":
            print(f"Model: {settings.model_name}")
            print(f"Conversation ID: {conversation_id}")
            print(f"Workplace: {settings.workplace_dir}")
            print(f"DB ready: {schema_res.ok}")
            print(f"Jumlah pesan di konteks aktif: {len(messages)}")
            continue

        user_msg = {"role": "user", "content": user_input}
        messages.append(user_msg)

        persist_user = save_message(conversation_id, "user", user_input)
        if not persist_user.ok:
            _print_persistence_error("user", persist_user.error or "unknown")
            print("   (Pesan user tetap diproses, tetapi tidak tersimpan di DB.)")

        before_turn = len(messages)
        turn_result = run_turn(
            messages,
            user_input,
            conversation_id=conversation_id,
            settings=settings,
            registry=registry,
            event_callback=lambda ev: print(f"   [{ev.get('log')}]") if ev.get("type") == "tool_start" and ev.get("log") else None,
        )

        new_messages = messages[before_turn:]
        persistence_errors = []
        last_assistant_id = None
        for m in new_messages:
            role = m.get("role")
            if role == "assistant":
                meta = {"tool_calls": m.get("tool_calls")} if m.get("tool_calls") else None
                res = save_message(conversation_id, "assistant", m.get("content") or "", metadata=meta)
                if res.ok:
                    last_assistant_id = res.record_id
                else:
                    persistence_errors.append(res.error or "unknown")
            elif role == "tool":
                tname = m.get("tool_name") or m.get("name") or "tool"
                meta = {"name": tname, "tool_name": tname, "tool_call_id": m.get("tool_call_id")}
                res = save_message(
                    conversation_id,
                    "tool",
                    m.get("content") or "",
                    tool_name=tname,
                    tool_call_id=m.get("tool_call_id"),
                    metadata=meta,
                )
                if not res.ok:
                    persistence_errors.append(res.error or "unknown")
        for err in persistence_errors:
            _print_persistence_error("assistant/tool", err)
        if persistence_errors:
            turn_result.persistence_errors = persistence_errors

        if turn_result.final_content:
            print(f"\n🤖 {turn_result.final_content}")
        else:
            print("\n🤖 (Tidak ada jawaban akhir; lihat status task di bawah.)")

        if turn_result.task.status != "succeeded":
            print(f"⚠️  Status task: {turn_result.task.status}")
            if turn_result.task.errors:
                print(f"   Error tercatat: {len(turn_result.task.errors)}")
        if turn_result.task.warnings:
            for w in turn_result.task.warnings:
                print(f"ℹ️  {w}")

        if last_assistant_id is not None and turn_result.final_content:
            mem_results = extract_candidate_memories(
                conversation_id,
                user_input,
                turn_result.final_content,
                source_message_id=last_assistant_id,
            )
            for mem_res in mem_results:
                if not mem_res.ok:
                    _print_persistence_error("memory", mem_res.error or "unknown")

        messages = trim_messages(
            messages,
            max_groups=settings.history_window_turns,
            max_messages=settings.history_max_messages,
            max_chars=settings.max_context_chars,
        )


if __name__ == "__main__":
    chat_loop()