import json
from typing import Any, Dict, List

from schemas import ToolResult


def wrap_untrusted_content(tool_name: str, result: ToolResult) -> str:
    content = result.to_tool_content()
    if tool_name in {"web_search", "web_fetch", "read_document"}:
        return (
            f'<untrusted_content source="{tool_name}">\n'
            f"{content}\n"
            "</untrusted_content>"
        )
    return content


def _sanitize_group(group: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    i = 0
    while i < len(group):
        msg = group[i]
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            calls = msg.get("tool_calls") or []
            expected = []
            for call in calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function", {}) if isinstance(call.get("function"), dict) else {}
                cid = call.get("id")
                cname = fn.get("name")
                expected.append((cid, cname, call))
            j = i + 1
            tool_msgs = []
            while j < len(group) and group[j].get("role") == "tool":
                tool_msgs.append(group[j])
                j += 1
            used = set()
            matched = []
            for cid, cname, call in expected:
                found = None
                for k, tm in enumerate(tool_msgs):
                    if k in used:
                        continue
                    if cid and tm.get("tool_call_id") == cid:
                        found = k
                        break
                    if cname and (tm.get("tool_name") == cname or tm.get("name") == cname):
                        found = k
                        break
                if found is not None:
                    used.add(found)
                    matched.append((call, tool_msgs[found]))
            if matched:
                clean_assistant = dict(msg)
                clean_assistant["tool_calls"] = [call for call, _ in matched]
                out.append(clean_assistant)
                for _, tm in matched:
                    clean_tm = dict(tm)
                    tname = clean_tm.get("tool_name") or clean_tm.get("name") or "tool"
                    clean_tm["tool_name"] = tname
                    clean_tm["name"] = tname
                    out.append(clean_tm)
            else:
                clean_assistant = {k: v for k, v in msg.items() if k != "tool_calls"}
                if clean_assistant.get("content"):
                    out.append(clean_assistant)
            i = j
        elif role == "tool":
            # Hanya pertahankan pesan tool bila ada assistant + tool_calls pendahulu.
            prev = out[-1] if out else None
            if prev is not None and prev.get("role") == "assistant" and prev.get("tool_calls"):
                clean_tm = dict(msg)
                tname = clean_tm.get("tool_name") or clean_tm.get("name") or "tool"
                clean_tm["tool_name"] = tname
                clean_tm["name"] = tname
                out.append(clean_tm)
            i += 1
        else:
            out.append(msg)
            i += 1
    return out


def _messages_chars(msgs: List[Dict[str, Any]]) -> int:
    total = 0
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        elif c is not None:
            total += len(str(c))
    return total


def trim_messages(
    messages: List[Dict[str, Any]],
    max_groups: int = 10,
    max_messages: int = 40,
    max_chars: int = 0,
) -> List[Dict[str, Any]]:
    if not messages:
        return []
    system_msgs = [dict(m) for m in messages if m.get("role") == "system"]
    non_system = [dict(m) for m in messages if m.get("role") != "system"]

    groups: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    for msg in non_system:
        if msg.get("role") == "user":
            if current:
                groups.append(current)
            current = [msg]
        else:
            if current:
                current.append(msg)
    if current:
        groups.append(current)

    sanitized_groups = [_sanitize_group(g) for g in groups]
    sanitized_groups = [g for g in sanitized_groups if g]

    if max_groups > 0 and len(sanitized_groups) > max_groups:
        sanitized_groups = sanitized_groups[-max_groups:]

    total = sum(len(g) for g in sanitized_groups)
    while max_messages > 0 and total > max_messages and len(sanitized_groups) > 1:
        removed = sanitized_groups.pop(0)
        total -= len(removed)

    if max_chars and max_chars > 0:
        def current_chars():
            flat_tmp = [m for g in sanitized_groups for m in g]
            return _messages_chars(flat_tmp)
        while len(sanitized_groups) > 1 and current_chars() > max_chars:
            sanitized_groups.pop(0)

    flat: List[Dict[str, Any]] = []
    for g in sanitized_groups:
        flat.extend(g)
    return system_msgs + flat