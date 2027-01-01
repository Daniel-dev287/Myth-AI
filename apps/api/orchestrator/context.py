"""Konteks percakapan: konversi pesan, kompaksi & pembatasan konten tool."""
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

from orchestrator.tools import _normalize_tool_call

TOOL_CONTENT_LIMIT = 1500


ANALYSIS_TOOL_CONTENT_LIMIT = 2800


TOOL_CONTENT_TOTAL_LIMIT = 3000


ANALYSIS_TOOLS = {"analyze_data", "query_data", "analyze_stats", "analyze_pipeline"}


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
