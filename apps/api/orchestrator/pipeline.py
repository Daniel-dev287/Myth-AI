"""Deteksi pipeline analisis yang sudah berhasil & pencegah duplikasi."""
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
