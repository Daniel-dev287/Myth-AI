from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config

_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path() -> Path:
    return Path(config.DB_PATH)


def _load() -> dict[str, Any]:
    path = _path()
    if not path.exists():
        return {"datasets": {}, "ml_runs": [], "refinery_runs": [], "reports": [], "messages": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("datasets", "ml_runs", "refinery_runs", "reports", "messages"):
                data.setdefault(key, {} if key == "datasets" else [])
            return data
    except Exception:
        pass
    return {"datasets": {}, "ml_runs": [], "refinery_runs": [], "reports": [], "messages": []}


def _save(data: dict[str, Any]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def init_db() -> None:
    with _LOCK:
        if not _path().exists():
            _save(_load())


def save_dataset(*, id: str, name: str, path: str, sha256: str, rows: int, cols: int,
                 profile: dict[str, Any]) -> None:
    with _LOCK:
        data = _load()
        data["datasets"][id] = {
            "id": id, "name": name, "path": path, "sha256": sha256,
            "rows": int(rows), "cols": int(cols),
            "profile_json": json.dumps(profile, ensure_ascii=False, default=str),
            "created_at": _now(),
        }
        _save(data)


def get_dataset(dataset_id: str) -> dict[str, Any] | None:
    with _LOCK:
        row = _load()["datasets"].get(dataset_id)
    if row:
        row = dict(row)
        row["profile"] = json.loads(row.get("profile_json") or "{}")
        return row
    return None


def list_datasets() -> list[dict[str, Any]]:
    with _LOCK:
        rows = list(_load()["datasets"].values())
    out = []
    for row in sorted(rows, key=lambda r: r.get("created_at") or "", reverse=True):
        item = dict(row)
        item["profile"] = json.loads(item.get("profile_json") or "{}")
        out.append(item)
    return out


def delete_dataset(dataset_id: str) -> None:
    with _LOCK:
        data = _load()
        data["datasets"].pop(dataset_id, None)
        _save(data)


def save_report(*, dataset_id: str, title: str, markdown: str, docx_path: str,
                pdf_path: str, md_path: str) -> int:
    with _LOCK:
        data = _load()
        rid = len(data["reports"]) + 1
        data["reports"].append({
            "id": rid, "dataset_id": dataset_id, "title": title, "markdown": markdown,
            "docx_path": docx_path, "pdf_path": pdf_path, "md_path": md_path, "created_at": _now(),
        })
        _save(data)
        return rid


def list_reports(dataset_id: str) -> list[dict[str, Any]]:
    with _LOCK:
        return [r for r in reversed(_load()["reports"]) if r.get("dataset_id") == dataset_id]


def get_report(report_id: int) -> dict[str, Any] | None:
    with _LOCK:
        for r in _load()["reports"]:
            if r.get("id") == report_id:
                return dict(r)
    return None


def save_ml_run(*, dataset_id: str, target: str, task: str, results: dict[str, Any]) -> int:
    with _LOCK:
        data = _load()
        rid = len(data["ml_runs"]) + 1
        data["ml_runs"].append({
            "id": rid, "dataset_id": dataset_id, "target": target, "task": task,
            "results_json": json.dumps(results, ensure_ascii=False, default=str), "created_at": _now(),
        })
        _save(data)
        return rid


def latest_ml_run(dataset_id: str) -> dict[str, Any] | None:
    with _LOCK:
        runs = [r for r in _load()["ml_runs"] if r.get("dataset_id") == dataset_id]
    if not runs:
        return None
    row = dict(runs[-1])
    row["results"] = json.loads(row.get("results_json") or "{}")
    return row


def save_refinery_run(*, dataset_id: str, target: str, results: dict[str, Any]) -> int:
    with _LOCK:
        data = _load()
        rid = len(data["refinery_runs"]) + 1
        data["refinery_runs"].append({
            "id": rid, "dataset_id": dataset_id, "target": target,
            "results_json": json.dumps(results, ensure_ascii=False, default=str), "created_at": _now(),
        })
        _save(data)
        return rid


def latest_refinery_run(dataset_id: str) -> dict[str, Any] | None:
    with _LOCK:
        runs = [r for r in _load()["refinery_runs"] if r.get("dataset_id") == dataset_id]
    if not runs:
        return None
    row = dict(runs[-1])
    row["results"] = json.loads(row.get("results_json") or "{}")
    return row
