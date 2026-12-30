from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import myth_store
from datalab import config as dl_config


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def public_version(version: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not version:
        return None
    return {
        "id": version.get("id"),
        "dataset_id": version.get("dataset_id"),
        "version_number": version.get("version_number"),
        "parent_version_id": version.get("parent_version_id"),
        "sha256": version.get("sha256"),
        "rows": version.get("rows"),
        "cols": version.get("cols"),
        "change_type": version.get("change_type"),
        "change_summary": version.get("change_summary"),
        "params": version.get("params") or {},
        "source_run_type": version.get("source_run_type"),
        "source_run_id": version.get("source_run_id"),
        "is_current": bool(version.get("is_current")),
        "created_at": str(version.get("created_at") or ""),
    }


def public_event(event: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": event.get("id"),
        "dataset_id": event.get("dataset_id"),
        "version_id": event.get("version_id"),
        "parent_version_id": event.get("parent_version_id"),
        "event_type": event.get("event_type"),
        "description": event.get("description") or "",
        "params": event.get("params") or {},
        "rows_before": event.get("rows_before"),
        "rows_after": event.get("rows_after"),
        "cols_before": event.get("cols_before"),
        "cols_after": event.get("cols_after"),
        "source_run_type": event.get("source_run_type"),
        "source_run_id": event.get("source_run_id"),
        "created_at": str(event.get("created_at") or ""),
    }


def ensure_initial_version(dataset: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    dataset_id = str(dataset.get("id") or "")
    if not dataset_id:
        return None
    versions = myth_store.list_dataset_versions(dataset_id)
    if versions:
        current = next((v for v in versions if v.get("is_current")), None)
        if not current:
            current = versions[-1]
            myth_store.set_current_dataset_version(dataset_id, int(current["id"]))
            current = myth_store.get_dataset_version(int(current["id"]))
        if not dataset.get("original_version_id"):
            myth_store.set_dataset_lineage_pointers(
                dataset_id, original_version_id=int(versions[0]["id"]),
            )
        if not dataset.get("current_version_id") and current:
            myth_store.set_dataset_lineage_pointers(
                dataset_id, current_version_id=int(current["id"]),
            )
        return current
    path = dl_config.abs_path(str(dataset.get("path") or ""))
    if not path.exists():
        return None
    sha = str(dataset.get("sha256") or "")
    if not sha:
        sha = _sha256_file(path)
    version_id = myth_store.save_dataset_version(
        dataset_id=dataset_id, version_number=1, parent_version_id=None,
        file_path=str(dataset.get("path") or dl_config.rel(path)), sha256=sha,
        rows=int(dataset.get("rows") or 0), cols=int(dataset.get("cols") or 0),
        profile=dataset.get("profile") or {}, change_type="upload",
        change_summary="Unggah dataset asli", params={"filename": dataset.get("name", "")},
        source_run_type="upload", source_run_id=None, is_current=True,
    )
    if not version_id:
        return None
    myth_store.set_dataset_lineage_pointers(
        dataset_id, current_version_id=int(version_id), original_version_id=int(version_id),
    )
    myth_store.save_lineage_event(
        dataset_id=dataset_id, version_id=int(version_id), parent_version_id=None,
        event_type="upload", description="Dataset asli diunggah dan disimpan sebagai versi 1.",
        params={"filename": dataset.get("name", ""), "sha256": sha},
        rows_before=0, rows_after=int(dataset.get("rows") or 0),
        cols_before=0, cols_after=int(dataset.get("cols") or 0),
        source_run_type="upload",
    )
    return myth_store.get_dataset_version(int(version_id))


def get_current_version(dataset_id: str) -> Optional[Dict[str, Any]]:
    dataset = myth_store.get_dataset(dataset_id)
    if not dataset:
        return None
    return ensure_initial_version(dataset)


def log_operation(*, dataset_id: str, event_type: str, description: str = "",
                  params: Optional[Dict[str, Any]] = None, source_run_type: Optional[str] = None,
                  source_run_id: Optional[str] = None, rows_after: Optional[int] = None,
                  cols_after: Optional[int] = None) -> Optional[int]:
    current = get_current_version(dataset_id)
    return myth_store.save_lineage_event(
        dataset_id=dataset_id, version_id=int(current["id"]) if current else None,
        parent_version_id=int(current["id"]) if current else None,
        event_type=event_type, description=description, params=params or {},
        rows_before=int(current["rows"]) if current else None,
        rows_after=int(rows_after) if rows_after is not None else (int(current["rows"]) if current else None),
        cols_before=int(current["cols"]) if current else None,
        cols_after=int(cols_after) if cols_after is not None else (int(current["cols"]) if current else None),
        source_run_type=source_run_type, source_run_id=source_run_id,
    )


def register_derived_version(*, dataset_id: str, source_file: str | Path,
                             change_type: str, change_summary: str,
                             params: Optional[Dict[str, Any]] = None,
                             source_run_type: Optional[str] = None,
                             source_run_id: Optional[str] = None,
                             rows: Optional[int] = None, cols: Optional[int] = None,
                             profile: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    dataset = myth_store.get_dataset(dataset_id)
    if not dataset:
        raise ValueError("Dataset tidak ditemukan.")
    current = ensure_initial_version(dataset)
    if not current:
        raise ValueError("Gagal membuat versi awal dataset.")
    src = dl_config.abs_path(str(source_file))
    if not src.exists() or not src.is_file():
        raise ValueError("File hasil transformasi tidak ditemukan.")
    sha = _sha256_file(src)
    if rows is None or cols is None or profile is None:
        from datalab import data_utils

        df = data_utils.read_dataframe(src)
        if rows is None:
            rows = int(len(df))
        if cols is None:
            cols = int(len(df.columns))
        if profile is None:
            profile = data_utils.profile_dataframe(df)
    if sha == current.get("sha256"):
        myth_store.save_lineage_event(
            dataset_id=dataset_id, version_id=int(current["id"]),
            parent_version_id=int(current["id"]), event_type=change_type,
            description=f"{change_summary} (isi dataset identik; tidak dibuat versi baru).",
            params=params or {}, rows_before=int(current["rows"]), rows_after=int(rows),
            cols_before=int(current["cols"]), cols_after=int(cols),
            source_run_type=source_run_type, source_run_id=source_run_id,
        )
        result = dict(current)
        result["created_new_version"] = False
        return result
    versions = myth_store.list_dataset_versions(dataset_id)
    next_number = max(int(v.get("version_number") or 0) for v in versions) + 1
    dest_dir = dl_config.DATA_DIR / "versions" / dataset_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix or ".csv"
    dest = dest_dir / f"v{next_number}_{sha[:12]}{suffix}"
    shutil.copy2(src, dest)
    rel_path = dl_config.rel(dest)
    new_id = myth_store.save_dataset_version(
        dataset_id=dataset_id, version_number=next_number,
        parent_version_id=int(current["id"]), file_path=rel_path, sha256=sha,
        rows=int(rows), cols=int(cols), profile=profile or {},
        change_type=change_type, change_summary=change_summary, params=params or {},
        source_run_type=source_run_type, source_run_id=source_run_id, is_current=True,
    )
    if not new_id:
        dest.unlink(missing_ok=True)
        raise ValueError("Gagal menyimpan versi dataset baru.")
    myth_store.set_current_dataset_version(dataset_id, int(new_id))
    myth_store.save_lineage_event(
        dataset_id=dataset_id, version_id=int(new_id),
        parent_version_id=int(current["id"]), event_type=change_type,
        description=change_summary, params=params or {},
        rows_before=int(current["rows"]), rows_after=int(rows),
        cols_before=int(current["cols"]), cols_after=int(cols),
        source_run_type=source_run_type, source_run_id=source_run_id,
    )
    new_version = myth_store.get_dataset_version(int(new_id))
    if new_version:
        new_version["created_new_version"] = True
    return new_version


def restore_version(dataset_id: str, version_id: int) -> Optional[Dict[str, Any]]:
    target = myth_store.get_dataset_version(int(version_id))
    if not target or target.get("dataset_id") != dataset_id:
        return None
    current = get_current_version(dataset_id)
    if not current:
        return None
    if int(current["id"]) == int(target["id"]):
        log_operation(
            dataset_id=dataset_id, event_type="restore",
            description=f"Permintaan restore ke versi {target['version_number']} (sudah versi aktif).",
            params={"restored_from_version_id": int(target["id"])},
        )
        return current
    src = dl_config.abs_path(str(target.get("file_path") or ""))
    if not src.exists():
        raise ValueError("File versi yang akan di-restore tidak ditemukan.")
    return register_derived_version(
        dataset_id=dataset_id, source_file=src, change_type="restore",
        change_summary=f"Restore dari versi {target['version_number']}.",
        params={
            "restored_from_version_id": int(target["id"]),
            "restored_from_version_number": int(target["version_number"]),
            "restored_from_sha256": target.get("sha256"),
        },
        rows=int(target.get("rows") or 0), cols=int(target.get("cols") or 0),
        profile=target.get("profile") or {},
    )


def lineage_payload(dataset_id: str) -> Optional[Dict[str, Any]]:
    dataset = myth_store.get_dataset(dataset_id)
    if not dataset:
        return None
    current = ensure_initial_version(dataset)
    versions = myth_store.list_dataset_versions(dataset_id)
    events = myth_store.list_lineage_events(dataset_id)
    return {
        "dataset_id": dataset_id,
        "current_version": public_version(current),
        "versions": [public_version(v) for v in versions],
        "events": [public_event(e) for e in events],
    }
