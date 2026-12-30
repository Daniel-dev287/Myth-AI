from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import myth_store
from datalab import config as dl_config

_PACKAGES = [
    "numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib",
    "fastapi", "pydantic", "openpyxl", "pypdf", "python-docx", "chromadb",
    "reportlab", "markdown", "beautifulsoup4", "requests",
]
_SECRET_HINTS = ("secret", "token", "password", "api_key", "apikey", "passwd", "pass")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_versions() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name in _PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except Exception:
            try:
                out[name] = importlib.metadata.version(name.replace("_", "-"))
            except Exception:
                continue
    return out


def git_info() -> Dict[str, Any]:
    env_commit = os.environ.get("APP_GIT_COMMIT") or os.environ.get("GIT_COMMIT") or ""
    info: Dict[str, Any] = {"commit": env_commit, "dirty": None, "source": "env" if env_commit else "tidak_diketahui"}
    if not env_commit:
        try:
            root = Path(dl_config.ROOT).resolve().parents[1]
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=2,
            )
            if res.returncode == 0 and res.stdout.strip():
                info["commit"] = res.stdout.strip()
                info["source"] = "git"
                dirty = subprocess.run(
                    ["git", "status", "--porcelain"], cwd=str(root),
                    capture_output=True, text=True, timeout=2,
                )
                info["dirty"] = bool(dirty.stdout.strip()) if dirty.returncode == 0 else None
        except Exception:
            pass
    return info


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, val in value.items():
            low = str(key).lower()
            if any(hint in low for hint in _SECRET_HINTS):
                out[key] = "[disembunyikan]"
            else:
                out[key] = _sanitize(val)
        return out
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _artifact_entries(artifacts: Iterable[Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    seen = set()
    for item in artifacts or []:
        if not item:
            continue
        raw_path = item.get("path") if isinstance(item, dict) else str(item)
        if not raw_path:
            continue
        abs_path = dl_config.abs_path(str(raw_path))
        rel = dl_config.rel(abs_path)
        if rel in seen:
            continue
        seen.add(rel)
        entry: Dict[str, Any] = {
            "path": rel,
            "exists": abs_path.exists() and abs_path.is_file(),
            "sha256": None,
            "size": None,
        }
        if entry["exists"]:
            try:
                entry["sha256"] = file_sha256(abs_path)
                entry["size"] = abs_path.stat().st_size
            except Exception:
                entry["exists"] = False
        if isinstance(item, dict) and item.get("label"):
            entry["label"] = item.get("label")
        entries.append(entry)
    return entries


def canonical_sha256(manifest: Dict[str, Any]) -> str:
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_manifest(*, run_type: str, run_id: str, dataset_id: str,
                   dataset_version: Optional[Dict[str, Any]], config: Dict[str, Any],
                   metrics: Dict[str, Any], artifacts: Iterable[Any],
                   started_at: Optional[str] = None, finished_at: Optional[str] = None,
                   duration_ms: Optional[float] = None,
                   extra: Optional[Dict[str, Any]] = None) -> tuple[Dict[str, Any], str]:
    version = dataset_version or {}
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "created_at": _now(),
        "run_type": run_type,
        "run_id": str(run_id),
        "dataset": {
            "dataset_id": dataset_id,
            "version_id": version.get("id"),
            "version_number": version.get("version_number"),
            "sha256": version.get("sha256"),
            "rows": version.get("rows"),
            "cols": version.get("cols"),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "libraries": library_versions(),
            "git": git_info(),
        },
        "config": _sanitize(config or {}),
        "metrics": _sanitize(metrics or {}),
        "artifacts": _artifact_entries(artifacts or []),
        "timing": {
            "started_at": started_at or _now(),
            "finished_at": finished_at or _now(),
            "duration_ms": round(float(duration_ms), 2) if duration_ms is not None else None,
        },
    }
    if extra:
        manifest["extra"] = _sanitize(extra)
    return manifest, canonical_sha256(manifest)


def save_manifest(*, run_type: str, run_id: str, dataset_id: str,
                  dataset_version: Optional[Dict[str, Any]], manifest: Dict[str, Any],
                  manifest_sha256: str) -> Optional[Dict[str, Any]]:
    manifest_id = myth_store.save_repro_manifest(
        run_type=run_type, run_id=str(run_id), dataset_id=dataset_id,
        dataset_version_id=(dataset_version or {}).get("id"),
        manifest=manifest, manifest_sha256=manifest_sha256,
    )
    if not manifest_id:
        return None
    return {
        "manifest_id": int(manifest_id),
        "manifest_sha256": manifest_sha256,
        "created_at": manifest.get("created_at"),
        "run_type": run_type,
        "run_id": str(run_id),
        "dataset_version": {
            "id": (dataset_version or {}).get("id"),
            "version_number": (dataset_version or {}).get("version_number"),
            "sha256": (dataset_version or {}).get("sha256"),
        },
        "environment": {
            "python": (manifest.get("environment") or {}).get("python"),
            "git": (manifest.get("environment") or {}).get("git"),
            "libraries": manifest.get("environment", {}).get("libraries") or {},
        },
        "timing": manifest.get("timing") or {},
        "artifact_count": len(manifest.get("artifacts") or []),
    }


def manifest_to_markdown(manifest: Dict[str, Any]) -> str:
    env = manifest.get("environment") or {}
    ds = manifest.get("dataset") or {}
    timing = manifest.get("timing") or {}
    lines = [
        f"# Manifest Reproduksibilitas — {manifest.get('run_type', '')} #{manifest.get('run_id', '')}",
        "",
        f"- Dibuat: {manifest.get('created_at', '')}",
        f"- Dataset: `{ds.get('dataset_id', '')}` versi {ds.get('version_number', '-')}",
        f"- SHA-256 dataset: `{ds.get('sha256', '')}`",
        f"- Baris/kolom: {ds.get('rows', '-')}/{ds.get('cols', '-')}",
        f"- Python: {env.get('python', '-')}",
        f"- Platform: {env.get('platform', '-')}",
        f"- Git commit: `{(env.get('git') or {}).get('commit') or 'tidak diketahui'}`",
        f"- Durasi: {timing.get('duration_ms', '-')} ms",
        "",
        "## Konfigurasi",
        "",
        "```json",
        json.dumps(manifest.get("config") or {}, ensure_ascii=False, indent=2, default=str),
        "```",
        "",
        "## Metrik",
        "",
        "```json",
        json.dumps(manifest.get("metrics") or {}, ensure_ascii=False, indent=2, default=str),
        "```",
        "",
        "## Versi Library",
        "",
        "| Library | Versi |",
        "|---|---|",
    ]
    for name, version in sorted((env.get("libraries") or {}).items()):
        lines.append(f"| {name} | {version} |")
    lines.extend(["", "## Artefak", "", "| Path | SHA-256 | Ukuran |", "|---|---|---|"])
    for art in manifest.get("artifacts") or []:
        lines.append(
            f"| `{art.get('path', '')}` | `{art.get('sha256') or '-'}` | {art.get('size', '-')} |"
        )
    if manifest.get("extra"):
        lines.extend([
            "", "## Catatan Tambahan", "", "```json",
            json.dumps(manifest.get("extra"), ensure_ascii=False, indent=2, default=str),
            "```",
        ])
    return "\n".join(lines) + "\n"


def verify_manifest(record: Dict[str, Any]) -> Dict[str, Any]:
    manifest = record.get("manifest") or {}
    checks: List[Dict[str, Any]] = []
    stored_sha = str(record.get("manifest_sha256") or "")
    recomputed = canonical_sha256(manifest)
    checks.append({
        "kind": "manifest", "target": f"manifest:{record.get('id')}",
        "expected": stored_sha, "actual": recomputed, "ok": stored_sha == recomputed,
    })
    ds = manifest.get("dataset") or {}
    version_id = record.get("dataset_version_id") or ds.get("version_id")
    version = myth_store.get_dataset_version(int(version_id)) if version_id else None
    if not version:
        checks.append({
            "kind": "dataset", "target": f"dataset_version:{version_id}",
            "expected": ds.get("sha256"), "actual": None, "ok": False,
            "note": "Versi dataset tidak ditemukan.",
        })
    else:
        path = dl_config.abs_path(str(version.get("file_path") or ""))
        actual = None
        note = ""
        if path.exists() and path.is_file():
            try:
                actual = file_sha256(path)
            except Exception as exc:
                note = f"{type(exc).__name__}: {exc}"
        else:
            note = "File versi dataset tidak ditemukan."
        checks.append({
            "kind": "dataset", "target": str(path.name),
            "expected": ds.get("sha256"), "actual": actual,
            "ok": bool(actual and actual == ds.get("sha256")), "note": note,
        })
    for art in manifest.get("artifacts") or []:
        rel = str(art.get("path") or "")
        path = dl_config.abs_path(rel)
        actual_sha = None
        note = ""
        if path.exists() and path.is_file():
            try:
                actual_sha = file_sha256(path)
            except Exception as exc:
                note = f"{type(exc).__name__}: {exc}"
        else:
            note = "Artefak tidak ditemukan."
        checks.append({
            "kind": "artifact", "target": rel,
            "expected": art.get("sha256"), "actual": actual_sha,
            "ok": bool(actual_sha and actual_sha == art.get("sha256")), "note": note,
        })
    mismatches = [c for c in checks if not c.get("ok")]
    return {
        "ok": len(mismatches) == 0,
        "checked_at": _now(),
        "manifest_id": record.get("id"),
        "manifest_sha256": stored_sha,
        "checks": checks,
        "mismatches": mismatches,
    }


def compare_metrics(original: Dict[str, Any], replay: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, old in (original or {}).items():
        if not isinstance(old, (int, float)) or isinstance(old, bool):
            continue
        new = (replay or {}).get(key)
        if not isinstance(new, (int, float)) or isinstance(new, bool):
            continue
        rows.append({
            "metric": key,
            "original": float(old),
            "replay": float(new),
            "delta": round(float(new) - float(old), 8),
        })
    return rows


def _numeric_metrics(values: Optional[Dict[str, Any]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, val in (values or {}).items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            out[str(key)] = float(val)
    return out


def refinery_metrics(result: Dict[str, Any]) -> Dict[str, float]:
    metrics = _numeric_metrics(result.get("cleaning") or {})
    importance = result.get("importance") or {}
    if isinstance(importance.get("features"), list):
        metrics["n_features_ranked"] = float(len(importance["features"]))
    return metrics


def replay_manifest(record: Dict[str, Any]) -> Dict[str, Any]:
    from datalab import automl as dl_automl
    from datalab import data_utils
    from datalab import refinery as dl_refinery
    from datalab import report as dl_report

    manifest = record.get("manifest") or {}
    run_type = str(manifest.get("run_type") or record.get("run_type") or "")
    ds = manifest.get("dataset") or {}
    dataset_id = str(ds.get("dataset_id") or record.get("dataset_id") or "")
    version_id = record.get("dataset_version_id") or ds.get("version_id")
    version = myth_store.get_dataset_version(int(version_id)) if version_id else None
    if not version:
        raise ValueError("Versi dataset untuk manifest tidak ditemukan; tidak dapat melakukan replay.")
    path = dl_config.abs_path(str(version.get("file_path") or ""))
    if not path.exists() or not path.is_file():
        raise ValueError("File versi dataset tidak ditemukan; tidak dapat melakukan replay.")
    df = data_utils.read_dataframe(path)
    config = manifest.get("config") or {}
    started = _now()
    replay_result: Dict[str, Any]
    replay_metrics: Dict[str, float]
    artifacts: List[Any] = []
    if run_type == "automl":
        target = str(config.get("target") or "")
        if not target:
            raise ValueError("Konfigurasi target tidak ada di manifest.")
        algorithms = config.get("algorithms")
        if not isinstance(algorithms, list) or not algorithms:
            algorithms = None
        replay_result = dl_automl.run_automl(
            df, target, task=str(config.get("task") or "auto"),
            test_size=float(config.get("test_size", 0.2)),
            random_state=int(config.get("random_state", 42)),
            dataset_id=dataset_id, algorithms=algorithms, use_ai=False,
            model=None, summary="", clean=bool(config.get("clean", True)),
            validation_strategy=str(config.get("validation_strategy") or "cv"),
            cv_folds=int(config.get("cv_folds", 5)),
            cv_repeats=int(config.get("cv_repeats", 1)),
            val_size=float(config.get("val_size", 0.2)),
            time_column=config.get("time_column") or None,
            forecast_horizon=int(config.get("forecast_horizon", 1)),
            class_order=config.get("class_order") or None,
            confidence_level=float(config.get("confidence_level", 0.95)),
            bootstrap_iterations=int(config.get("bootstrap_iterations", 300)),
            purge_gap=int(config.get("purge_gap", 0)),
        )
        replay_metrics = _numeric_metrics(replay_result.get("best_metrics") or {})
        artifacts = [replay_result.get("model_artifact")] + [
            (c.get("path") if isinstance(c, dict) else c) for c in (replay_result.get("charts") or [])
        ]
        result_summary = {
            "target": replay_result.get("target"),
            "task": replay_result.get("task"),
            "best_model": replay_result.get("best_model"),
            "best_metrics": replay_result.get("best_metrics") or {},
            "n_rows": replay_result.get("n_rows"),
        }
    elif run_type == "refinery":
        target = config.get("target") or None
        replay_result = dl_refinery.run_refinery(
            dataset={"id": dataset_id, "name": str(config.get("dataset_name") or f"versi_{ds.get('version_number', '')}")},
            df=df, summary="", target=target, model=None, use_ai=False,
            dataset_id=dataset_id,
        )
        replay_metrics = refinery_metrics(replay_result)
        artifacts = [replay_result.get("cleaned_csv")]
        result_summary = {
            "target": replay_result.get("target"),
            "cleaning": replay_result.get("cleaning") or {},
            "cleaned_csv": replay_result.get("cleaned_csv"),
        }
    elif run_type == "report":
        markdown = str(config.get("markdown") or "")
        title = str(config.get("title") or "Laporan Analisis Data")
        figures = config.get("figures") or []
        replay_result = dl_report.build_report(
            markdown_text=markdown, title=title,
            dataset_name=str(config.get("dataset_name") or "dataset"),
            figures=figures, dataset_id=dataset_id,
        )
        replay_metrics = {}
        artifacts = [replay_result.get("docx_path"), replay_result.get("pdf_path"), replay_result.get("md_path")]
        result_summary = {
            "title": replay_result.get("title"),
            "markdown_sha256": hashlib.sha256(str(replay_result.get("markdown") or "").encode("utf-8")).hexdigest(),
        }
    else:
        raise ValueError(f"Jenis manifest '{run_type}' belum mendukung replay.")
    finished = _now()
    comparison = compare_metrics(_numeric_metrics(manifest.get("metrics") or {}), replay_metrics)
    all_match = bool(comparison) and all(abs(row["delta"]) <= 1e-6 for row in comparison)
    replay_config = {**config, "use_ai": False, "replay_of_manifest_id": record.get("id")}
    replay_manifest_obj, replay_sha = build_manifest(
        run_type=f"{run_type}_replay", run_id=str(manifest.get("run_id") or record.get("run_id") or ""),
        dataset_id=dataset_id, dataset_version=version, config=replay_config,
        metrics=replay_metrics, artifacts=artifacts, started_at=started, finished_at=finished,
        extra={
            "replay_of_manifest_id": record.get("id"),
            "replay_of_manifest_sha256": record.get("manifest_sha256"),
            "comparison": comparison,
            "all_metrics_match": all_match,
        },
    )
    replay_saved = None
    try:
        replay_saved = save_manifest(
            run_type=f"{run_type}_replay",
            run_id=str(manifest.get("run_id") or record.get("run_id") or ""),
            dataset_id=dataset_id, dataset_version=version,
            manifest=replay_manifest_obj, manifest_sha256=replay_sha,
        )
    except Exception:
        replay_saved = None
    return {
        "ok": True,
        "manifest_id": record.get("id"),
        "run_type": run_type,
        "replay_manifest": replay_saved,
        "comparison": comparison,
        "all_metrics_match": all_match,
        "metrics_match": all_match if comparison else None,
        "original_metrics": _numeric_metrics(manifest.get("metrics") or {}),
        "replay_metrics": replay_metrics,
        "result": result_summary,
        "note": "Replay memakai versi dataset dan konfigurasi tersimpan dengan mode AI nonaktif agar deterministik.",
    }
