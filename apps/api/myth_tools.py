from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from schemas import ToolResult

logger = logging.getLogger(__name__)


def _dataset_frame(dataset_id: str):
    from datalab import data_utils
    import myth_store

    rec = myth_store.get_dataset(str(dataset_id or "").strip())
    if not rec:
        return None, None, ToolResult.failure("not_found", f"Dataset '{dataset_id}' tidak ditemukan.")
    try:
        df = data_utils.load_dataset_frame(rec)
    except Exception as exc:
        return rec, None, ToolResult.failure("load_error", f"Gagal memuat dataset: {exc}")
    return rec, df, None


def search_journals(query: str, top_k: int = 5) -> ToolResult:
    try:
        from journal_rag import JournalStore

        if not isinstance(query, str) or not query.strip():
            return ToolResult.failure("invalid_arguments", "Query tidak boleh kosong.")
        store = JournalStore()
        if not store.list_documents():
            return ToolResult.failure("empty_index", "Belum ada jurnal yang di-index.")
        results = store.search(query, top_k=int(top_k))
        return ToolResult.success(
            {"query": query, "results": results},
            metadata={"result_count": len(results), "sources": [
                {"title": r["title"], "authors": r["authors"], "year": r["year"], "page": r["page"], "doc_id": r["doc_id"]}
                for r in results
            ]},
        )
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal mencari jurnal: {exc}")


def dataset_profile(dataset_id: str) -> ToolResult:
    try:
        from datalab import data_utils

        rec, df, err = _dataset_frame(dataset_id)
        if err:
            return err
        profile = data_utils.profile_dataframe(df)
        summary = data_utils.summarize_dataframe(df)
        return ToolResult.success(
            {"dataset_id": rec["id"], "name": rec.get("name"), "rows": int(len(df)), "cols": int(len(df.columns)),
             "profile": profile, "summary": summary},
            metadata={"dataset_id": rec["id"]},
        )
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal profil dataset: {exc}")


def automl_train(
    dataset_id: str,
    target: str,
    task: str = "auto",
    use_ai: bool = False,
    validation_strategy: str = "cv",
    cv_folds: int = 5,
    cv_repeats: int = 1,
    time_column: Optional[str] = None,
    forecast_horizon: int = 1,
) -> ToolResult:
    try:
        from datalab import automl, data_utils
        import myth_store

        rec, df, err = _dataset_frame(dataset_id)
        if err:
            return err
        summary = data_utils.summarize_dataframe(df)
        result = automl.run_automl(
            df, target, task=task or "auto", dataset_id=rec["id"],
            use_ai=bool(use_ai), summary=summary,
            validation_strategy=validation_strategy or "cv",
            cv_folds=int(cv_folds), cv_repeats=int(cv_repeats),
            time_column=time_column, forecast_horizon=int(forecast_horizon),
        )
        myth_store.save_ml_run(dataset_id=rec["id"], target=target, task=result.get("task", task), results=result)
        return ToolResult.success(result, metadata={"dataset_id": rec["id"], "target": target})
    except ValueError as exc:
        return ToolResult.failure("invalid_arguments", str(exc))
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal training Auto-ML: {exc}")


def refinery_run(dataset_id: str, target: Optional[str] = None, use_ai: bool = False) -> ToolResult:
    try:
        from datalab import data_utils, refinery
        import myth_store

        rec, df, err = _dataset_frame(dataset_id)
        if err:
            return err
        summary = data_utils.summarize_dataframe(df)
        result = refinery.run_refinery(
            dataset=rec, df=df, summary=summary, target=target or None,
            use_ai=bool(use_ai), dataset_id=rec["id"],
        )
        myth_store.save_refinery_run(dataset_id=rec["id"], target=result.get("target", ""), results=result)
        return ToolResult.success(result, metadata={"dataset_id": rec["id"]})
    except ValueError as exc:
        return ToolResult.failure("invalid_arguments", str(exc))
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal Olah Data: {exc}")


def run_python_sandbox(dataset_id: str, code: str) -> ToolResult:
    try:
        from datalab import sandbox

        rec, df, err = _dataset_frame(dataset_id)
        if err:
            return err
        res = sandbox.run_python(code, rec, df)
        data = {"ok": res.ok, "stdout": res.stdout, "error": res.error, "figures": res.figures, "elapsed": res.elapsed}
        if not res.ok:
            return ToolResult.failure("execution_error", res.error or "Kode gagal dijalankan.", data=data)
        return ToolResult.success(data, metadata={"figures": res.figures})
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal menjalankan sandbox: {exc}")


def generate_report(dataset_id: str, title: str, markdown: str, figures: Optional[list[dict[str, Any]]] = None) -> ToolResult:
    try:
        from datalab import report
        import myth_store

        rec = myth_store.get_dataset(str(dataset_id or "").strip())
        if not rec:
            return ToolResult.failure("not_found", f"Dataset '{dataset_id}' tidak ditemukan.")
        result = report.build_report(
            markdown_text=markdown, title=title or "Laporan Analisis Data",
            dataset_name=rec.get("name", "dataset"), figures=figures or [], dataset_id=rec["id"],
        )
        rid = myth_store.save_report(
            dataset_id=rec["id"], title=result["title"], markdown=result["markdown"],
            docx_path=result.get("docx_path", ""), pdf_path=result.get("pdf_path", ""), md_path=result.get("md_path", ""),
        )
        result["report_id"] = rid
        return ToolResult.success(result, metadata={"report_id": rid})
    except ValueError as exc:
        return ToolResult.failure("invalid_arguments", str(exc))
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal membuat laporan: {exc}")


def register(registry) -> None:
    registry.register("search_journals", search_journals, {"icon": "📚", "label": "Cari jurnal (RAG)"})
    registry.register("dataset_profile", dataset_profile, {"icon": "📊", "label": "Profil dataset"})
    registry.register("automl_train", automl_train, {"icon": "🤖", "label": "Auto-ML"})
    registry.register("refinery_run", refinery_run, {"icon": "🧪", "label": "Olah data"})
    registry.register("run_python_sandbox", run_python_sandbox, {"icon": "🧮", "label": "Hitungan sandbox"})
    registry.register("generate_report", generate_report, {"icon": "📄", "label": "Buat laporan"})
