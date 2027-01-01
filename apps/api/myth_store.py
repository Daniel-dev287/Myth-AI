from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import db_tools

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MYTH_DATA_DIR", str(ROOT / "data")))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _loads(text: Any) -> Any:
    if isinstance(text, (dict, list)):
        return text
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        return {}


def _column_exists(cur, table: str, column: str) -> bool:
    cur.execute(
        """SELECT COUNT(*) FROM information_schema.COLUMNS
           WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s AND COLUMN_NAME = %s""",
        (table, column),
    )
    return int((cur.fetchone() or [0])[0] or 0) > 0


def _ensure_column(cur, table: str, column: str, ddl: str) -> None:
    if not _column_exists(cur, table, column):
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def ensure_myth_schema() -> bool:
    conn = db_tools.get_connection()
    if not conn:
        return False
    cur = None
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_datasets (
                id VARCHAR(64) PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                path VARCHAR(1024) NOT NULL,
                sha256 VARCHAR(64) NOT NULL,
                `rows` BIGINT NOT NULL DEFAULT 0,
                `cols` INT NOT NULL DEFAULT 0,
                profile_json LONGTEXT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_ml_runs (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                dataset_id VARCHAR(64) NOT NULL,
                target VARCHAR(255) NOT NULL,
                task VARCHAR(50) NOT NULL,
                results_json LONGTEXT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_myth_ml_dataset (dataset_id, id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_refinery_runs (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                dataset_id VARCHAR(64) NOT NULL,
                target VARCHAR(255) NOT NULL,
                results_json LONGTEXT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_myth_refinery_dataset (dataset_id, id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_reports (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                dataset_id VARCHAR(64) NOT NULL,
                title VARCHAR(255) NOT NULL,
                markdown MEDIUMTEXT NULL,
                docx_path VARCHAR(1024) NULL,
                pdf_path VARCHAR(1024) NULL,
                md_path VARCHAR(1024) NULL,
                verification_json LONGTEXT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_myth_reports_dataset (dataset_id, id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_rag_documents (
                doc_id VARCHAR(64) PRIMARY KEY,
                title VARCHAR(512) NOT NULL,
                authors VARCHAR(512) NULL,
                year VARCHAR(16) NULL,
                filename VARCHAR(512) NULL,
                path VARCHAR(1024) NULL,
                pages INT NOT NULL DEFAULT 0,
                chunks INT NOT NULL DEFAULT 0,
                backend VARCHAR(32) NULL,
                indexed_at VARCHAR(64) NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_settings (
                k VARCHAR(100) PRIMARY KEY,
                v LONGTEXT NULL,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_evidence_snippets (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                doc_id VARCHAR(64) NULL,
                chunk_id VARCHAR(160) NULL,
                page INT NULL,
                section VARCHAR(255) NULL,
                quote MEDIUMTEXT NOT NULL,
                note TEXT NULL,
                tags_json LONGTEXT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_myth_evidence_doc (doc_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_claims (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                source_type VARCHAR(32) NOT NULL DEFAULT 'manual',
                source_id VARCHAR(128) NULL,
                claim_text TEXT NOT NULL,
                section VARCHAR(255) NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'belum_cukup_bukti',
                confidence DOUBLE NULL,
                numeric_ok TINYINT NULL,
                citation_count INT NOT NULL DEFAULT 0,
                evidence_kind VARCHAR(32) NULL,
                detail_json LONGTEXT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_myth_claim_source (source_type, source_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_claim_evidence (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                claim_id BIGINT NOT NULL,
                doc_id VARCHAR(64) NULL,
                chunk_id VARCHAR(160) NULL,
                page INT NULL,
                quote MEDIUMTEXT NULL,
                match_score DOUBLE NULL,
                relation VARCHAR(32) NOT NULL DEFAULT 'mendukung',
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_myth_claim_evidence (claim_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_dataset_versions (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                dataset_id VARCHAR(64) NOT NULL,
                version_number INT NOT NULL,
                parent_version_id BIGINT NULL,
                file_path VARCHAR(1024) NOT NULL,
                sha256 VARCHAR(64) NOT NULL,
                `rows` BIGINT NOT NULL DEFAULT 0,
                `cols` INT NOT NULL DEFAULT 0,
                profile_json LONGTEXT NULL,
                change_type VARCHAR(32) NOT NULL DEFAULT 'upload',
                change_summary TEXT NULL,
                params_json LONGTEXT NULL,
                source_run_type VARCHAR(32) NULL,
                source_run_id VARCHAR(64) NULL,
                is_current TINYINT(1) NOT NULL DEFAULT 0,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uq_myth_ds_version (dataset_id, version_number),
                INDEX idx_myth_ds_version_current (dataset_id, is_current)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_lineage_events (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                dataset_id VARCHAR(64) NOT NULL,
                version_id BIGINT NULL,
                parent_version_id BIGINT NULL,
                event_type VARCHAR(64) NOT NULL,
                description TEXT NULL,
                params_json LONGTEXT NULL,
                rows_before BIGINT NULL,
                rows_after BIGINT NULL,
                cols_before INT NULL,
                cols_after INT NULL,
                source_run_type VARCHAR(32) NULL,
                source_run_id VARCHAR(64) NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_myth_lineage_dataset (dataset_id, id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS myth_repro_manifests (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                run_type VARCHAR(32) NOT NULL,
                run_id VARCHAR(64) NOT NULL,
                dataset_id VARCHAR(64) NULL,
                dataset_version_id BIGINT NULL,
                manifest_json LONGTEXT NOT NULL,
                manifest_sha256 VARCHAR(64) NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_myth_manifest_run (run_type, run_id),
                INDEX idx_myth_manifest_dataset (dataset_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        _ensure_column(cur, "myth_reports", "verification_json", "LONGTEXT NULL")
        _ensure_column(cur, "myth_datasets", "current_version_id", "BIGINT NULL")
        _ensure_column(cur, "myth_datasets", "original_version_id", "BIGINT NULL")
        for column, ddl in (
            ("doi", "VARCHAR(160) NULL"),
            ("journal", "VARCHAR(512) NULL"),
            ("volume", "VARCHAR(64) NULL"),
            ("issue", "VARCHAR(64) NULL"),
            ("page_range", "VARCHAR(64) NULL"),
            ("url", "VARCHAR(1024) NULL"),
            ("abstract", "TEXT NULL"),
            ("file_sha256", "VARCHAR(64) NULL"),
            ("version", "INT NOT NULL DEFAULT 1"),
            ("is_current", "TINYINT(1) NOT NULL DEFAULT 1"),
            ("previous_doc_id", "VARCHAR(64) NULL"),
        ):
            _ensure_column(cur, "myth_rag_documents", column, ddl)
        conn.commit()
        return True
    except Exception as exc:
        logger.warning("Gagal membuat schema Myth: %s", exc)
        try:
            conn.rollback()
        except Exception:
            pass
        return False
    finally:
        db_tools._close(conn, cur)


def _query(sql: str, params: tuple = (), fetch: str = "all") -> Any:
    conn = db_tools.get_connection()
    if not conn:
        return None
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, params)
        if fetch == "all":
            return cur.fetchall()
        if fetch == "one":
            return cur.fetchone()
        conn.commit()
        return cur.lastrowid
    except Exception as exc:
        logger.warning("Query Myth gagal: %s", exc)
        try:
            conn.rollback()
        except Exception:
            pass
        return None
    finally:
        db_tools._close(conn, cur)


def save_dataset(*, id: str, name: str, path: str, sha256: str, rows: int, cols: int,
                 profile: dict[str, Any]) -> bool:
    res = _query(
        """INSERT INTO myth_datasets (id, name, path, sha256, `rows`, `cols`, profile_json)
           VALUES (%s, %s, %s, %s, %s, %s, %s)
           ON DUPLICATE KEY UPDATE name=VALUES(name), path=VALUES(path), sha256=VALUES(sha256),
             `rows`=VALUES(`rows`), `cols`=VALUES(`cols`), profile_json=VALUES(profile_json)""",
        (id, name, path, sha256, int(rows), int(cols), _dumps(profile)), fetch="exec",
    )
    return res is not None


def get_dataset(dataset_id: str) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_datasets WHERE id=%s", (dataset_id,), fetch="one")
    if row:
        row = dict(row)
        row["profile"] = _loads(row.get("profile_json"))
    return row


def list_datasets() -> list[dict[str, Any]]:
    rows = _query("SELECT * FROM myth_datasets ORDER BY created_at DESC, id DESC") or []
    out = []
    for row in rows:
        item = dict(row)
        item["profile"] = _loads(item.get("profile_json"))
        out.append(item)
    return out


def delete_dataset(dataset_id: str) -> bool:
    return _query("DELETE FROM myth_datasets WHERE id=%s", (dataset_id,), fetch="exec") is not None


def delete_dataset_runs(dataset_id: str) -> bool:
    """Hapus hasil Auto-ML dan Olah Data milik dataset agar tidak muncul lagi
    bila dataset dengan id sama diunggah ulang. Laporan tetap dipertahankan."""
    _query("DELETE FROM myth_ml_runs WHERE dataset_id=%s", (dataset_id,), fetch="exec")
    return _query("DELETE FROM myth_refinery_runs WHERE dataset_id=%s", (dataset_id,), fetch="exec") is not None


def save_ml_run(*, dataset_id: str, target: str, task: str, results: dict[str, Any]) -> Optional[int]:
    return _query(
        "INSERT INTO myth_ml_runs (dataset_id, target, task, results_json) VALUES (%s, %s, %s, %s)",
        (dataset_id, target, task, _dumps(results)), fetch="exec",
    )


def latest_ml_run(dataset_id: str) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_ml_runs WHERE dataset_id=%s ORDER BY id DESC LIMIT 1", (dataset_id,), fetch="one")
    if row:
        row = dict(row)
        row["results"] = _loads(row.get("results_json"))
    return row


def save_refinery_run(*, dataset_id: str, target: str, results: dict[str, Any]) -> Optional[int]:
    return _query(
        "INSERT INTO myth_refinery_runs (dataset_id, target, results_json) VALUES (%s, %s, %s)",
        (dataset_id, target, _dumps(results)), fetch="exec",
    )


def latest_refinery_run(dataset_id: str) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_refinery_runs WHERE dataset_id=%s ORDER BY id DESC LIMIT 1", (dataset_id,), fetch="one")
    if row:
        row = dict(row)
        row["results"] = _loads(row.get("results_json"))
    return row


def save_report(*, dataset_id: str, title: str, markdown: str, docx_path: str, pdf_path: str,
                md_path: str, verification: Optional[dict[str, Any]] = None) -> Optional[int]:
    return _query(
        "INSERT INTO myth_reports (dataset_id, title, markdown, docx_path, pdf_path, md_path, verification_json) VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (dataset_id, title, markdown, docx_path, pdf_path, md_path, _dumps(verification) if verification is not None else None), fetch="exec",
    )


def list_reports(dataset_id: Optional[str] = None) -> list[dict[str, Any]]:
    cols = "id, dataset_id, title, docx_path, pdf_path, md_path, verification_json, created_at"
    if dataset_id:
        rows = _query(f"SELECT {cols} FROM myth_reports WHERE dataset_id=%s ORDER BY id DESC", (dataset_id,)) or []
    else:
        rows = _query(f"SELECT {cols} FROM myth_reports ORDER BY id DESC") or []
    out = []
    for r in rows:
        item = dict(r)
        item["verification"] = _loads(item.pop("verification_json", None)) or None
        out.append(item)
    return out


def get_report(report_id: int) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_reports WHERE id=%s", (report_id,), fetch="one")
    if not row:
        return None
    item = dict(row)
    item["verification"] = _loads(item.pop("verification_json", None)) or None
    return item


def delete_report(report_id: int) -> bool:
    return _query("DELETE FROM myth_reports WHERE id=%s", (report_id,), fetch="exec") is not None


def list_conversations(limit: int = 100) -> list[dict[str, Any]]:
    rows = _query(
        """SELECT c.id, c.title, c.created_at, c.updated_at,
                  (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
           FROM conversations c ORDER BY c.updated_at DESC, c.id DESC LIMIT %s""",
        (int(limit),),
    ) or []
    return [dict(r) for r in rows]


def get_conversation(conversation_id: int) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM conversations WHERE id=%s", (conversation_id,), fetch="one")
    return dict(row) if row else None


def update_conversation(conversation_id: int, *, title: Optional[str] = None) -> bool:
    if title is not None:
        return _query(
            "UPDATE conversations SET title=%s, updated_at=CURRENT_TIMESTAMP WHERE id=%s",
            (title[:255], conversation_id), fetch="exec",
        ) is not None
    return _query(
        "UPDATE conversations SET updated_at=CURRENT_TIMESTAMP WHERE id=%s",
        (conversation_id,), fetch="exec",
    ) is not None


def delete_conversation(conversation_id: int) -> bool:
    return _query("DELETE FROM conversations WHERE id=%s", (conversation_id,), fetch="exec") is not None


def conversation_messages(conversation_id: int, limit: int = 200) -> list[dict[str, Any]]:
    rows = _query(
        """SELECT id, role, content, metadata, created_at FROM messages
           WHERE conversation_id=%s AND role IN ('user','assistant')
             AND (role='user' OR (content IS NOT NULL AND content <> ''))
           ORDER BY id ASC LIMIT %s""",
        (conversation_id, int(limit)),
    ) or []
    out = []
    for r in rows:
        item = dict(r)
        meta = _loads(item.get("metadata"))
        item["metadata"] = meta if meta else None
        out.append(item)
    return out


def save_rag_document(record: dict[str, Any]) -> bool:
    return _query(
        """INSERT INTO myth_rag_documents
           (doc_id, title, authors, year, filename, path, pages, chunks, backend, indexed_at,
            doi, journal, volume, issue, page_range, url, abstract, file_sha256, version, is_current, previous_doc_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           ON DUPLICATE KEY UPDATE title=VALUES(title), authors=VALUES(authors), year=VALUES(year),
             filename=VALUES(filename), path=VALUES(path), pages=VALUES(pages), chunks=VALUES(chunks),
             backend=VALUES(backend), indexed_at=VALUES(indexed_at), doi=VALUES(doi), journal=VALUES(journal),
             volume=VALUES(volume), issue=VALUES(issue), page_range=VALUES(page_range), url=VALUES(url),
             abstract=VALUES(abstract), file_sha256=VALUES(file_sha256), version=VALUES(version),
             is_current=VALUES(is_current), previous_doc_id=VALUES(previous_doc_id)""",
        (record.get("doc_id"), record.get("title"), record.get("authors"), str(record.get("year") or ""),
         record.get("filename"), record.get("path"), int(record.get("pages") or 0), int(record.get("chunks") or 0),
         record.get("backend"), record.get("indexed_at"), record.get("doi") or None,
         record.get("journal") or None, record.get("volume") or None, record.get("issue") or None,
         record.get("page_range") or None, record.get("url") or None, record.get("abstract") or None,
         record.get("file_sha256") or None, int(record.get("version") or 1),
         1 if record.get("is_current", True) else 0, record.get("previous_doc_id") or None), fetch="exec",
    ) is not None


def update_rag_document_metadata(doc_id: str, fields: dict[str, Any]) -> bool:
    allowed = {
        "title", "authors", "year", "doi", "journal", "volume", "issue",
        "page_range", "url", "abstract",
    }
    updates = [(k, v) for k, v in fields.items() if k in allowed]
    if not updates:
        return True
    sets = ", ".join(f"{k}=%s" for k, _ in updates)
    params = tuple(v if v is not None else "" for _, v in updates) + (doc_id,)
    return _query(f"UPDATE myth_rag_documents SET {sets} WHERE doc_id=%s", params, fetch="exec") is not None


def list_rag_documents() -> list[dict[str, Any]]:
    rows = _query("SELECT * FROM myth_rag_documents ORDER BY created_at DESC") or []
    return [dict(r) for r in rows]


def delete_rag_document(doc_id: str) -> bool:
    return _query("DELETE FROM myth_rag_documents WHERE doc_id=%s", (doc_id,), fetch="exec") is not None


def save_evidence_snippet(*, doc_id: Optional[str], chunk_id: Optional[str], page: Optional[int],
                          section: Optional[str], quote: str, note: str = "",
                          tags: Optional[list[str]] = None) -> Optional[int]:
    return _query(
        """INSERT INTO myth_evidence_snippets (doc_id, chunk_id, page, section, quote, note, tags_json)
           VALUES (%s, %s, %s, %s, %s, %s, %s)""",
        (doc_id, chunk_id, page, section, quote, note, _dumps(tags or [])), fetch="exec",
    )


def list_evidence_snippets(doc_id: Optional[str] = None, limit: int = 200) -> list[dict[str, Any]]:
    if doc_id:
        rows = _query(
            "SELECT * FROM myth_evidence_snippets WHERE doc_id=%s ORDER BY id DESC LIMIT %s",
            (doc_id, int(limit)),
        ) or []
    else:
        rows = _query("SELECT * FROM myth_evidence_snippets ORDER BY id DESC LIMIT %s", (int(limit),)) or []
    out = []
    for row in rows:
        item = dict(row)
        item["tags"] = _loads(item.pop("tags_json", None)) or []
        out.append(item)
    return out


def get_evidence_snippet(snippet_id: int) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_evidence_snippets WHERE id=%s", (int(snippet_id),), fetch="one")
    if not row:
        return None
    item = dict(row)
    item["tags"] = _loads(item.pop("tags_json", None)) or []
    return item


def delete_evidence_snippet(snippet_id: int) -> bool:
    res = _query("DELETE FROM myth_evidence_snippets WHERE id=%s", (int(snippet_id),), fetch="exec")
    return res is not None


def _load_claim_evidence(claim_id: int) -> list[dict[str, Any]]:
    rows = _query(
        "SELECT id, claim_id, doc_id, chunk_id, page, quote, match_score, relation, created_at "
        "FROM myth_claim_evidence WHERE claim_id=%s ORDER BY id ASC",
        (claim_id,),
    ) or []
    return [dict(r) for r in rows]


def _hydrate_claim(row: dict[str, Any]) -> dict[str, Any]:
    item = dict(row)
    item["detail"] = _loads(item.pop("detail_json", None)) or {}
    item["numeric_ok"] = None if item.get("numeric_ok") is None else bool(item.get("numeric_ok"))
    item["evidence"] = _load_claim_evidence(int(item["id"]))
    return item


def save_claim(*, claim_text: str, status: str = "belum_cukup_bukti",
               source_type: str = "manual", source_id: Optional[str] = None,
               section: Optional[str] = None, confidence: Optional[float] = None,
               numeric_ok: Optional[bool] = None, citation_count: int = 0,
               evidence_kind: Optional[str] = None, detail: Optional[dict[str, Any]] = None,
               evidence: Optional[list[dict[str, Any]]] = None) -> Optional[int]:
    claim_id = _query(
        """INSERT INTO myth_claims
           (source_type, source_id, claim_text, section, status, confidence, numeric_ok,
            citation_count, evidence_kind, detail_json)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (source_type, source_id, claim_text, section, status, confidence,
         None if numeric_ok is None else (1 if numeric_ok else 0),
         int(citation_count or 0), evidence_kind, _dumps(detail or {})), fetch="exec",
    )
    if not claim_id:
        return None
    for ev in evidence or []:
        add_claim_evidence(int(claim_id), ev)
    return int(claim_id)


def add_claim_evidence(claim_id: int, ev: dict[str, Any]) -> Optional[int]:
    return _query(
        """INSERT INTO myth_claim_evidence
           (claim_id, doc_id, chunk_id, page, quote, match_score, relation)
           VALUES (%s, %s, %s, %s, %s, %s, %s)""",
        (int(claim_id), ev.get("doc_id"), ev.get("chunk_id"), ev.get("page"), ev.get("quote"),
         ev.get("match_score"), ev.get("relation") or "mendukung"), fetch="exec",
    )


def replace_claims(source_type: str, source_id: str, claims: list[dict[str, Any]]) -> list[int]:
    existing = _query(
        "SELECT id FROM myth_claims WHERE source_type=%s AND source_id=%s",
        (source_type, source_id),
    ) or []
    for row in existing:
        _query("DELETE FROM myth_claim_evidence WHERE claim_id=%s", (int(row["id"]),), fetch="exec")
    _query("DELETE FROM myth_claims WHERE source_type=%s AND source_id=%s", (source_type, source_id), fetch="exec")
    ids: list[int] = []
    for claim in claims:
        cid = save_claim(
            claim_text=str(claim.get("text") or claim.get("claim_text") or ""),
            status=str(claim.get("status") or "belum_cukup_bukti"),
            source_type=source_type, source_id=source_id,
            section=claim.get("section"), confidence=claim.get("confidence"),
            numeric_ok=claim.get("numeric_ok"), citation_count=int(claim.get("citation_count") or 0),
            evidence_kind=claim.get("evidence_kind"),
            detail={k: v for k, v in claim.items() if k not in {"evidence", "text", "claim_text"}},
            evidence=claim.get("evidence") or [],
        )
        if cid:
            ids.append(cid)
    return ids


def list_claims(source_type: Optional[str] = None, source_id: Optional[str] = None,
                limit: int = 300) -> list[dict[str, Any]]:
    clauses, params = [], []
    if source_type:
        clauses.append("source_type=%s")
        params.append(source_type)
    if source_id:
        clauses.append("source_id=%s")
        params.append(str(source_id))
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(int(limit))
    rows = _query(f"SELECT * FROM myth_claims{where} ORDER BY id DESC LIMIT %s", tuple(params)) or []
    return [_hydrate_claim(dict(r)) for r in rows]


def get_claim(claim_id: int) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_claims WHERE id=%s", (int(claim_id),), fetch="one")
    return _hydrate_claim(dict(row)) if row else None


def delete_claim(claim_id: int) -> bool:
    _query("DELETE FROM myth_claim_evidence WHERE claim_id=%s", (int(claim_id),), fetch="exec")
    res = _query("DELETE FROM myth_claims WHERE id=%s", (int(claim_id),), fetch="exec")
    return res is not None


def update_claim_status(claim_id: int, status: str, confidence: Optional[float] = None) -> bool:
    if confidence is None:
        res = _query(
            "UPDATE myth_claims SET status=%s WHERE id=%s", (status, int(claim_id)), fetch="exec",
        )
    else:
        res = _query(
            "UPDATE myth_claims SET status=%s, confidence=%s WHERE id=%s",
            (status, float(confidence), int(claim_id)), fetch="exec",
        )
    return res is not None


def list_dataset_versions(dataset_id: str) -> list[dict[str, Any]]:
    rows = _query(
        "SELECT * FROM myth_dataset_versions WHERE dataset_id=%s ORDER BY version_number ASC",
        (str(dataset_id),),
    ) or []
    out = []
    for row in rows:
        item = dict(row)
        item["profile"] = _loads(item.pop("profile_json", None)) or {}
        item["params"] = _loads(item.pop("params_json", None)) or {}
        item["is_current"] = bool(item.get("is_current"))
        out.append(item)
    return out


def get_dataset_version(version_id: int) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_dataset_versions WHERE id=%s", (int(version_id),), fetch="one")
    if not row:
        return None
    item = dict(row)
    item["profile"] = _loads(item.pop("profile_json", None)) or {}
    item["params"] = _loads(item.pop("params_json", None)) or {}
    item["is_current"] = bool(item.get("is_current"))
    return item


def get_current_dataset_version(dataset_id: str) -> Optional[dict[str, Any]]:
    row = _query(
        "SELECT * FROM myth_dataset_versions WHERE dataset_id=%s AND is_current=1 ORDER BY version_number DESC LIMIT 1",
        (str(dataset_id),), fetch="one",
    )
    if not row:
        row = _query(
            "SELECT * FROM myth_dataset_versions WHERE dataset_id=%s ORDER BY version_number DESC LIMIT 1",
            (str(dataset_id),), fetch="one",
        )
    if not row:
        return None
    item = dict(row)
    item["profile"] = _loads(item.pop("profile_json", None)) or {}
    item["params"] = _loads(item.pop("params_json", None)) or {}
    item["is_current"] = bool(item.get("is_current"))
    return item


def save_dataset_version(*, dataset_id: str, version_number: int, parent_version_id: Optional[int],
                         file_path: str, sha256: str, rows: int, cols: int,
                         profile: dict[str, Any], change_type: str, change_summary: str = "",
                         params: Optional[dict[str, Any]] = None, source_run_type: Optional[str] = None,
                         source_run_id: Optional[str] = None, is_current: bool = True) -> Optional[int]:
    return _query(
        """INSERT INTO myth_dataset_versions
           (dataset_id, version_number, parent_version_id, file_path, sha256, `rows`, `cols`,
            profile_json, change_type, change_summary, params_json, source_run_type, source_run_id, is_current)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (dataset_id, int(version_number), parent_version_id, file_path, sha256, int(rows), int(cols),
         _dumps(profile), change_type, change_summary or "", _dumps(params or {}),
         source_run_type, source_run_id, 1 if is_current else 0), fetch="exec",
    )


def set_current_dataset_version(dataset_id: str, version_id: int) -> bool:
    version = get_dataset_version(version_id)
    if not version or version.get("dataset_id") != dataset_id:
        return False
    _query("UPDATE myth_dataset_versions SET is_current=0 WHERE dataset_id=%s", (dataset_id,), fetch="exec")
    _query(
        "UPDATE myth_dataset_versions SET is_current=1 WHERE id=%s AND dataset_id=%s",
        (int(version_id), dataset_id), fetch="exec",
    )
    _query(
        """UPDATE myth_datasets SET path=%s, sha256=%s, `rows`=%s, `cols`=%s, profile_json=%s,
           current_version_id=%s WHERE id=%s""",
        (version["file_path"], version["sha256"], int(version["rows"]), int(version["cols"]),
         _dumps(version.get("profile") or {}), int(version_id), dataset_id), fetch="exec",
    )
    return True


def set_dataset_lineage_pointers(dataset_id: str, *, current_version_id: Optional[int] = None,
                                 original_version_id: Optional[int] = None) -> bool:
    sets, params = [], []
    if current_version_id is not None:
        sets.append("current_version_id=%s")
        params.append(int(current_version_id))
    if original_version_id is not None:
        sets.append("original_version_id=%s")
        params.append(int(original_version_id))
    if not sets:
        return True
    params.append(dataset_id)
    return _query(f"UPDATE myth_datasets SET {', '.join(sets)} WHERE id=%s", tuple(params), fetch="exec") is not None


def delete_dataset_lineage(dataset_id: str) -> bool:
    _query("DELETE FROM myth_lineage_events WHERE dataset_id=%s", (dataset_id,), fetch="exec")
    res = _query("DELETE FROM myth_dataset_versions WHERE dataset_id=%s", (dataset_id,), fetch="exec")
    return res is not None


def save_lineage_event(*, dataset_id: str, event_type: str, description: str = "",
                       version_id: Optional[int] = None, parent_version_id: Optional[int] = None,
                       params: Optional[dict[str, Any]] = None, rows_before: Optional[int] = None,
                       rows_after: Optional[int] = None, cols_before: Optional[int] = None,
                       cols_after: Optional[int] = None, source_run_type: Optional[str] = None,
                       source_run_id: Optional[str] = None) -> Optional[int]:
    return _query(
        """INSERT INTO myth_lineage_events
           (dataset_id, version_id, parent_version_id, event_type, description, params_json,
            rows_before, rows_after, cols_before, cols_after, source_run_type, source_run_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (dataset_id, version_id, parent_version_id, event_type, description, _dumps(params or {}),
         rows_before, rows_after, cols_before, cols_after, source_run_type, source_run_id), fetch="exec",
    )


def list_lineage_events(dataset_id: str) -> list[dict[str, Any]]:
    rows = _query(
        "SELECT * FROM myth_lineage_events WHERE dataset_id=%s ORDER BY id ASC", (str(dataset_id),),
    ) or []
    out = []
    for row in rows:
        item = dict(row)
        item["params"] = _loads(item.pop("params_json", None)) or {}
        out.append(item)
    return out


def save_repro_manifest(*, run_type: str, run_id: str, dataset_id: Optional[str],
                        dataset_version_id: Optional[int], manifest: dict[str, Any],
                        manifest_sha256: str) -> Optional[int]:
    return _query(
        """INSERT INTO myth_repro_manifests
           (run_type, run_id, dataset_id, dataset_version_id, manifest_json, manifest_sha256)
           VALUES (%s, %s, %s, %s, %s, %s)""",
        (run_type, str(run_id), dataset_id, dataset_version_id, _dumps(manifest), manifest_sha256),
        fetch="exec",
    )


def list_repro_manifests(dataset_id: Optional[str] = None, run_type: Optional[str] = None,
                         limit: int = 100) -> list[dict[str, Any]]:
    clauses, params = [], []
    if dataset_id:
        clauses.append("dataset_id=%s")
        params.append(str(dataset_id))
    if run_type:
        clauses.append("run_type=%s")
        params.append(str(run_type))
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(int(limit))
    rows = _query(f"SELECT * FROM myth_repro_manifests{where} ORDER BY id DESC LIMIT %s", tuple(params)) or []
    out = []
    for row in rows:
        item = dict(row)
        item["manifest"] = _loads(item.pop("manifest_json", None)) or {}
        out.append(item)
    return out

def delete_repro_manifests(dataset_id: str) -> bool:
    res = _query("DELETE FROM myth_repro_manifests WHERE dataset_id=%s", (str(dataset_id),), fetch="exec")
    return res is not None


def get_repro_manifest(manifest_id: int) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_repro_manifests WHERE id=%s", (int(manifest_id),), fetch="one")
    if not row:
        return None
    item = dict(row)
    item["manifest"] = _loads(item.pop("manifest_json", None)) or {}
    return item


def latest_repro_manifest(run_type: str, run_id: str) -> Optional[dict[str, Any]]:
    row = _query(
        "SELECT * FROM myth_repro_manifests WHERE run_type=%s AND run_id=%s ORDER BY id DESC LIMIT 1",
        (run_type, str(run_id)), fetch="one",
    )
    if not row:
        return None
    item = dict(row)
    item["manifest"] = _loads(item.pop("manifest_json", None)) or {}
    return item


def get_ml_run(run_id: int) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_ml_runs WHERE id=%s", (int(run_id),), fetch="one")
    if row:
        row = dict(row)
        row["results"] = _loads(row.get("results_json"))
    return row


def update_ml_run_results(run_id: int, results: dict[str, Any]) -> bool:
    res = _query(
        "UPDATE myth_ml_runs SET results_json=%s WHERE id=%s",
        (_dumps(results), int(run_id)), fetch="exec",
    )
    return res is not None


def get_refinery_run(run_id: int) -> Optional[dict[str, Any]]:
    row = _query("SELECT * FROM myth_refinery_runs WHERE id=%s", (int(run_id),), fetch="one")
    if row:
        row = dict(row)
        row["results"] = _loads(row.get("results_json"))
    return row


def update_refinery_run_results(run_id: int, results: dict[str, Any]) -> bool:
    res = _query(
        "UPDATE myth_refinery_runs SET results_json=%s WHERE id=%s",
        (_dumps(results), int(run_id)), fetch="exec",
    )
    return res is not None


def get_setting(key: str, default: Any = None) -> Any:
    row = _query("SELECT v FROM myth_settings WHERE k=%s", (key,), fetch="one")
    if not row:
        return default
    try:
        return json.loads(row["v"])
    except Exception:
        return row["v"]


def set_setting(key: str, value: Any) -> bool:
    return _query(
        "INSERT INTO myth_settings (k, v) VALUES (%s, %s) ON DUPLICATE KEY UPDATE v=VALUES(v)",
        (key, _dumps(value)), fetch="exec",
    ) is not None
