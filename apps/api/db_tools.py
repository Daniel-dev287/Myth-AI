import contextvars
import json
import logging
import threading
from typing import Any, Dict, List, Optional

import mysql.connector
from mysql.connector import Error, pooling

from config import get_settings
from schemas import PersistenceResult, ToolResult

logger = logging.getLogger(__name__)
_current_conversation_id: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("current_conversation_id", default=None)
_pool = None
_pool_lock = threading.Lock()

_VALID_ROLES = {"system", "user", "assistant", "tool"}


def set_current_conversation_id(conversation_id: Optional[int]) -> None:
    _current_conversation_id.set(conversation_id)


def get_current_conversation_id() -> Optional[int]:
    return _current_conversation_id.get()


def _db_config() -> Dict[str, Any]:
    s = get_settings()
    return {
        "host": s.db_host,
        "port": s.db_port,
        "user": s.db_user,
        "password": s.db_pass,
        "database": s.db_name,
        "charset": "utf8mb4",
        "autocommit": False,
    }

def _get_pool():
    global _pool
    if _pool is not None:
        return _pool
    with _pool_lock:
        if _pool is not None:
            return _pool
        s = get_settings()
        try:
            _pool = pooling.MySQLConnectionPool(
                pool_name="ai_agent_pool",
                pool_size=s.db_pool_size,
                pool_reset_session=True,
                **_db_config(),
            )
        except Error:
            _pool = None
        return _pool


def get_connection():
    pool = _get_pool()
    if pool is not None:
        try:
            return pool.get_connection()
        except Error as exc:
            # Pool penuh (mis. beberapa request paralel dari UI): pakai koneksi langsung
            # agar request tidak gagal hanya karena batas pool.
            logger.warning("Pool MySQL penuh/gagal (%s); mencoba koneksi langsung.", exc)
    try:
        return mysql.connector.connect(**_db_config())
    except Error as exc:
        logger.error("Koneksi MySQL gagal: %s", exc)
        return None


def _close(conn, cursor=None) -> None:
    if cursor is not None:
        try:
            cursor.close()
        except Exception:
            pass
    if conn is not None:
        try:
            # Selalu panggil close(): pada PooledMySQLConnection ini mengembalikan
            # koneksi ke pool, dan pada koneksi langsung menutup socket. Jangan
            # bergantung pada is_connected() karena koneksi yang sudah putus tetap
            # harus dikembalikan agar slot pool tidak bocor.
            conn.close()
        except Exception:
            pass


def ensure_schema() -> PersistenceResult:
    conn = get_connection()
    if not conn:
        return PersistenceResult(False, "Tidak dapat terhubung ke MySQL untuk inisialisasi schema.")
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                title VARCHAR(255) NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                conversation_id BIGINT NOT NULL,
                role ENUM('system','user','assistant','tool') NOT NULL,
                content MEDIUMTEXT NOT NULL,
                tool_name VARCHAR(100) NULL,
                tool_call_id VARCHAR(100) NULL,
                metadata JSON NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_messages_conversation FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE,
                INDEX idx_messages_conv_created (conversation_id, created_at),
                INDEX idx_messages_conv_id (conversation_id, id),
                INDEX idx_messages_tool_call (conversation_id, tool_call_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                conversation_id BIGINT NOT NULL,
                content MEDIUMTEXT NOT NULL,
                kind VARCHAR(50) NOT NULL DEFAULT 'fact',
                confidence DECIMAL(4,3) NOT NULL DEFAULT 0.500,
                source_message_id BIGINT NULL,
                is_sensitive BOOLEAN NOT NULL DEFAULT FALSE,
                expires_at TIMESTAMP NULL,
                superseded_by BIGINT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_memories_conversation FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE,
                CONSTRAINT fk_memories_source FOREIGN KEY (source_message_id)
                    REFERENCES messages(id) ON DELETE SET NULL,
                INDEX idx_memories_conv_created (conversation_id, created_at)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        cursor.execute("SHOW TABLES LIKE 'chat_history'")
        has_old = cursor.fetchone() is not None
        if has_old:
            cursor.execute("SELECT COUNT(*) FROM messages")
            row = cursor.fetchone()
            msg_count = int(row[0]) if row else 0
            if msg_count == 0:
                cursor.execute("INSERT IGNORE INTO conversations (id, title) VALUES (1, 'migrated-chat-history')")
                cursor.execute("""
                    INSERT INTO messages (conversation_id, role, content, created_at)
                    SELECT 1,
                           CASE WHEN role IN ('system','user','assistant','tool') THEN role ELSE 'user' END,
                           content, COALESCE(created_at, CURRENT_TIMESTAMP)
                    FROM chat_history ORDER BY id
                """)
        conn.commit()
        return PersistenceResult(True)
    except Error as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        return PersistenceResult(False, f"Gagal ensure schema: {exc}")
    finally:
        _close(conn, cursor)


def create_conversation(title: Optional[str] = None) -> Optional[int]:
    conn = get_connection()
    if not conn:
        return None
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO conversations (title) VALUES (%s)", (title,))
        conn.commit()
        return int(cursor.lastrowid)
    except Error as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.error("Gagal membuat conversation: %s", exc)
        return None
    finally:
        _close(conn, cursor)


def get_or_create_default_conversation() -> Optional[int]:
    conn = get_connection()
    if not conn:
        return None
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM conversations ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
        if row:
            return int(row[0])
    except Error as exc:
        logger.error("Gagal membaca conversation: %s", exc)
    finally:
        _close(conn, cursor)
    return create_conversation("default")


def save_message(
    conversation_id: int,
    role: str,
    content: str,
    tool_name: Optional[str] = None,
    tool_call_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> PersistenceResult:
    if not isinstance(conversation_id, int) or conversation_id <= 0:
        return PersistenceResult(False, "conversation_id tidak valid.")
    if role not in _VALID_ROLES:
        return PersistenceResult(False, f"role tidak valid: {role!r}")
    if not isinstance(content, str):
        content = str(content)

    if metadata is None:
        meta_json = None
    else:
        try:
            meta_json = json.dumps(metadata, ensure_ascii=False, default=str)
        except Exception:
            meta_json = json.dumps(str(metadata), ensure_ascii=False)

    conn = get_connection()
    if not conn:
        return PersistenceResult(False, "MySQL tidak tersedia.")
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO messages (conversation_id, role, content, tool_name, tool_call_id, metadata) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (conversation_id, role, content, tool_name, tool_call_id, meta_json),
        )
        conn.commit()
        return PersistenceResult(True, record_id=int(cursor.lastrowid))
    except Error as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        return PersistenceResult(False, f"Gagal simpan message: {exc}")
    finally:
        _close(conn, cursor)


def get_recent_history(conversation_id: int, limit: int = 30) -> List[Dict[str, Any]]:
    conn = get_connection()
    if not conn:
        return []
    cursor = None
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT id, role, content, tool_name, tool_call_id, metadata, created_at "
            "FROM messages WHERE conversation_id = %s ORDER BY id DESC LIMIT %s",
            (conversation_id, limit),
        )
        rows = cursor.fetchall() or []
        rows.reverse()
        for row in rows:
            if row.get("metadata"):
                try:
                    row["metadata"] = json.loads(row["metadata"])
                except Exception:
                    row["metadata"] = None
            if row.get("created_at") is not None:
                try:
                    row["created_at"] = row["created_at"].isoformat()
                except Exception:
                    row["created_at"] = str(row["created_at"])
        return rows
    except Error as exc:
        logger.error("Gagal mengambil riwayat: %s", exc)
        return []
    finally:
        _close(conn, cursor)


def get_recent_messages_for_context(conversation_id: int, limit: int = 30) -> List[Dict[str, Any]]:
    rows = get_recent_history(conversation_id, limit=limit) or []
    out: List[Dict[str, Any]] = []
    for row in rows:
        role = row.get("role")
        content = row.get("content") or ""
        meta = row.get("metadata") or {}
        if role in ("user", "system"):
            out.append({"role": role, "content": content})
        elif role == "assistant":
            msg = {"role": "assistant", "content": content}
            if isinstance(meta, dict) and meta.get("tool_calls"):
                msg["tool_calls"] = meta["tool_calls"]
            out.append(msg)
        elif role == "tool":
            name = row.get("tool_name") or (meta.get("name") if isinstance(meta, dict) else None) or "tool"
            tcid = row.get("tool_call_id") or (meta.get("tool_call_id") if isinstance(meta, dict) else None)
            tmsg = {"role": "tool", "tool_name": name, "name": name, "content": content}
            if tcid:
                tmsg["tool_call_id"] = tcid
            out.append(tmsg)
    return out


def search_chat_history(query: str, limit: int = 5, conversation_id: Optional[int] = None) -> ToolResult:
    cid = conversation_id if conversation_id is not None else get_current_conversation_id()
    if not cid:
        return ToolResult.failure("invalid_arguments", "conversation_id tidak tersedia untuk pencarian riwayat.")
    if not isinstance(query, str) or not query.strip():
        return ToolResult.failure("invalid_arguments", "query tidak boleh kosong.")
    query = query.strip()[:200]
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return ToolResult.failure("invalid_arguments", "limit harus integer.")
    if limit < 1 or limit > 20:
        return ToolResult.failure("invalid_arguments", "limit harus di rentang 1..20.")
    conn = get_connection()
    if not conn:
        return ToolResult.failure("persistence_error", "MySQL tidak tersedia.")
    cursor = None
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT id, role, content, created_at FROM messages "
            "WHERE conversation_id = %s AND INSTR(content, %s) > 0 "
            "ORDER BY id DESC LIMIT %s",
            (cid, query, limit),
        )
        rows = cursor.fetchall() or []
        results = []
        for row in rows:
            created = row.get("created_at")
            results.append({
                "message_id": row["id"],
                "role": row["role"],
                "content_preview": (row["content"] or "")[:300],
                "created_at": created.isoformat() if hasattr(created, "isoformat") else created,
            })
        return ToolResult.success(
            {"query": query, "results": results},
            metadata={"conversation_id": cid, "result_count": len(results), "literal_search": True},
        )
    except Error as exc:
        return ToolResult.failure("persistence_error", f"Error pencarian DB: {exc}")
    finally:
        _close(conn, cursor)


def clear_conversation_history(conversation_id: int) -> PersistenceResult:
    conn = get_connection()
    if not conn:
        return PersistenceResult(False, "MySQL tidak tersedia.")
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM messages WHERE conversation_id = %s", (conversation_id,))
        conn.commit()
        return PersistenceResult(True)
    except Error as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        return PersistenceResult(False, f"Gagal menghapus riwayat: {exc}")
    finally:
        _close(conn, cursor)


def save_memory(
    conversation_id: int,
    content: str,
    kind: str = "fact",
    confidence: float = 0.5,
    source_message_id: Optional[int] = None,
    sensitive: bool = False,
) -> PersistenceResult:
    conn = get_connection()
    if not conn:
        return PersistenceResult(False, "MySQL tidak tersedia.")
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO memories (conversation_id, content, kind, confidence, source_message_id, is_sensitive) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (conversation_id, content[:4000], kind, max(0.0, min(1.0, float(confidence))),
             source_message_id, bool(sensitive)),
        )
        conn.commit()
        return PersistenceResult(True, record_id=int(cursor.lastrowid))
    except Error as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        return PersistenceResult(False, f"Gagal simpan memory: {exc}")
    finally:
        _close(conn, cursor)


def extract_candidate_memories(
    conversation_id: int,
    user_text: str,
    assistant_text: str = "",
    source_message_id: Optional[int] = None,
) -> List[PersistenceResult]:
    results: List[PersistenceResult] = []
    if not isinstance(user_text, str):
        return results
    import re
    patterns = [
        (r"(?i)\b(?:tolong\s+)?ingat(?:lah| ya)?[:\s]+(.{5,300})", "explicit_fact", 0.8),
        (r"(?i)\bnama\s+saya\s+(.{2,100})", "identity", 0.8),
        (r"(?i)\bsaya\s+(?:suka|menyukai)\s+(.{2,200})", "preference", 0.7),
    ]
    seen = set()
    for pattern, kind, conf in patterns:
        for match in re.finditer(pattern, user_text):
            content = match.group(1).strip()
            if not content or content.lower() in seen:
                continue
            seen.add(content.lower())
            results.append(save_memory(
                conversation_id=conversation_id,
                content=content,
                kind=kind,
                confidence=conf,
                source_message_id=source_message_id,
            ))
    return results


def search_memories(query: str, conversation_id: Optional[int] = None, limit: int = 5) -> ToolResult:
    cid = conversation_id if conversation_id is not None else get_current_conversation_id()
    if not cid:
        return ToolResult.failure("invalid_arguments", "conversation_id tidak tersedia.")
    if not isinstance(query, str) or not query.strip():
        return ToolResult.failure("invalid_arguments", "query tidak boleh kosong.")
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return ToolResult.failure("invalid_arguments", "limit harus integer.")
    limit = max(1, min(limit, 20))
    conn = get_connection()
    if not conn:
        return ToolResult.failure("persistence_error", "MySQL tidak tersedia.")
    cursor = None
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT id, content, kind, confidence, source_message_id, created_at, expires_at, superseded_by "
            "FROM memories WHERE conversation_id = %s AND INSTR(content, %s) > 0 "
            "AND superseded_by IS NULL AND (expires_at IS NULL OR expires_at > NOW()) "
            "ORDER BY id DESC LIMIT %s",
            (cid, query.strip()[:200], limit),
        )
        rows = cursor.fetchall() or []
        return ToolResult.success(
            {"query": query, "memories": rows},
            metadata={"conversation_id": cid, "provenance_included": True},
        )
    except Error as exc:
        return ToolResult.failure("persistence_error", f"Error pencarian memory: {exc}")
    finally:
        _close(conn, cursor)