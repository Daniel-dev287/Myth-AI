import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Tuple
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _env_int(name: str, default: int, min_v: int, max_v: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} harus integer, didapat: {raw!r}") from exc
    if value < min_v or value > max_v:
        raise ValueError(f"{name} harus di rentang {min_v}..{max_v}, didapat: {value}")
    return value


def _env_float(name: str, default: float, min_v: float, max_v: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} harus float, didapat: {raw!r}") from exc
    if value < min_v or value > max_v:
        raise ValueError(f"{name} harus di rentang {min_v}..{max_v}, didapat: {value}")
    return value


def _resolve_path(raw: str, default_name: str) -> Path:
    p = Path(raw if raw else default_name)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@dataclass(frozen=True)
class Settings:
    model_name: str
    workplace_dir: Path
    system_prompt_path: Path
    tools_schema_path: Path
    num_ctx: int
    num_predict: int
    num_gpu: int
    temperature: float
    ollama_host: str
    ollama_timeout: float

    db_host: str
    db_port: int
    db_user: str
    db_pass: str
    db_name: str
    db_pool_size: int

    max_read_file_bytes: int
    max_write_file_bytes: int
    max_document_chars: int
    max_pdf_pages: int
    max_excel_rows: int
    max_excel_sheets: int
    max_pptx_slides: int
    max_analysis_rows: int

    web_connect_timeout: float
    web_read_timeout: float
    web_max_bytes: int
    web_max_chars: int
    web_max_redirects: int
    web_allow_ip_literal: bool
    web_allowed_ports: Tuple[int, ...]

    search_max_results: int
    search_max_retries: int
    search_retry_backoff: float

    max_iterations: int
    max_tool_calls: int
    task_timeout_seconds: float
    tool_timeout_seconds: float

    history_window_turns: int
    history_max_messages: int
    max_context_chars: int
    agent_creator: str

    # RAG / Second Brain (ChromaDB)
    rag_chunk_chars: int
    rag_chunk_overlap: int
    embed_model: str
    embed_dim: int

    nine_router_base_url: str = "http://localhost:20128/v1"
    nine_router_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str = ""

    internal_api_token: str = ""
    max_upload_mb: int = 100
    max_json_body_bytes: int = 2 * 1024 * 1024

    journals_dir: Path = PROJECT_ROOT / "journals"
    journal_collection: str = "journal_chunks"
    default_provider: str = ""
    default_model: str = ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    ports_raw = _env_str("WEB_ALLOWED_PORTS", "80,443")
    try:
        allowed_ports = tuple(sorted({int(p.strip()) for p in ports_raw.split(",") if p.strip()}))
    except ValueError as exc:
        raise ValueError(f"WEB_ALLOWED_PORTS tidak valid: {ports_raw!r}") from exc
    if not allowed_ports:
        raise ValueError("WEB_ALLOWED_PORTS tidak boleh kosong")

    return Settings(
        model_name=_env_str("MODEL_NAME", "qwen3.5:4b"),
        workplace_dir=_resolve_path(os.environ.get("WORKPLACE_DIR", ""), "workplace"),
        system_prompt_path=_resolve_path(os.environ.get("SYSTEM_PROMPT_PATH", ""), "system_prompt.txt"),
        tools_schema_path=_resolve_path(os.environ.get("TOOLS_SCHEMA_PATH", ""), "tools_schema.json"),
        num_ctx=_env_int("NUM_CTX", 4096, 512, 131072),
        num_predict=_env_int("NUM_PREDICT", 2048, 64, 32768),
        num_gpu=_env_int("NUM_GPU", 99, 0, 999),
        temperature=_env_float("TEMPERATURE", 0.6, 0.0, 2.0),
        ollama_host=_env_str("OLLAMA_HOST", "http://localhost:11434"),
        ollama_timeout=_env_float("OLLAMA_TIMEOUT", 120.0, 1.0, 3600.0),

        db_host=_env_str("DB_HOST", "localhost"),
        db_port=_env_int("DB_PORT", 3306, 1, 65535),
        db_user=_env_str("DB_USER", "agent_user"),
        db_pass=os.environ.get("DB_PASS", ""),
        db_name=_env_str("DB_NAME", "ai_agent_db"),
        db_pool_size=_env_int("DB_POOL_SIZE", 5, 1, 50),

        max_read_file_bytes=_env_int("MAX_READ_FILE_BYTES", 2_000_000, 1024, 50_000_000),
        max_write_file_bytes=_env_int("MAX_WRITE_FILE_BYTES", 2_000_000, 1024, 50_000_000),
        max_document_chars=_env_int("MAX_DOCUMENT_CHARS", 6000, 500, 100_000),
        max_pdf_pages=_env_int("MAX_PDF_PAGES", 20, 1, 500),
        max_excel_rows=_env_int("MAX_EXCEL_ROWS", 100, 1, 10_000),
        max_excel_sheets=_env_int("MAX_EXCEL_SHEETS", 5, 1, 50),
        max_pptx_slides=_env_int("MAX_PPTX_SLIDES", 50, 1, 500),
        max_analysis_rows=_env_int("MAX_ANALYSIS_ROWS", 100_000, 1, 10_000_000),

        web_connect_timeout=_env_float("WEB_CONNECT_TIMEOUT", 5.0, 0.5, 60.0),
        web_read_timeout=_env_float("WEB_READ_TIMEOUT", 10.0, 0.5, 120.0),
        web_max_bytes=_env_int("WEB_MAX_BYTES", 1_500_000, 1024, 20_000_000),
        web_max_chars=_env_int("WEB_MAX_CHARS", 2000, 200, 50_000),
        web_max_redirects=_env_int("WEB_MAX_REDIRECTS", 5, 0, 20),
        web_allow_ip_literal=_env_str("WEB_ALLOW_IP_LITERAL", "false").lower() == "true",
        web_allowed_ports=allowed_ports,

        search_max_results=_env_int("SEARCH_MAX_RESULTS", 3, 1, 10),
        search_max_retries=_env_int("SEARCH_MAX_RETRIES", 2, 0, 5),
        search_retry_backoff=_env_float("SEARCH_RETRY_BACKOFF", 0.5, 0.0, 10.0),

        max_iterations=_env_int("MAX_ITERATIONS", 12, 1, 50),
        max_tool_calls=_env_int("MAX_TOOL_CALLS", 20, 1, 100),
        task_timeout_seconds=_env_float("TASK_TIMEOUT_SECONDS", 300.0, 5.0, 7200.0),
        tool_timeout_seconds=_env_float("TOOL_TIMEOUT_SECONDS", 30.0, 1.0, 600.0),

        history_window_turns=_env_int("HISTORY_WINDOW_TURNS", 6, 1, 100),
        history_max_messages=_env_int("HISTORY_MAX_MESSAGES", 20, 5, 500),
        max_context_chars=_env_int("MAX_CONTEXT_CHARS", 7000, 1000, 100000),
        agent_creator=_env_str("AGENT_CREATOR", "").strip(),

        rag_chunk_chars=_env_int("RAG_CHUNK_CHARS", 800, 200, 4000),
        rag_chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 100, 0, 1000),
        embed_model=_env_str("EMBED_MODEL", "nomic-embed-text"),
        embed_dim=_env_int("EMBED_DIM", 768, 64, 4096),
        nine_router_base_url=_env_str("NINE_ROUTER_BASE_URL", "http://localhost:20128/v1").rstrip("/"),
        nine_router_api_key=_env_str("NINE_ROUTER_API_KEY", os.environ.get("API_KEY", "")),
        openrouter_base_url=_env_str("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
        openrouter_api_key=_env_str("OPENROUTER_API_KEY", ""),

        internal_api_token=_env_str("INTERNAL_API_TOKEN", ""),
        max_upload_mb=_env_int("MAX_UPLOAD_MB", 100, 1, 1024),
        max_json_body_bytes=_env_int("MAX_JSON_BODY_BYTES", 2 * 1024 * 1024, 1024, 10 * 1024 * 1024),

        journals_dir=_resolve_path(os.environ.get("JOURNALS_DIR", ""), "journals"),
        journal_collection=_env_str("JOURNAL_COLLECTION", "journal_chunks"),
        default_provider=_env_str("DEFAULT_PROVIDER", ""),
        default_model=_env_str("DEFAULT_MODEL", ""),
    )


def ensure_directories(settings: Settings) -> None:
    settings.workplace_dir.mkdir(parents=True, exist_ok=True)


def load_system_prompt(settings: Settings) -> str:
    if not settings.system_prompt_path.exists():
        return "Kamu adalah asisten AI lokal yang membantu. Semua operasi file dibatasi di folder workplace."
    text = settings.system_prompt_path.read_text(encoding="utf-8").strip()
    creator = settings.agent_creator or "asisten lokal ini"
    return text.replace("{{CREATOR}}", creator)