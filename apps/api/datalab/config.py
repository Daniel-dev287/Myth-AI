from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=False)

APP_NAME = "AI Data Analyst"
BASE_URL = (os.getenv("BASE_URL") or os.getenv("NINE_ROUTER_BASE_URL") or "http://localhost:20128/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "") or os.getenv("NINE_ROUTER_API_KEY", "") or os.getenv("OPENROUTER_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "oc/deepseek-v4.1-flash-free")
AI_MODEL = os.getenv("DATALAB_AI_MODEL", "oc/deepseek-v4.1-flash-free")
APP_PASSWORD = os.getenv("APP_PASSWORD", "")

DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
DB_PATH = Path(os.getenv("DB_PATH", str(ROOT / "app.db")))
SAMPLE_PATH = ROOT / "sample_data.csv"

MAX_ANALYSIS_STEPS = int(os.getenv("MAX_ANALYSIS_STEPS", "5"))
SANDBOX_TIMEOUT = int(os.getenv("SANDBOX_TIMEOUT", "45"))
SANDBOX_MEMORY_MB = int(os.getenv("SANDBOX_MEMORY_MB", "2048"))
CHART_THEME = os.getenv("CHART_THEME", "dark").strip().lower()

AUTO_CHART_PREFIX = "Grafik"
REPORT_MIN_CHARS = 200


def ensure_dirs() -> None:
    for d in (DATA_DIR, ARTIFACTS_DIR, ARTIFACTS_DIR / "cache", ARTIFACTS_DIR / "charts",
              ARTIFACTS_DIR / "runs", ARTIFACTS_DIR / "ml", ARTIFACTS_DIR / "refinery", REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def rel(path: str | Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def abs_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
