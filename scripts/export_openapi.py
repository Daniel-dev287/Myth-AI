#!/usr/bin/env python3
"""Ekspor skema OpenAPI FastAPI Myth AI ke packages/contracts/openapi.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "apps" / "api"
sys.path.insert(0, str(API_DIR))

import main  # noqa: E402  (path apps/api harus lebih dulu)


def build_schema() -> dict:
    return main.app.openapi()


def main_cli() -> int:
    out = ROOT / "packages" / "contracts" / "openapi.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_schema(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
