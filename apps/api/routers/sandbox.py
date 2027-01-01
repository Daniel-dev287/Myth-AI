"""Endpoint sandbox Python."""
from __future__ import annotations

import hashlib
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from datalab import sandbox as dl_sandbox

from . import common
from .models import SandboxRequest

router = APIRouter()


@router.post("/datasets/{dataset_id}/sandbox")
def dataset_sandbox(dataset_id: str, req: SandboxRequest) -> Dict[str, Any]:
    row, df = common.load_dataset(dataset_id)
    if not req.code.strip():
        raise HTTPException(status_code=400, detail="Kode tidak boleh kosong.")
    try:
        res = dl_sandbox.run_python(req.code, row, df)
    except dl_sandbox.SandboxUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sandbox gagal: {exc}") from exc
    code_sha = hashlib.sha256(req.code.encode("utf-8")).hexdigest()
    common.log_lineage(
        row["id"], "sandbox",
        f"Eksekusi sandbox Python {'berhasil' if res.ok else 'gagal'}.",
        params={
            "code_sha256": code_sha, "ok": res.ok,
            "elapsed": res.elapsed, "n_figures": len(res.figures or []),
        },
        source_run_type="sandbox",
    )
    return {"ok": res.ok, "stdout": res.stdout, "error": res.error, "figures": res.figures, "elapsed": res.elapsed}
