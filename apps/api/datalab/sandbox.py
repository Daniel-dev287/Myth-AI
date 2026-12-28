from __future__ import annotations

import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from . import data_utils


class SandboxUnavailable(RuntimeError):
    pass


@dataclass
class SandboxResult:
    ok: bool
    stdout: str = ""
    error: str = ""
    figures: list[str] = field(default_factory=list)
    elapsed: float = 0.0
    code: str = ""


def _sandbox_python() -> tuple[Path, Path | None]:
    """Python untuk sandbox: virtualenv proyek bila ada, jika tidak Python aktif (mis. di dalam Docker)."""
    venv = (config.ROOT / ".venv").resolve()
    venv_py = venv / "bin" / "python"
    if venv_py.exists():
        return venv_py, venv
    return Path(sys.executable).resolve(), None


def bwrap_available() -> bool:
    python_bin, _ = _sandbox_python()
    return shutil.which("bwrap") is not None and python_bin.exists()


def _limit_resources(timeout: int, memory_mb: int):
    def _apply() -> None:
        cpu = max(1, int(math.ceil(timeout)))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        mem = int(memory_mb) * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except (ValueError, OSError):
            pass
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return _apply


def _bwrap_cmd(workdir: Path, data_csv: Path, timeout: int, memory_mb: int) -> list[str]:
    venv_py, venv = _sandbox_python()
    runner = (config.ROOT / "sandbox_runner.py").resolve()
    cmd: list[str] = [
        "bwrap", "--die-with-parent", "--new-session",
        "--unshare-net", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
        "--cap-drop", "ALL",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/etc", "/etc",
    ]
    for sysdir in ("/bin", "/sbin", "/lib", "/lib64"):
        if Path(sysdir).exists():
            cmd += ["--ro-bind", sysdir, sysdir]
    if venv is not None:
        cmd += ["--ro-bind", str(venv), str(venv)]
    cmd += [
        "--ro-bind", str(runner), "/runner/sandbox_runner.py",
        "--ro-bind", str(data_csv), "/data/input.csv",
        "--bind", str(workdir), "/work",
        "--dev", "/dev",
        # Di dalam Docker, mounting procfs baru ditolak kernel (userns bertingkat);
        # bind /proc read-only sudah cukup untuk pustaka Python/NumPy.
        *(["--ro-bind", "/proc", "/proc"] if Path("/.dockerenv").exists() else ["--proc", "/proc"]),
        "--tmpfs", "/tmp",
        "--chdir", "/work",
        "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "HOME", "/work",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "MPLBACKEND", "Agg",
        "--setenv", "MPLCONFIGDIR", "/tmp/mpl",
        "--setenv", "XDG_CACHE_HOME", "/tmp/cache",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "OPENBLAS_NUM_THREADS", "2",
        "--setenv", "OMP_NUM_THREADS", "2",
        "--setenv", "MKL_NUM_THREADS", "2",
        "--setenv", "NUMEXPR_NUM_THREADS", "2",
        str(venv_py), "/runner/sandbox_runner.py", "/work/payload.json",
    ]
    return cmd


def run_python(code: str, dataset: dict, df=None, *, timeout: int | None = None,
               memory_mb: int | None = None) -> SandboxResult:
    timeout = int(timeout or config.SANDBOX_TIMEOUT)
    memory_mb = int(memory_mb or config.SANDBOX_MEMORY_MB)
    if not code.strip():
        return SandboxResult(ok=False, error="Kode kosong.", code=code)
    if not bwrap_available():
        raise SandboxUnavailable(
            "Sandbox tidak tersedia: butuh 'bwrap' (bubblewrap) dan Python proyek."
        )

    data_csv = data_utils.canonical_csv(dataset, df)
    config.ensure_dirs()
    run_artifact_dir = config.ARTIFACTS_DIR / "runs" / uuid.uuid4().hex[:12]
    run_artifact_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="sandbox_", dir="/tmp/opencode" if Path("/tmp/opencode").is_dir() else None))
    workdir = tmp_root / "work"
    workdir.mkdir(mode=0o755)
    started = time.monotonic()
    proc = None
    try:
        (workdir / "payload.json").write_text(
            json.dumps({"code": code, "data_path": "/data/input.csv"}), encoding="utf-8"
        )
        cmd = _bwrap_cmd(workdir, data_csv, timeout, memory_mb)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(workdir),
            "LANG": "C.UTF-8",
            "TMPDIR": str(workdir),
        }
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            cwd=str(workdir), env=env, start_new_session=True,
            preexec_fn=_limit_resources(timeout, memory_mb),
        )
        try:
            _, stderr = proc.communicate(timeout=timeout + 8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return SandboxResult(ok=False, error=f"Waktu eksekusi habis (lebih dari {timeout} detik).",
                                 code=code, elapsed=round(time.monotonic() - started, 2))

        result_file = workdir / "result.json"
        if not result_file.exists():
            err = (stderr or "").strip()[-1500:]
            if proc.returncode in (152, 137, -9, -24, 128 + signal.SIGXCPU, 128 + signal.SIGKILL):
                return SandboxResult(
                    ok=False,
                    error=f"Waktu eksekusi habis atau proses dihentikan karena melebihi batas resource ({timeout} detik).",
                    code=code, elapsed=round(time.monotonic() - started, 2),
                )
            return SandboxResult(
                ok=False,
                error=f"Sandbox gagal dijalankan (kode keluar {proc.returncode}). {err or ''}".strip(),
                code=code, elapsed=round(time.monotonic() - started, 2),
            )
        data = json.loads(result_file.read_text(encoding="utf-8"))

        figures: list[str] = []
        for name in data.get("figures", []):
            src = workdir / name
            if src.exists():
                dst = run_artifact_dir / f"{name[:-4]}_{uuid.uuid4().hex[:6]}.png"
                shutil.copy2(src, dst)
                figures.append(config.rel(dst))
        return SandboxResult(
            ok=bool(data.get("ok")),
            stdout=str(data.get("stdout") or ""),
            error=str(data.get("error") or ""),
            figures=figures,
            elapsed=float(data.get("elapsed") or round(time.monotonic() - started, 2)),
            code=code,
        )
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        shutil.rmtree(tmp_root, ignore_errors=True)
