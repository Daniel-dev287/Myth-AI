from __future__ import annotations

import ast
import builtins
import contextlib
import io
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

ALLOWED_ROOTS = {
    "pandas", "numpy", "matplotlib", "sklearn", "scipy", "statsmodels",
    "math", "re", "json", "collections", "itertools", "functools",
    "datetime", "string", "textwrap", "statistics", "decimal", "random",
    "typing", "warnings",
}
BLOCKED_NAMES = {
    "open", "eval", "exec", "compile", "input", "breakpoint", "globals",
    "locals", "vars", "dir", "getattr", "setattr", "delattr", "__import__",
}
MAX_CODE_CHARS = 30_000
MAX_STDOUT_CHARS = 20_000
MAX_ERROR_CHARS = 4_000
MAX_FIGURES = 6


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative import tidak diizinkan di sandbox.")
    root = name.split(".")[0]
    if root not in ALLOWED_ROOTS:
        raise ImportError(f"Import '{name}' tidak diizinkan di sandbox.")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _validate(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_ROOTS:
                    raise ValueError(f"Import '{alias.name}' tidak diizinkan di sandbox.")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_ROOTS:
                raise ValueError(f"Import dari '{node.module}' tidak diizinkan di sandbox.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise ValueError("Akses atribut dunder tidak diizinkan di sandbox.")
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES:
                raise ValueError(f"Penggunaan '{node.id}' tidak diizinkan di sandbox.")


def _safe_builtins() -> dict:
    safe = {k: v for k, v in vars(builtins).items() if k not in BLOCKED_NAMES}
    safe["__import__"] = _safe_import
    return safe


def _format_result(value) -> str:
    import pandas as pd
    if isinstance(value, pd.DataFrame):
        return value.to_string(max_rows=30, max_cols=25, max_colwidth=80)
    if isinstance(value, pd.Series):
        return value.to_string(max_rows=30)
    if value is None:
        return ""
    return repr(value)[:4000]


def main() -> None:
    out_dir = Path("/work")
    result_path = out_dir / "result.json"
    started = time.monotonic()
    result = {"ok": False, "stdout": "", "error": "", "figures": [], "elapsed": 0.0}
    try:
        payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        code = payload["code"]
        data_path = payload["data_path"]
        if len(code) > MAX_CODE_CHARS:
            raise ValueError("Kode terlalu panjang.")

        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)

        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd

        pd.set_option("display.max_rows", 30)
        pd.set_option("display.max_columns", 25)
        pd.set_option("display.width", 160)
        pd.set_option("display.max_colwidth", 80)
        plt.rcParams.update({
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 10,
        })

        df = pd.read_csv(data_path)
        ns = {
            "__builtins__": _safe_builtins(),
            "__name__": "__analysis__",
            "df": df, "pd": pd, "np": np, "plt": plt,
            "matplotlib": matplotlib,
        }

        tree = ast.parse(code, "<analysis>", "exec")
        _validate(tree)
        last_expr = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = ast.Expression(tree.body.pop().value)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                exec(compile(tree, "<analysis>", "exec"), ns)
                if last_expr is not None:
                    value = eval(compile(last_expr, "<analysis>", "eval"), ns)
                    rendered = _format_result(value)
                    if rendered:
                        print(rendered)
            finally:
                for idx, num in enumerate(plt.get_fignums()[:MAX_FIGURES], start=1):
                    fig = plt.figure(num)
                    fig.savefig(out_dir / f"fig_{idx}.png", dpi=110, bbox_inches="tight", facecolor="white")
                plt.close("all")

        stdout = buf.getvalue()
        result["ok"] = True
        result["stdout"] = stdout[:MAX_STDOUT_CHARS] + ("\n... [output dipotong]" if len(stdout) > MAX_STDOUT_CHARS else "")
        result["figures"] = sorted(p.name for p in out_dir.glob("fig_*.png"))
    except Exception as exc:
        tb = traceback.format_exc()
        lines = [ln for ln in tb.splitlines() if "sandbox_runner.py" not in ln and "line " in ln or not ln.startswith("  File")]
        msg = "\n".join(lines[-40:]) if lines else f"{type(exc).__name__}: {exc}"
        result["ok"] = False
        result["error"] = (f"{type(exc).__name__}: {exc}\n" + tb[-MAX_ERROR_CHARS:])[-MAX_ERROR_CHARS:]
        result["stdout"] = ""
    finally:
        result["elapsed"] = round(time.monotonic() - started, 2)
        result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
