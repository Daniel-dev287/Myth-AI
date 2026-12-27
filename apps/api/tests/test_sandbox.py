from __future__ import annotations

import time
from pathlib import Path

import pytest

from datalab import config
from datalab import sandbox


def test_sandbox_not_available_error(monkeypatch, small_dataset):
    monkeypatch.setattr(sandbox, "bwrap_available", lambda: False)
    with pytest.raises(sandbox.SandboxUnavailable):
        sandbox.run_python("print(1)", small_dataset)


def test_basic_execution(small_dataset):
    code = (
        "print('halo', df.shape)\n"
        "print(int(df['total'].sum()))\n"
        "df.groupby('kategori')['total'].sum()"
    )
    res = sandbox.run_python(code, small_dataset, timeout=40)
    assert res.ok, res.error
    assert "halo (8, 8)" in res.stdout
    assert "1260000" in res.stdout
    assert "kategori" in res.stdout
    assert res.figures == []
    assert res.elapsed >= 0


def test_figure_is_saved(small_dataset):
    code = (
        "import matplotlib.pyplot as plt\n"
        "plt.hist(df['total'])\n"
        "plt.title('Total')\n"
        "print('ok')\n"
    )
    res = sandbox.run_python(code, small_dataset, timeout=40)
    assert res.ok, res.error
    assert len(res.figures) == 1
    assert config.abs_path(res.figures[0]).exists()
    assert config.abs_path(res.figures[0]).stat().st_size > 1000


def test_error_captured(small_dataset):
    res = sandbox.run_python("print('sebelum')\nprint(1/0)\n", small_dataset, timeout=40)
    assert not res.ok
    assert "ZeroDivisionError" in res.error


def test_ast_blocks_imports_and_dunder(small_dataset):
    for code in (
        "import os\nprint(os.listdir('/'))",
        "import subprocess\nprint(subprocess.run(['id']))",
        "print((1).__class__)",
        "print(open('/etc/passwd').read())",
    ):
        res = sandbox.run_python(code, small_dataset, timeout=40)
        assert not res.ok, code
        assert "tidak diizinkan" in res.error, res.error


def test_bwrap_blocks_home_and_network(small_dataset):
    res = sandbox.run_python(
        "import pandas as pd\nprint(pd.read_csv('/home/daniel/.bashrc'))\n", small_dataset, timeout=40
    )
    assert not res.ok
    assert "FileNotFoundError" in res.error or "No such file" in res.error
    res2 = sandbox.run_python("import socket\ns = socket.socket()\n", small_dataset, timeout=40)
    assert not res2.ok
    assert "socket" in res2.error


def test_timeout(small_dataset):
    started = time.monotonic()
    res = sandbox.run_python("x = 0\nwhile True:\n    x += 1\n", small_dataset, timeout=2)
    assert not res.ok
    assert "Waktu eksekusi habis" in res.error or "melebihi batas resource" in res.error
    assert time.monotonic() - started < 25


def test_allowed_sklearn_import(small_dataset):
    res = sandbox.run_python(
        "from sklearn.linear_model import LinearRegression\n"
        "model = LinearRegression()\nprint('import ok', type(model))\n",
        small_dataset, timeout=40,
    )
    assert res.ok, res.error
    assert "import ok" in res.stdout and "LinearRegression" in res.stdout
