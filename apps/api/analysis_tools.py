"""Titik masuk publik ``analysis_tools``.

Implementasi dipecah ke modul datalab: profiling, querying, visualization,
statistics, dan analysis_pipeline. Modul ini menjaga impor lama tetap stabil
(tool_executor, tool_worker, dan tes) sekaligus target monkeypatch
``analysis_tools.get_settings``.
"""
from __future__ import annotations

from config import get_settings

from datalab.analysis_pipeline import analyze_pipeline
from datalab.profiling import _format_metric, analyze_data
from datalab.querying import query_data
from datalab.statistics import analyze_stats
from datalab.visualization import plot_data

__all__ = [
    "get_settings", "analyze_data", "query_data", "plot_data",
    "analyze_stats", "analyze_pipeline", "_format_metric",
]
