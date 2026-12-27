import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from config import get_settings
from run_turn import _cap_tool_content, _compact_analysis_tool_content, _select_tool_names, run_turn
from schemas import ToolResult


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.last_kwargs = {}

    def chat(self, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        if not self.responses:
            return {"message": {"role": "assistant", "content": ""}}
        return self.responses.pop(0)


class TestOrchestrator(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()

    def test_valid_tool_call_then_final(self):
        client = FakeClient([
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "function": {"name": "list_files", "arguments": "{}"},
                        }
                    ],
                }
            },
            {"message": {"role": "assistant", "content": "Selesai."}},
        ])
        messages = []
        res = run_turn(messages, "cek", conversation_id=1, settings=self.settings, client=client)
        self.assertEqual(res.task.status, "succeeded")
        self.assertEqual(res.final_content, "Selesai.")
        self.assertEqual(len(res.task.tool_calls), 1)

    def test_unknown_tool_recorded_not_crash(self):
        client = FakeClient([
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "ngawur", "arguments": "{}"}}
                    ],
                }
            },
            {"message": {"role": "assistant", "content": "Maaf tool tidak ada."}},
        ])
        res = run_turn([], "x", conversation_id=1, settings=self.settings, client=client)
        self.assertEqual(res.task.status, "succeeded")
        self.assertTrue(any(e["error_type"] == "unknown_tool" for e in res.task.errors))

    def test_invalid_json_arguments_rejected(self):
        client = FakeClient([
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "list_files", "arguments": "{bukan json"}}
                    ],
                }
            },
            {"message": {"role": "assistant", "content": "Gagal argumen."}},
        ])
        res = run_turn([], "x", conversation_id=1, settings=self.settings, client=client)
        self.assertTrue(any(e["error_type"] == "invalid_arguments" for e in res.task.errors))

    def test_failed_tool_does_not_mark_artifact(self):
        client = FakeClient([
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":"tidak_ada_999.txt"}',
                            },
                        }
                    ],
                }
            },
            {"message": {"role": "assistant", "content": "File tidak ada."}},
        ])
        res = run_turn([], "baca", conversation_id=1, settings=self.settings, client=client)
        self.assertEqual(len(res.task.artifacts), 0)
        self.assertTrue(any(e["tool"] == "read_file" for e in res.task.errors))

    def test_cancel_event(self):
        client = FakeClient([{"message": {"role": "assistant", "content": "x"}}])
        ev = threading.Event()
        ev.set()
        res = run_turn([], "x", conversation_id=1, settings=self.settings, client=client, cancel_event=ev)
        self.assertEqual(res.task.status, "cancelled")

    def test_max_tool_calls_returns_explicit_status(self):
        call = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "list_files", "arguments": "{}"}}
                ],
            }
        }
        client = FakeClient([call, call, call])
        settings = get_settings()
        from dataclasses import replace
        settings = replace(settings, max_tool_calls=1)
        res = run_turn([], "cek", conversation_id=1, settings=settings, client=client)
        self.assertEqual(res.task.status, "max_steps_reached")

    def test_missing_file_analysis_does_not_autosave(self):
        long_reply = "Maaf, file tes_analisis.csv tidak ditemukan di folder workplace. " * 4
        client = FakeClient([{"message": {"role": "assistant", "content": long_reply}}])
        with tempfile.TemporaryDirectory() as td:
            temp_settings = replace(self.settings, workplace_dir=Path(td).resolve())
            with patch("memory_tools.build_memory_context", return_value=""), \
                    patch("rag_tools.build_knowledge_context", return_value=""), \
                    patch("file_tools.get_settings", return_value=temp_settings):
                res = run_turn(
                    [],
                    "analisis file tes_analisis.csv dan buat grafiknya",
                    conversation_id=1,
                    settings=temp_settings,
                    client=client,
                )
            self.assertEqual(res.task.status, "succeeded")
            self.assertFalse(any(tc.get("name") == "write_file" for tc in res.task.tool_calls))
            self.assertEqual(res.task.artifacts, [])
            self.assertFalse((Path(td) / "esai_otomatis.txt").exists())
            sent = client.last_kwargs.get("messages") or []
            self.assertTrue(any(
                m.get("role") == "system" and "TIDAK ADA" in (m.get("content") or "")
                for m in sent
            ))

    def test_explicit_write_request_still_autosaves(self):
        content = "Ini esai panjang tentang kopi. " * 10
        client = FakeClient([{"message": {"role": "assistant", "content": content}}])
        with tempfile.TemporaryDirectory() as td:
            temp_settings = replace(self.settings, workplace_dir=Path(td).resolve())
            with patch("memory_tools.build_memory_context", return_value=""), \
                    patch("rag_tools.build_knowledge_context", return_value=""), \
                    patch("file_tools.get_settings", return_value=temp_settings):
                res = run_turn(
                    [],
                    "tulis esai singkat tentang kopi",
                    conversation_id=1,
                    settings=temp_settings,
                    client=client,
                )
            self.assertEqual(res.task.status, "succeeded")
            self.assertTrue(any(
                tc.get("name") == "write_file" and tc.get("result", {}).get("ok")
                for tc in res.task.tool_calls
            ))
            self.assertTrue((Path(td) / "esai_otomatis.txt").is_file())

    def test_existing_file_analysis_does_not_trigger_autosave(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "tes_analisis.csv").write_text(
                "nama,nilai\nAndi,85\nBudi,90\nCitra,78\n", encoding="utf-8"
            )
            temp_settings = replace(self.settings, workplace_dir=Path(td).resolve())
            client = FakeClient([
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {
                                    "name": "analyze_data",
                                    "arguments": '{"path":"tes_analisis.csv","chart":false}',
                                },
                            }
                        ],
                    }
                },
                {"message": {"role": "assistant", "content": "Rata-rata nilai adalah 84.33. " * 8}},
            ])
            with patch("memory_tools.build_memory_context", return_value=""), \
                    patch("rag_tools.build_knowledge_context", return_value=""), \
                    patch("file_tools.get_settings", return_value=temp_settings), \
                    patch("analysis_tools.get_settings", return_value=temp_settings):
                res = run_turn(
                    [],
                    "analisis file tes_analisis.csv dan buat grafiknya",
                    conversation_id=1,
                    settings=temp_settings,
                    client=client,
                )
            analyze = [tc for tc in res.task.tool_calls if tc.get("name") == "analyze_data"]
            self.assertEqual(len(analyze), 1)
            self.assertTrue(analyze[0]["result"]["ok"])
            summary = analyze[0]["result"]["data"]["overview"]["numeric_summary"]["nilai"]
            self.assertAlmostEqual(summary["mean"], 84.3333, places=3)
            self.assertFalse(any(tc.get("name") == "write_file" for tc in res.task.tool_calls))
            self.assertFalse((Path(td) / "esai_otomatis.txt").exists())

    def test_query_export_intent_allows_folder_and_save_without_write_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            (root / "data.csv").write_text(
                "kategori,nilai\nA,10\nA,20\nB,5\n", encoding="utf-8"
            )
            temp_settings = replace(self.settings, workplace_dir=root)
            client = FakeClient([
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {
                                    "name": "create_folder",
                                    "arguments": '{"path":"exports","parents":true}',
                                },
                            }
                        ],
                    }
                },
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c2",
                                "function": {
                                    "name": "query_data",
                                    "arguments": (
                                        '{"path":"data.csv","group_by":"kategori",'
                                        '"agg_column":"nilai","agg_func":"sum",'
                                        '"sort_by":"nilai","ascending":false,'
                                        '"save_to":"exports/rekap.csv"}'
                                    ),
                                },
                            }
                        ],
                    }
                },
                {"message": {"role": "assistant", "content": "Selesai, hasil diekspor ke exports/rekap.csv."}},
            ])
            with patch("memory_tools.build_memory_context", return_value=""), \
                    patch("rag_tools.build_knowledge_context", return_value=""), \
                    patch("file_tools.get_settings", return_value=temp_settings), \
                    patch("analysis_tools.get_settings", return_value=temp_settings):
                res = run_turn(
                    [],
                    "Dari data.csv, hitung total nilai per kategori lalu export hasilnya ke exports/rekap.csv",
                    conversation_id=1,
                    settings=temp_settings,
                    client=client,
                )
            self.assertEqual(res.task.status, "succeeded")
            self.assertFalse(res.task.errors)
            self.assertTrue(any(
                tc.get("name") == "query_data" and tc.get("result", {}).get("ok")
                for tc in res.task.tool_calls
            ))
            self.assertTrue((root / "exports" / "rekap.csv").is_file())
            self.assertFalse(any(tc.get("name") == "write_file" for tc in res.task.tool_calls))
            self.assertTrue(any(a.get("tool") == "query_data" for a in res.task.artifacts))

    def test_plot_data_creates_chart_artifact_without_write_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            (root / "data.csv").write_text(
                "kategori,nilai\nA,10\nA,20\nB,5\n", encoding="utf-8"
            )
            temp_settings = replace(self.settings, workplace_dir=root)
            client = FakeClient([
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {
                                    "name": "plot_data",
                                    "arguments": (
                                        '{"path":"data.csv","chart_type":"bar",'
                                        '"x_column":"kategori","y_column":"nilai","agg":"sum"}'
                                    ),
                                },
                            }
                        ],
                    }
                },
                {"message": {"role": "assistant", "content": "Grafiknya sudah jadi di folder charts."}},
            ])
            with patch("memory_tools.build_memory_context", return_value=""), \
                    patch("rag_tools.build_knowledge_context", return_value=""), \
                    patch("file_tools.get_settings", return_value=temp_settings), \
                    patch("analysis_tools.get_settings", return_value=temp_settings):
                res = run_turn(
                    [],
                    "buat grafik bar kategori vs nilai dari data.csv lalu simpan",
                    conversation_id=1,
                    settings=temp_settings,
                    client=client,
                )
            self.assertEqual(res.task.status, "succeeded")
            self.assertFalse(any(tc.get("name") == "write_file" for tc in res.task.tool_calls))
            plot_calls = [tc for tc in res.task.tool_calls if tc.get("name") == "plot_data"]
            self.assertEqual(len(plot_calls), 1)
            self.assertTrue(plot_calls[0]["result"]["ok"])
            chart_path = plot_calls[0]["result"]["data"]["chart_path"]
            self.assertTrue((root / chart_path).is_file())
            self.assertTrue(any(
                a.get("tool") == "plot_data" and a.get("path") == chart_path
                for a in res.task.artifacts
            ))
            self.assertFalse((root / "esai_otomatis.txt").exists())

    def test_truncated_response_adds_warning(self):
        client = FakeClient([
            {
                "message": {"role": "assistant", "content": "Jawaban terpotong di tengah"},
                "done_reason": "length",
            }
        ])
        res = run_turn([], "jelaskan singkat", conversation_id=1, settings=self.settings, client=client)
        self.assertEqual(res.task.status, "succeeded")
        self.assertTrue(any("terpotong" in w for w in res.task.warnings))

    def test_compact_analyze_data_keeps_quality(self):
        payload = {
            "ok": True,
            "data": {
                "overview": {"file": "a.csv", "rows": 100, "numeric_summary": {"x": {"mean": 1}}},
                "quality": {"missing_cells": 3, "duplicate_rows": 2},
                "columns": [
                    {
                        "name": f"c{i}",
                        "dtype": "int64",
                        "missing": 0,
                        "unique": 5,
                        "stats": {"mean": i, "pad": "x" * 200},
                    }
                    for i in range(20)
                ],
                "correlations": [
                    {"column_a": f"a{i}", "column_b": "b", "pearson": 0.9}
                    for i in range(10)
                ],
            },
            "error": None,
            "error_type": None,
            "metadata": {},
            "retryable": False,
        }
        compact = _compact_analysis_tool_content("analyze_data", json.dumps(payload), 2800)
        parsed = json.loads(compact)
        self.assertEqual(parsed["data"]["quality"]["duplicate_rows"], 2)
        self.assertEqual(len(parsed["data"]["correlations"]), 5)
        self.assertEqual(parsed["data"]["missing_by_column"]["c0"], 0)
        self.assertNotIn("stats", compact)
        self.assertLessEqual(len(compact), 2800)

    def test_cap_tool_content_total_budget(self):
        msgs = [
            {"role": "tool", "tool_name": "read_file", "content": "a" * 1500},
            {"role": "tool", "tool_name": "read_file", "content": "b" * 1500},
            {"role": "tool", "tool_name": "read_file", "content": "c" * 1500},
        ]
        capped = _cap_tool_content(msgs)
        total = sum(len(m["content"]) for m in capped)
        self.assertLessEqual(total, 3040)
        self.assertTrue(capped[2]["content"].startswith("c"))
        self.assertEqual(capped[0]["content"], "[dipotong karena batas konteks]")


    def test_dynamic_tool_selection_reduces_schema(self):
        analysis_names = _select_tool_names(
            "analisis data penjualan.csv buat grafik dan export rekap", []
        )
        self.assertIn("analyze_pipeline", analysis_names)
        self.assertIn("plot_data", analysis_names)
        self.assertNotIn("web_search", analysis_names)
        self.assertLess(len(analysis_names), 16)

        web_names = _select_tool_names("cari berita terbaru di internet", [])
        self.assertIn("web_search", web_names)
        self.assertNotIn("analyze_pipeline", web_names)

        client = FakeClient([{"message": {"role": "assistant", "content": "Halo."}}])
        run_turn([], "halo", conversation_id=1, settings=self.settings, client=client)
        sent_names = {t["function"]["name"] for t in client.last_kwargs["tools"]}
        self.assertLess(len(sent_names), 18)
        self.assertNotIn("web_search", sent_names)

    def test_analyze_pipeline_artifacts_without_write_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            (root / "data.csv").write_text(
                "kategori,nilai\nA,10\nA,20\nB,5\n", encoding="utf-8"
            )
            temp_settings = replace(self.settings, workplace_dir=root)
            args = json.dumps({
                "path": "data.csv",
                "group_by": "kategori",
                "value_column": "nilai",
                "chart_types": "bar",
                "export_path": "exports/rekap.csv",
            })
            client = FakeClient([
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "function": {"name": "analyze_pipeline", "arguments": args}}
                        ],
                    }
                },
                {"message": {"role": "assistant", "content": "Laporan selesai."}},
            ])
            with patch("memory_tools.build_memory_context", return_value=""), \
                    patch("rag_tools.build_knowledge_context", return_value=""), \
                    patch("file_tools.get_settings", return_value=temp_settings), \
                    patch("analysis_tools.get_settings", return_value=temp_settings):
                res = run_turn(
                    [],
                    "analisis data.csv buat grafik dan export rekap",
                    conversation_id=1,
                    settings=temp_settings,
                    client=client,
                )
            self.assertEqual(res.task.status, "succeeded")
            self.assertFalse(any(tc.get("name") == "write_file" for tc in res.task.tool_calls))
            pipeline_calls = [tc for tc in res.task.tool_calls if tc.get("name") == "analyze_pipeline"]
            self.assertEqual(len(pipeline_calls), 1)
            self.assertTrue(pipeline_calls[0]["result"]["ok"])
            artifacts = {a.get("path") for a in res.task.artifacts}
            self.assertIn("exports/rekap.csv", artifacts)
            self.assertTrue(any(str(path).startswith("charts/") for path in artifacts))
            sent_names = {t["function"]["name"] for t in client.last_kwargs["tools"]}
            self.assertIn("analyze_pipeline", sent_names)
            self.assertTrue(res.task.warnings == [] or all("error" not in w for w in res.task.warnings))

    def test_compact_analyze_pipeline_keeps_compare_json(self):
        payload = {
            "ok": True,
            "data": {
                "file": "a.xlsx",
                "sheet": "Data",
                "available_sheets": ["Data", "Target"],
                "rows": 100,
                "columns": 10,
                "quality": {
                    "missing_cells": 3,
                    "duplicate_rows": 2,
                    "missing_by_column": {"a": 3},
                    "categorical_columns": ["x"] * 40,
                },
                "numeric_summary": {
                    f"col{i}": {
                        "count": 10, "mean": i, "std": 1, "min": 0,
                        "q1": 1, "median": 2, "q3": 3, "max": 4, "sum": 100,
                    }
                    for i in range(20)
                },
                "groups": {
                    "region": {
                        "agg": "sum",
                        "value_column": "revenue",
                        "rows": [{"group": f"R{i}", "n": 10, "value": i} for i in range(15)],
                    }
                },
                "stats": {
                    "anova": [{"x_column": "region", "p_value": 0.5, "significant": False}],
                    "top_correlations": [{"column_a": f"a{i}", "column_b": "b", "pearson": 0.9} for i in range(10)],
                    "regression": {
                        "x_column": "a", "y_column": "b", "slope": 1, "intercept": 2,
                        "r": 0.5, "r_squared": 0.25, "p_value": 0.01, "rmse": 1, "mae": 1,
                        "pad": "x" * 300, "significant": True,
                    },
                },
                "compare": {
                    "sheet": "Target",
                    "key": "region",
                    "rows": [
                        {
                            "key": f"R{i}", "actual_count": 10, "actual_revenue": 100,
                            "target_revenue": 120, "target_revenue_pct": 83.33,
                        }
                        for i in range(12)
                    ],
                },
                "charts": ["charts/a.png"],
                "export_path": "exports/a.csv",
            },
            "error": None,
            "error_type": None,
            "metadata": {},
            "retryable": False,
        }
        compact = _compact_analysis_tool_content("analyze_pipeline", json.dumps(payload), 2800)
        parsed = json.loads(compact)
        data = parsed["data"]
        self.assertLessEqual(len(compact), 2800)
        self.assertEqual(data["quality"]["missing_cells"], 3)
        self.assertEqual(data["compare"]["key"], "region")
        self.assertGreaterEqual(len(data["compare"]["rows"]), 5)
        self.assertEqual(data["charts"], ["charts/a.png"])

    def test_negated_edit_phrase_does_not_trigger_autosave(self):
        long_reply = "Perbandingan selesai. Region yang mencapai target adalah Bandung. " * 5
        client = FakeClient([{"message": {"role": "assistant", "content": long_reply}}])
        with tempfile.TemporaryDirectory() as td:
            temp_settings = replace(self.settings, workplace_dir=Path(td).resolve())
            with patch("memory_tools.build_memory_context", return_value=""), \
                    patch("rag_tools.build_knowledge_context", return_value=""), \
                    patch("file_tools.get_settings", return_value=temp_settings):
                res = run_turn(
                    [],
                    "Bandingkan realisasi dan target per region. Jangan ubah file asli.",
                    conversation_id=1,
                    settings=temp_settings,
                    client=client,
                )
            self.assertEqual(res.task.status, "succeeded")
            self.assertFalse(any(tc.get("name") == "write_file" for tc in res.task.tool_calls))
            self.assertFalse((Path(td) / "esai_otomatis.txt").exists())
            sent_names = {t["function"]["name"] for t in client.last_kwargs["tools"]}
            self.assertIn("analyze_pipeline", sent_names)

    def test_duplicate_analysis_tools_reuse_pipeline_result(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            (root / "data.csv").write_text(
                "kategori,nilai\nA,10\nA,20\nB,5\nB,8\n", encoding="utf-8"
            )
            temp_settings = replace(self.settings, workplace_dir=root)
            pipeline_args = json.dumps({
                "path": "data.csv",
                "group_by": "kategori",
                "value_column": "nilai",
                "chart_types": "bar",
            })
            duplicate_calls = [
                {"id": "c2", "function": {"name": "analyze_data", "arguments": '{"path":"data.csv"}'}},
                {"id": "c3", "function": {
                    "name": "query_data",
                    "arguments": '{"path":"data.csv","group_by":"kategori","agg_column":"nilai","agg_func":"sum"}',
                }},
                {"id": "c4", "function": {
                    "name": "analyze_stats",
                    "arguments": '{"path":"data.csv","method":"anova","x_column":"kategori","y_column":"nilai"}',
                }},
                {"id": "c5", "function": {
                    "name": "plot_data",
                    "arguments": '{"path":"data.csv","chart_type":"bar","x_column":"kategori","y_column":"nilai","agg":"sum"}',
                }},
            ]
            client = FakeClient([
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "function": {"name": "analyze_pipeline", "arguments": pipeline_args}}
                        ],
                    }
                },
                {"message": {"role": "assistant", "content": "", "tool_calls": duplicate_calls}},
                {"message": {"role": "assistant", "content": "Laporan selesai dari pipeline."}},
            ])
            with patch("memory_tools.build_memory_context", return_value=""), \
                    patch("rag_tools.build_knowledge_context", return_value=""), \
                    patch("file_tools.get_settings", return_value=temp_settings), \
                    patch("analysis_tools.get_settings", return_value=temp_settings):
                res = run_turn(
                    [],
                    "analisis data.csv buat grafik dan statistik",
                    conversation_id=1,
                    settings=temp_settings,
                    client=client,
                )
            self.assertEqual(res.task.status, "succeeded")
            self.assertEqual(res.task.errors, [])
            by_name = {tc.get("name"): tc for tc in res.task.tool_calls}
            for name in ("analyze_data", "query_data", "analyze_stats", "plot_data"):
                self.assertTrue(by_name[name]["result"]["data"].get("reused_pipeline"), name)
            self.assertTrue(by_name["analyze_pipeline"]["result"]["ok"])

if __name__ == "__main__":
    unittest.main()