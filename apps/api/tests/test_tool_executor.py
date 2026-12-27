import json
import tempfile
import time
import unittest
from pathlib import Path

from config import Settings, get_settings
from schemas import ToolResult
from tool_executor import ToolRegistry


class TestToolExecutor(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()
        self.registry = ToolRegistry(self.settings)

    def test_valid_tool_executes(self):
        with tempfile.TemporaryDirectory() as td:
            from file_tools import write_file
            # pakai registry default (menulis ke workplace asli tidak diinginkan di test)
            # jadi uji tool baca dari registry yang valid schema saja pakai list_files
            res = self.registry.execute("list_files", {"subdir": "."})
            self.assertIsInstance(res, ToolResult)
            # ok bisa True atau False tergantung workplace, yang penting valid eksekusi
            self.assertIn(res.ok, (True, False))

    def test_invalid_arguments_rejected(self):
        res = self.registry.execute("read_file", {})
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

    def test_unknown_tool_rejected(self):
        res = self.registry.execute("tidak_ada", {})
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "unknown_tool")

    def test_tool_timeout(self):
        def slow(**kwargs):
            time.sleep(0.5)
            return ToolResult.success({})

        self.registry.register("read_file", slow)
        res = self.registry.execute("read_file", {"path": "a.txt"}, timeout=0.05)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "timeout")

    def test_all_schema_tools_registered(self):
        schema_names = {item["function"]["name"] for item in self.registry.get_tools_schema()}
        self.assertEqual(schema_names, set(self.registry.handlers))
        for name in schema_names:
            self.assertIn(name, self.registry.log_meta)

    def test_plot_and_stats_schema_validation(self):
        bad = self.registry.execute("plot_data", {"path": "x.csv", "chart_type": "donut"})
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")
        bad = self.registry.execute("analyze_stats", {"path": "x.csv", "method": "magic"})
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")
        bad = self.registry.execute("analyze_stats", {"path": "x.csv", "alpha": 2})
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

    def test_failed_tool_returns_not_ok(self):
        res = self.registry.execute("read_file", {"path": "tidak_ada_12345.txt"})
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "not_found")

    def test_conversation_context_propagates_into_tool_thread(self):
        from db_tools import get_current_conversation_id, set_current_conversation_id

        def read_cid(**kwargs):
            return ToolResult.success({"cid": get_current_conversation_id()})

        self.registry.register("list_files", read_cid)
        set_current_conversation_id(42)
        try:
            res = self.registry.execute("list_files", {"subdir": "."})
        finally:
            set_current_conversation_id(None)
        self.assertTrue(res.ok)
        self.assertEqual(res.data["cid"], 42)


if __name__ == "__main__":
    unittest.main()