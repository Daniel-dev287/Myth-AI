import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from analysis_tools import _format_metric, analyze_data, analyze_pipeline, analyze_stats, plot_data, query_data
from config import get_settings


SAMPLE_ROWS = [
    ["name", "dept", "salary", "age", "active", "join_date", "country"],
    ["Ani", "Sales", "5000", "25", "true", "2020-01-01", "ID"],
    ["Budi", "Sales", "6000", "30", "false", "2019-05-10", "ID"],
    ["Citra", "IT", "7000", "35", "true", "2021-03-15", "ID"],
    ["Citra", "IT", "7000", "35", "true", "2021-03-15", "ID"],
    ["Eka", "HR", "", "40", "true", "2022-07-20", "ID"],
    ["Fajar", "HR", "4500", "25", "false", "2018-11-01", "ID"],
]


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        with (self.root / "sample.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(SAMPLE_ROWS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_analyze_profile_quality_and_stats(self):
        res = analyze_data("sample.csv", root=self.root)
        self.assertTrue(res.ok, res.error)
        data = res.data

        overview = data["overview"]
        self.assertEqual(overview["file"], "sample.csv")
        self.assertEqual(overview["rows"], 6)
        self.assertEqual(overview["columns"], 7)
        self.assertIsNone(overview["sheet"])
        self.assertEqual(overview["available_sheets"], [])
        self.assertIn("salary", overview["column_names"])
        self.assertEqual(overview["numeric_summary"]["salary"]["mean"], 5900.0)

        salary = next(c for c in data["columns"] if c["name"] == "salary")
        self.assertEqual(salary["missing"], 1)
        self.assertEqual(salary["non_null"], 5)
        self.assertEqual(salary["missing_pct"], 16.67)
        stats = salary["stats"]
        for key in ("count", "mean", "std", "min", "q1", "median", "q3", "max", "iqr", "outliers", "skew", "sum"):
            self.assertIn(key, stats)
        self.assertEqual(stats["count"], 5)
        self.assertEqual(stats["mean"], 5900.0)
        self.assertEqual(stats["min"], 4500.0)
        self.assertEqual(stats["median"], 6000.0)
        self.assertEqual(stats["max"], 7000.0)
        self.assertEqual(stats["sum"], 29500.0)

        dept = next(c for c in data["columns"] if c["name"] == "dept")
        self.assertEqual(dept["unique"], 3)
        top = {item["value"]: item["count"] for item in dept["top_values"]}
        self.assertEqual(top, {"Sales": 2, "IT": 2, "HR": 2})
        self.assertAlmostEqual(dept["top_values"][0]["pct"], 33.33, places=2)

        quality = data["quality"]
        self.assertEqual(quality["missing_cells"], 1)
        self.assertEqual(quality["duplicate_rows"], 1)
        self.assertIn("country", quality["constant_columns"])
        self.assertIn("salary", quality["columns_with_missing"])
        self.assertIn("salary", quality["numeric_columns"])
        self.assertIn("age", quality["numeric_columns"])
        self.assertIn("dept", quality["categorical_columns"])
        self.assertIn("join_date", quality["datetime_columns"])
        self.assertNotIn("join_date", quality["categorical_columns"])

        self.assertIsInstance(data["correlations"], list)
        if data["correlations"]:
            first = data["correlations"][0]
            self.assertEqual(set(first), {"column_a", "column_b", "pearson"})

    def test_analyze_backward_compatible_chart(self):
        res = analyze_data("sample.csv", chart=True, root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertIn("chart_path", res.data)
        chart_file = self.root / res.data["chart_path"]
        self.assertTrue(chart_file.is_file())
        self.assertGreater(chart_file.stat().st_size, 0)

    def test_analyze_missing_and_sandbox_errors(self):
        res = analyze_data("tidak_ada.csv", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "not_found")

        res = analyze_data("../luar.csv", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "path_outside_sandbox")

    def test_analyze_row_limit_guard(self):
        settings = replace(get_settings(), workplace_dir=self.root, max_analysis_rows=2)
        with patch("analysis_tools.get_settings", return_value=settings):
            res = analyze_data("sample.csv", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "too_many_rows")

    def test_analyze_excel_multi_sheet(self):
        path = self.root / "multi.xlsx"
        first = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        second = pd.DataFrame({"k": ["p", "q", "p"], "v": [10, 20, 30]})
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            first.to_excel(writer, sheet_name="Sheet1", index=False)
            second.to_excel(writer, sheet_name="Data2", index=False)

        res = analyze_data("multi.xlsx", root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["overview"]["sheet"], "Sheet1")
        self.assertEqual(res.data["overview"]["available_sheets"], ["Sheet1", "Data2"])

        res2 = analyze_data("multi.xlsx", sheet="Data2", root=self.root)
        self.assertTrue(res2.ok, res2.error)
        self.assertEqual(res2.data["overview"]["sheet"], "Data2")
        self.assertEqual(res2.data["overview"]["rows"], 3)
        self.assertEqual(res2.data["overview"]["column_names"], ["k", "v"])

        res3 = analyze_data("multi.xlsx", sheet="TidakAda", root=self.root)
        self.assertFalse(res3.ok)
        self.assertEqual(res3.error_type, "invalid_arguments")
        self.assertIn("Data2", res3.error)

        q = query_data(
            "multi.xlsx",
            sheet="Data2",
            group_by="k",
            agg_column="v",
            agg_func="sum",
            sort_by="sum_v",
            ascending=False,
            root=self.root,
        )
        self.assertTrue(q.ok, q.error)
        self.assertEqual([r["k"] for r in q.data["rows"]], ["p", "q"])
        self.assertEqual([r["sum_v"] for r in q.data["rows"]], [40, 20])

    def test_query_filter_operators(self):
        res = query_data(
            "sample.csv",
            filter_column="dept",
            filter_operator="==",
            filter_value="Sales",
            root=self.root,
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["rows_matched"], 2)
        self.assertEqual(res.data["rows_result"], 2)
        self.assertEqual({r["name"] for r in res.data["rows"]}, {"Ani", "Budi"})

        res = query_data(
            "sample.csv",
            filter_column="salary",
            filter_operator=">",
            filter_value=6000,
            root=self.root,
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["rows_matched"], 2)
        self.assertEqual([r["name"] for r in res.data["rows"]], ["Citra", "Citra"])

        res = query_data(
            "sample.csv",
            filter_column="name",
            filter_operator="contains",
            filter_value="an",
            root=self.root,
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["rows_matched"], 1)
        self.assertEqual(res.data["rows"][0]["name"], "Ani")

        bad = query_data(
            "sample.csv",
            filter_column="salary",
            filter_operator=">",
            filter_value="bukan_angka",
            root=self.root,
        )
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

        bad = query_data("sample.csv", filter_column="dept", filter_value=None, root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

    def test_query_group_agg_sort_limit_and_truncated(self):
        res = query_data(
            "sample.csv",
            group_by="dept",
            agg_column="salary",
            agg_func="sum",
            sort_by="sum_salary",
            ascending=False,
            limit=2,
            root=self.root,
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["rows_result"], 3)
        self.assertEqual(len(res.data["rows"]), 2)
        self.assertTrue(res.data["truncated"])
        self.assertEqual([r["dept"] for r in res.data["rows"]], ["IT", "Sales"])
        self.assertEqual(res.data["rows"][0]["sum_salary"], 14000.0)
        self.assertEqual(res.data["rows"][1]["sum_salary"], 11000.0)

        alias_res = query_data(
            "sample.csv",
            group_by="dept",
            agg_column="salary",
            agg_func="sum",
            sort_by="salary",
            ascending=False,
            limit=1,
            root=self.root,
        )
        self.assertTrue(alias_res.ok, alias_res.error)
        self.assertEqual(alias_res.data["rows"][0]["dept"], "IT")
        self.assertEqual(alias_res.data["rows"][0]["sum_salary"], 14000.0)

        count_res = query_data("sample.csv", group_by="dept", root=self.root)
        self.assertTrue(count_res.ok, count_res.error)
        counts = {r["dept"]: r["count"] for r in count_res.data["rows"]}
        self.assertEqual(counts, {"Sales": 2, "IT": 2, "HR": 2})

        overall = query_data("sample.csv", agg_column="salary", agg_func="mean", root=self.root)
        self.assertTrue(overall.ok, overall.error)
        self.assertEqual(overall.data["rows_result"], 1)
        self.assertEqual(overall.data["rows"][0]["mean_salary"], 5900.0)

        preview = query_data("sample.csv", limit=2, root=self.root)
        self.assertTrue(preview.ok, preview.error)
        self.assertEqual(preview.data["rows_result"], 6)
        self.assertEqual(len(preview.data["rows"]), 2)
        self.assertTrue(preview.data["truncated"])

    def test_query_validation_errors(self):
        bad = query_data("sample.csv", group_by="dept", agg_column="name", agg_func="mean", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

        bad = query_data("sample.csv", group_by="dept", agg_func="sum", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

        bad = query_data("sample.csv", sort_by="tidak_ada", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

        bad = query_data("sample.csv", limit=0, root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

        bad = query_data("sample.csv", limit=101, root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

        bad = query_data("sample.csv", group_by="tidak_ada", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

        bad = query_data("sample.csv", filter_column="dept", filter_operator="like", filter_value="S", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")

    def test_query_export_csv_xlsx_and_bare_name(self):
        res = query_data(
            "sample.csv",
            filter_column="dept",
            filter_operator="==",
            filter_value="Sales",
            save_to="exports/sales.csv",
            root=self.root,
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["saved_path"], "exports/sales.csv")
        self.assertEqual(res.data["rows_saved"], 2)
        exported = self.root / "exports" / "sales.csv"
        self.assertTrue(exported.is_file())
        df = pd.read_csv(exported)
        self.assertEqual(list(df["name"]), ["Ani", "Budi"])

        res = query_data(
            "sample.csv",
            group_by="dept",
            agg_column="salary",
            agg_func="mean",
            save_to="rekap_salary.xlsx",
            root=self.root,
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["saved_path"], "exports/rekap_salary.xlsx")
        exported_xlsx = self.root / "exports" / "rekap_salary.xlsx"
        self.assertTrue(exported_xlsx.is_file())
        df = pd.read_excel(exported_xlsx, engine="openpyxl")
        self.assertEqual(len(df), 3)
        self.assertIn("mean_salary", df.columns)

    def test_query_export_rejects_unsafe_path_and_format(self):
        res = query_data("sample.csv", save_to="../keluar.csv", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "path_outside_sandbox")
        self.assertFalse((self.root.parent / "keluar.csv").exists())

        absolute = str(self.root / "abs.csv")
        res = query_data("sample.csv", save_to=absolute, root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "path_outside_sandbox")
        self.assertFalse(Path(absolute).exists())

        res = query_data("sample.csv", save_to="exports/hasil.txt", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

    def test_plot_data_bar_line_pie_and_sheet(self):
        res = plot_data(
            "sample.csv", chart_type="bar", x_column="dept", y_column="salary", agg="sum", root=self.root
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["groups_total"], 3)
        self.assertEqual(res.data["rows_used"], 5)
        self.assertTrue(res.data["chart_path"].startswith("charts/"))
        self.assertTrue((self.root / res.data["chart_path"]).is_file())
        self.assertEqual(res.data["series_preview"]["items"][0]["label"], "IT")
        self.assertEqual(res.data["series_preview"]["items"][0]["value"], 14000)

        count_res = plot_data("sample.csv", chart_type="bar", x_column="dept", root=self.root)
        self.assertTrue(count_res.ok, count_res.error)
        self.assertEqual(count_res.data["agg"], "count")
        self.assertEqual(sum(i["value"] for i in count_res.data["series_preview"]["items"]), 6)

        line_res = plot_data(
            "sample.csv", chart_type="line", x_column="join_date", y_column="salary", agg="mean", root=self.root
        )
        self.assertTrue(line_res.ok, line_res.error)
        self.assertEqual(line_res.data["points"], 4)
        self.assertTrue((self.root / line_res.data["chart_path"]).is_file())

        pie_res = plot_data(
            "sample.csv", chart_type="pie", x_column="dept", y_column="salary", agg="sum", root=self.root
        )
        self.assertTrue(pie_res.ok, pie_res.error)
        total = sum(i["value"] for i in pie_res.data["series_preview"]["items"])
        self.assertEqual(total, 29500)
        self.assertTrue((self.root / pie_res.data["chart_path"]).is_file())

        xlsx = self.root / "plot_multi.xlsx"
        pd.DataFrame({"k": ["p", "q", "p"], "v": [10, 20, 30]}).to_excel(xlsx, index=False)
        sheet_res = plot_data(
            "plot_multi.xlsx",
            chart_type="bar",
            x_column="k",
            y_column="v",
            agg="sum",
            sheet="Sheet1",
            root=self.root,
        )
        self.assertTrue(sheet_res.ok, sheet_res.error)
        self.assertEqual(sheet_res.data["sheet"], "Sheet1")
        self.assertEqual(sheet_res.data["series_preview"]["items"][0]["value"], 40)

    def test_plot_data_scatter_histogram_box_heatmap(self):
        scatter = plot_data("sample.csv", chart_type="scatter", x_column="salary", y_column="age", root=self.root)
        self.assertTrue(scatter.ok, scatter.error)
        self.assertEqual(scatter.data["rows_used"], 5)
        self.assertEqual(scatter.data["points_plotted"], 5)
        self.assertIsNotNone(scatter.data["pearson"])
        self.assertTrue((self.root / scatter.data["chart_path"]).is_file())

        hist = plot_data("sample.csv", chart_type="histogram", x_column="salary", root=self.root)
        self.assertTrue(hist.ok, hist.error)
        self.assertEqual(hist.data["summary"]["count"], 5)
        self.assertEqual(hist.data["summary"]["mean"], 5900.0)
        self.assertTrue((self.root / hist.data["chart_path"]).is_file())

        box = plot_data("sample.csv", chart_type="box", y_column="salary", x_column="dept", root=self.root)
        self.assertTrue(box.ok, box.error)
        self.assertEqual(box.data["groups_total"], 3)
        self.assertEqual(box.data["rows_used"], 5)
        self.assertEqual(len(box.data["series_preview"]["groups"]), 3)
        self.assertTrue((self.root / box.data["chart_path"]).is_file())

        box_one = plot_data("sample.csv", chart_type="box", y_column="salary", root=self.root)
        self.assertTrue(box_one.ok, box_one.error)
        self.assertEqual(box_one.data["groups_total"], 1)

        heat = plot_data("sample.csv", chart_type="corr_heatmap", root=self.root)
        self.assertTrue(heat.ok, heat.error)
        self.assertGreaterEqual(len(heat.data["columns"]), 2)
        self.assertIn("salary", heat.data["columns"])
        self.assertIn("age", heat.data["columns"])
        self.assertTrue((self.root / heat.data["chart_path"]).is_file())

    def test_plot_data_errors_and_truncation(self):
        res = plot_data("sample.csv", chart_type="donut", x_column="dept", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

        res = plot_data("sample.csv", chart_type="bar", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

        res = plot_data("sample.csv", chart_type="bar", x_column="dept", y_column="name", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

        res = plot_data("sample.csv", chart_type="bar", x_column="tidak_ada", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")
        self.assertIn("dept", res.error)

        res = plot_data("sample.csv", chart_type="line", x_column="join_date", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

        res = plot_data(
            "sample.csv", chart_type="line", x_column="join_date", y_column="salary", agg="count", root=self.root
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

        res = plot_data("sample.csv", chart_type="histogram", x_column="name", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

        res = plot_data("sample.csv", chart_type="scatter", x_column="name", y_column="age", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

        (self.root / "one_num.csv").write_text("label,nilai\na,1\nb,2\n", encoding="utf-8")
        res = plot_data("one_num.csv", chart_type="corr_heatmap", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_data")

        (self.root / "neg.csv").write_text("cat,val\na,-1\nb,2\n", encoding="utf-8")
        res = plot_data("neg.csv", chart_type="pie", x_column="cat", y_column="val", agg="sum", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")

        res = plot_data("tidak_ada.csv", chart_type="bar", x_column="dept", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "not_found")

        res = plot_data("../luar.csv", chart_type="bar", x_column="dept", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "path_outside_sandbox")

        (self.root / "empty.csv").write_text("cat,val\n", encoding="utf-8")
        res = plot_data("empty.csv", chart_type="bar", x_column="cat", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "empty_data")

        (self.root / "many.csv").write_text(
            "cat,val\n" + "".join(f"C{i:02d},{i}\n" for i in range(1, 26)), encoding="utf-8"
        )
        res = plot_data("many.csv", chart_type="bar", x_column="cat", y_column="val", root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["groups_total"], 25)
        self.assertEqual(res.data["groups_plotted"], 20)
        self.assertTrue(res.data["truncated"])

        res = plot_data("many.csv", chart_type="pie", x_column="cat", y_column="val", root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertTrue(res.data["truncated"])
        labels = [item["label"] for item in res.data["series_preview"]["items"]]
        self.assertIn("Lainnya", labels)

    def _write_stats_csv(self) -> None:
        rows = [
            ["group", "value", "x", "y", "cat1", "cat2", "px", "py"],
            ["A", "10", "1", "2", "A", "X", "10", "9"],
            ["A", "12", "2", "1", "A", "Y", "12", "10"],
            ["A", "14", "3", "4", "A", "X", "14", "13"],
            ["A", "16", "4", "3", "A", "Y", "16", "14"],
            ["A", "18", "5", "5", "A", "X", "18", "16"],
            ["B", "20", "", "", "B", "X", "", ""],
            ["B", "22", "", "", "B", "Y", "", ""],
            ["B", "24", "", "", "B", "X", "", ""],
            ["B", "26", "", "", "B", "Y", "", ""],
            ["B", "28", "", "", "B", "X", "", ""],
        ]
        with (self.root / "stats.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows[:1] + rows[1:])

    def _write_anova_csv(self) -> None:
        rows = [["group", "val"]]
        for g, start in (("A", 1), ("B", 4), ("C", 7)):
            for offset in range(3):
                rows.append([g, str(start + offset)])
        with (self.root / "anova.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)

    def test_stats_summary(self):
        res = analyze_stats("sample.csv", root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["method"], "summary")
        self.assertEqual(res.data["rows_used"], 6)
        self.assertIn("salary", res.data["numeric_columns"])
        self.assertIn("age", res.data["numeric_columns"])
        salary = res.data["columns"]["salary"]
        self.assertEqual(salary["count"], 5)
        self.assertEqual(salary["missing"], 1)
        self.assertEqual(salary["mean"], 5900.0)
        self.assertEqual(salary["median"], 6000.0)
        self.assertIn("se", salary)
        self.assertIn("cv_pct", salary)
        self.assertIn("excess_kurtosis", salary)

    def test_stats_t_test_unpaired_and_paired(self):
        self._write_stats_csv()
        res = analyze_stats("stats.csv", method="t_test", x_column="group", y_column="value", root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["test"], "welch_t_test")
        self.assertFalse(res.data["paired"])
        self.assertEqual(res.data["rows_used"], 10)
        self.assertEqual(res.data["groups"][0]["group"], "A")
        self.assertEqual(res.data["groups"][0]["mean"], 14.0)
        self.assertEqual(res.data["groups"][1]["mean"], 24.0)
        self.assertEqual(res.data["mean_diff"], -10.0)
        self.assertEqual(res.data["t_stat"], -5.0)
        self.assertEqual(res.data["df"], 8.0)
        self.assertAlmostEqual(res.data["p_value"], 0.001053, places=6)
        self.assertAlmostEqual(res.data["cohens_d"], -3.1623, places=3)
        self.assertTrue(res.data["significant"])

        paired = analyze_stats(
            "stats.csv", method="t_test", x_column="px", y_column="py", paired=True, root=self.root
        )
        self.assertTrue(paired.ok, paired.error)
        self.assertEqual(paired.data["test"], "paired_t_test")
        self.assertEqual(paired.data["rows_used"], 5)
        self.assertEqual(paired.data["mean_diff"], 1.6)
        self.assertAlmostEqual(paired.data["t_stat"], 6.532, places=3)
        self.assertEqual(paired.data["df"], 4)
        self.assertAlmostEqual(paired.data["p_value"], 0.002838, places=6)
        self.assertTrue(paired.data["significant"])

        res = analyze_stats("sample.csv", method="t_test", x_column="dept", y_column="salary", root=self.root)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "invalid_arguments")
        self.assertIn("anova", res.error)

    def test_stats_anova(self):
        self._write_anova_csv()
        res = analyze_stats("anova.csv", method="anova", x_column="group", y_column="val", root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["test"], "one_way_anova")
        self.assertEqual(res.data["rows_used"], 9)
        self.assertEqual(res.data["groups_total"], 3)
        self.assertEqual(res.data["f_stat"], 27.0)
        self.assertEqual(res.data["df_between"], 2)
        self.assertEqual(res.data["df_within"], 6)
        self.assertEqual(res.data["eta_squared"], 0.9)
        self.assertLess(res.data["p_value"], 0.01)
        self.assertTrue(res.data["significant"])

        with (self.root / "anova_bad.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([["group", "val"], ["A", "1"], ["B", "2"], ["B", "3"]])
        bad = analyze_stats("anova_bad.csv", method="anova", x_column="group", y_column="val", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_data")

        no_group = analyze_stats("anova.csv", method="anova", y_column="val", root=self.root)
        self.assertFalse(no_group.ok)
        self.assertEqual(no_group.error_type, "invalid_arguments")

    def test_stats_correlation_and_regression(self):
        self._write_stats_csv()
        res = analyze_stats("stats.csv", method="correlation", x_column="x", y_column="y", root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["rows_used"], 5)
        self.assertAlmostEqual(res.data["pearson"]["r"], 0.8, places=4)
        self.assertAlmostEqual(res.data["pearson"]["p_value"], 0.104088, places=6)
        self.assertFalse(res.data["pearson"]["significant"])
        self.assertAlmostEqual(res.data["spearman"]["rho"], 0.8, places=4)
        self.assertAlmostEqual(res.data["spearman"]["p_value"], 0.104088, places=6)

        all_pairs = analyze_stats("stats.csv", method="correlation", root=self.root)
        self.assertTrue(all_pairs.ok, all_pairs.error)
        self.assertEqual(all_pairs.data["pairs_total"], 10)
        self.assertEqual(len(all_pairs.data["correlations"]), 10)
        first = all_pairs.data["correlations"][0]
        self.assertEqual(set(first), {"column_a", "column_b", "pearson", "spearman", "rows_used"})

        one_only = analyze_stats("stats.csv", method="correlation", x_column="x", root=self.root)
        self.assertFalse(one_only.ok)
        self.assertEqual(one_only.error_type, "invalid_arguments")

        same = analyze_stats("stats.csv", method="regression", x_column="x", y_column="x", root=self.root)
        self.assertFalse(same.ok)
        self.assertEqual(same.error_type, "invalid_arguments")

        reg = analyze_stats("stats.csv", method="regression", x_column="x", y_column="y", root=self.root)
        self.assertTrue(reg.ok, reg.error)
        self.assertEqual(reg.data["rows_used"], 5)
        self.assertEqual(reg.data["slope"], 0.8)
        self.assertEqual(reg.data["intercept"], 0.6)
        self.assertEqual(reg.data["r"], 0.8)
        self.assertEqual(reg.data["r_squared"], 0.64)
        self.assertAlmostEqual(reg.data["std_error"], 1.0954, places=4)
        self.assertAlmostEqual(reg.data["slope_std_error"], 0.3464, places=4)
        self.assertAlmostEqual(reg.data["t_stat"], 2.3094, places=4)
        self.assertAlmostEqual(reg.data["p_value"], 0.104088, places=6)
        self.assertFalse(reg.data["significant"])
        self.assertEqual(reg.data["equation"], "y = 0.8000 * x + 0.6000")

        (self.root / "const.csv").write_text("x,y\n1,1\n1,2\n1,3\n", encoding="utf-8")
        const_x = analyze_stats("const.csv", method="regression", x_column="x", y_column="y", root=self.root)
        self.assertFalse(const_x.ok)
        self.assertEqual(const_x.error_type, "invalid_data")

        (self.root / "const_y.csv").write_text("x,y\n1,5\n2,5\n3,5\n", encoding="utf-8")
        const_y = analyze_stats("const_y.csv", method="regression", x_column="x", y_column="y", root=self.root)
        self.assertFalse(const_y.ok)
        self.assertEqual(const_y.error_type, "invalid_data")

        (self.root / "short.csv").write_text("x,y\n1,2\n2,4\n", encoding="utf-8")
        short = analyze_stats("short.csv", method="regression", x_column="x", y_column="y", root=self.root)
        self.assertFalse(short.ok)
        self.assertEqual(short.error_type, "invalid_data")

    def test_stats_chi_square_and_normality(self):
        rows = [["cat1", "cat2"]]
        rows += [["A", "X"]] * 10 + [["A", "Y"]] * 20 + [["B", "X"]] * 30 + [["B", "Y"]] * 40
        with (self.root / "chi.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
        res = analyze_stats("chi.csv", method="chi_square", x_column="cat1", y_column="cat2", root=self.root)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["rows_used"], 100)
        self.assertEqual(res.data["contingency_shape"], [2, 2])
        self.assertEqual(res.data["table_preview"]["observed"], [[10, 20], [30, 40]])
        self.assertEqual(res.data["table_preview"]["rows"], ["A", "B"])
        self.assertEqual(res.data["table_preview"]["columns"], ["X", "Y"])
        self.assertAlmostEqual(res.data["chi2_stat"], 0.7937, places=4)
        self.assertEqual(res.data["df"], 1)
        self.assertAlmostEqual(res.data["p_value"], 0.372998, places=6)
        self.assertAlmostEqual(res.data["cramers_v"], 0.0891, places=4)
        self.assertEqual(res.data["min_expected"], 12.0)
        self.assertEqual(res.data["cells_expected_lt5"], 0)
        self.assertIsNone(res.data["warning"])
        self.assertFalse(res.data["significant"])

        bad = analyze_stats("sample.csv", method="chi_square", x_column="country", y_column="dept", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_data")

        no_y = analyze_stats("chi.csv", method="chi_square", x_column="cat1", root=self.root)
        self.assertFalse(no_y.ok)
        self.assertEqual(no_y.error_type, "invalid_arguments")

        self._write_stats_csv()
        norm = analyze_stats("stats.csv", method="normality", x_column="value", root=self.root)
        self.assertTrue(norm.ok, norm.error)
        self.assertEqual(norm.data["test"], "jarque_bera")
        self.assertEqual(norm.data["column"], "value")
        self.assertEqual(norm.data["rows_used"], 10)
        self.assertAlmostEqual(norm.data["skewness"], 0.0, places=4)
        self.assertAlmostEqual(norm.data["jb_stat"], 0.6245, places=4)
        self.assertAlmostEqual(norm.data["p_value"], 0.731803, places=6)
        self.assertTrue(norm.data["is_normal"])
        self.assertFalse(norm.data["significant"])

        (self.root / "skew.csv").write_text(
            "val\n" + "".join("1\n" for _ in range(12)) + "100\n", encoding="utf-8"
        )
        skew = analyze_stats("skew.csv", method="normality", y_column="val", root=self.root)
        self.assertTrue(skew.ok, skew.error)
        self.assertLess(skew.data["p_value"], 0.05)
        self.assertFalse(skew.data["is_normal"])
        self.assertTrue(skew.data["significant"])

        no_col = analyze_stats("stats.csv", method="normality", root=self.root)
        self.assertFalse(no_col.ok)
        self.assertEqual(no_col.error_type, "invalid_arguments")

        (self.root / "small.csv").write_text("val\n1\n2\n3\n", encoding="utf-8")
        small = analyze_stats("small.csv", method="normality", x_column="val", root=self.root)
        self.assertFalse(small.ok)
        self.assertEqual(small.error_type, "invalid_data")

        (self.root / "flat.csv").write_text("val\n" + "5\n" * 10, encoding="utf-8")
        flat = analyze_stats("flat.csv", method="normality", x_column="val", root=self.root)
        self.assertFalse(flat.ok)
        self.assertEqual(flat.error_type, "invalid_data")

    def test_stats_validation_and_sandbox(self):
        bad = analyze_stats("sample.csv", method="magic", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")
        self.assertIn("anova", bad.error)

        for alpha in (0, 1, -0.5, "abc"):
            res = analyze_stats("sample.csv", method="summary", alpha=alpha, root=self.root)
            self.assertFalse(res.ok)
            self.assertEqual(res.error_type, "invalid_arguments")

        missing = analyze_stats("tidak_ada.csv", root=self.root)
        self.assertFalse(missing.ok)
        self.assertEqual(missing.error_type, "not_found")

        outside = analyze_stats("../luar.csv", root=self.root)
        self.assertFalse(outside.ok)
        self.assertEqual(outside.error_type, "path_outside_sandbox")

        (self.root / "empty.csv").write_text("val\n", encoding="utf-8")
        empty = analyze_stats("empty.csv", root=self.root)
        self.assertFalse(empty.ok)
        self.assertEqual(empty.error_type, "empty_data")

        (self.root / "note.txt").write_text("bukan data", encoding="utf-8")
        unsupported = analyze_stats("note.txt", root=self.root)
        self.assertFalse(unsupported.ok)
        self.assertEqual(unsupported.error_type, "unsupported_format")

        missing_col = analyze_stats("sample.csv", method="anova", y_column="salary", root=self.root)
        self.assertFalse(missing_col.ok)
        self.assertEqual(missing_col.error_type, "invalid_arguments")


    def test_analyze_pipeline_charts_export_compare(self):
        path = self.root / "pipeline.xlsx"
        data = pd.DataFrame({
            "region": ["JKT", "JKT", "JKT", "BDG", "BDG"],
            "revenue": [100, 120, 100, 50, 60],
            "orders": [2, 3, 2, 1, 1],
        })
        target = pd.DataFrame({
            "region": ["JKT", "BDG"],
            "target_revenue": [400, 200],
            "target_orders": [8, 4],
        })
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            data.to_excel(writer, sheet_name="Data", index=False)
            target.to_excel(writer, sheet_name="Target", index=False)

        res = analyze_pipeline(
            "pipeline.xlsx",
            sheet="Data",
            group_by="region",
            value_column="revenue",
            x_column="revenue",
            y_column="orders",
            chart_types="bar",
            export_path="exports/rekap.csv",
            compare_sheet="Target",
            compare_key="region",
            root=self.root,
        )
        self.assertTrue(res.ok, res.error)
        out = res.data
        self.assertEqual(out["rows"], 5)
        self.assertEqual(out["quality"]["duplicate_rows"], 1)
        self.assertEqual(out["groups"]["region"]["rows"][0]["group"], "JKT")
        self.assertEqual(out["groups"]["region"]["rows"][0]["value"], 320.0)
        self.assertEqual(out["groups"]["region"]["rows"][0]["n"], 3)
        self.assertIn("region", out["stats"]["anova"][0]["x_column"])
        self.assertIn("correlation", out["stats"])
        self.assertEqual(len(out["charts"]), 1)
        self.assertTrue((self.root / out["charts"][0]).is_file())
        self.assertTrue((self.root / "exports" / "rekap.csv").is_file())
        compare = {row["key"]: row for row in out["compare"]["rows"]}
        self.assertEqual(compare["JKT"]["target_revenue_pct"], 80.0)
        self.assertEqual(compare["JKT"]["target_orders_pct"], 37.5)
        self.assertEqual(compare["BDG"]["target_orders_pct"], 50.0)

    def test_analyze_pipeline_validation(self):
        bad = analyze_pipeline("sample.csv", agg="magic", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")
        bad = analyze_pipeline("sample.csv", group_by="tidak_ada", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")
        bad = analyze_pipeline("sample.csv", export_path="exports/a.csv", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")
        bad = analyze_pipeline("sample.csv", group_by="dept", chart_types="donut", root=self.root)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error_type, "invalid_arguments")
        missing = analyze_pipeline("tidak_ada.csv", root=self.root)
        self.assertFalse(missing.ok)
        self.assertEqual(missing.error_type, "not_found")

    def test_format_metric_units(self):
        self.assertEqual(_format_metric(11911623300, "revenue"), "Rp 11,91 miliar")
        self.assertEqual(_format_metric(8169613160, "target_revenue"), "Rp 8,17 miliar")
        self.assertEqual(_format_metric(596000000, "target_revenue"), "Rp 596 juta")
        self.assertEqual(_format_metric(-6169517, "profit"), "Rp -6,17 juta")
        self.assertEqual(_format_metric(2077, "target_orders"), "2.077")
        self.assertEqual(_format_metric(5.56, "rating"), "5,56")
        self.assertEqual(_format_metric(None, "revenue"), None)

if __name__ == "__main__":
    unittest.main()
