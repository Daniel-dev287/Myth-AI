import { BarChart3, Brain, Code2, Eye, FileText, FlaskConical, GitBranch } from "lucide-react";

import { formatNumber, type MLModelResult, type MLResult } from "@/lib/api";

export const SUBTABS = [
  { id: "ringkasan", label: "Ringkasan", Icon: Eye },
  { id: "grafik", label: "Grafik", Icon: BarChart3 },
  { id: "automl", label: "Auto-ML", Icon: Brain },
  { id: "refinery", label: "Olah Data", Icon: FlaskConical },
  { id: "lineage", label: "Lineage & Versi", Icon: GitBranch },
  { id: "sandbox", label: "Sandbox", Icon: Code2 },
  { id: "laporan", label: "Laporan", Icon: FileText },
] as const;

export const DEFAULT_CODE = `# Dataset tersedia sebagai variabel df (pandas DataFrame).
print("Bentuk data:", df.shape)
print("Kolom:", list(df.columns))
print()
print(df.describe(include="all").T.head(10))
`;

export function suggestTarget(columns: string[]): string {
  const hints = ["target", "label", "kelas", "class", "churn", "puas", "kepuasan", "rating", "harga", "total", "jumlah", "penjualan", "nilai"];
  const lower = columns.map((c) => c.toLowerCase());
  for (const hint of hints) {
    const idx = lower.findIndex((c) => c === hint || c.includes(hint));
    if (idx >= 0) return columns[idx];
  }
  return columns[columns.length - 1] || "";
}

export function round(value: number, digits = 2): string {
  return value.toLocaleString("id-ID", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export const TASK_LABELS: Record<string, string> = {
  classification: "Klasifikasi",
  regression: "Regresi",
  ordinal_classification: "Klasifikasi Ordinal",
  count_prediction: "Prediksi Jumlah (Count)",
  time_series_forecast: "Peramalan Time Series",
};

export const METRIC_LABELS: Record<string, string> = {
  accuracy: "Akurasi", f1_macro: "F1-macro", f1_weighted: "F1-weighted",
  precision_macro: "Presisi-macro", recall_macro: "Recall-macro",
  r2: "R²", rmse: "RMSE", mae: "MAE", mape_pct: "MAPE (%)",
  qwk: "QWK", poisson_deviance: "Poisson deviance",
};

export function taskLabel(task?: string): string {
  if (!task) return "-";
  return TASK_LABELS[task] || task;
}

export function metricLabel(key?: string): string {
  if (!key) return "Metrik";
  return METRIC_LABELS[key] || key;
}

export function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function primaryMetricForTask(task?: string): string {
  if (task === "classification") return "f1_macro";
  if (task === "ordinal_classification") return "qwk";
  if (task === "count_prediction" || task === "time_series_forecast") return "rmse";
  return "r2";
}

export function modelCvValue(metrics: MLModelResult, key: string): { mean: number | null; std: number | null } {
  const cvMean = metrics.cv?.mean?.[key];
  const cvStd = metrics.cv?.std?.[key];
  return {
    mean: num(cvMean) ?? num(metrics[key]),
    std: num(cvStd),
  };
}

export function diagnosticHighlights(ml: MLResult): { label: string; value: string }[] {
  const out: { label: string; value: string }[] = [];
  const data = ml.diagnostics?.data;
  const model = ml.diagnostics?.model;
  if (data?.missing_pct != null) out.push({ label: "Sel kosong", value: `${formatNumber(data.missing_pct, 2)}%` });
  if (data?.duplicate_rows != null) out.push({ label: "Baris duplikat", value: formatNumber(data.duplicate_rows) });
  const vif = data?.multicollinearity?.vif || [];
  if (vif.length) {
    const top = vif.slice(0, 3).map((v) => `${v.feature} (${formatNumber(v.vif, 2)})`).join(", ");
    out.push({ label: "VIF tertinggi", value: top });
  }
  if (data?.multicollinearity?.condition_number != null) {
    out.push({ label: "Condition number", value: formatNumber(data.multicollinearity.condition_number, 2) });
  }
  if (data?.outliers?.length) {
    const top = data.outliers.slice(0, 3).map((o) => `${o.feature} (${o.count})`).join(", ");
    out.push({ label: "Outlier IQR", value: top });
  }
  const assumptions = model?.assumptions;
  const normality = assumptions?.normality_residuals as { jarque_bera_p?: number | null; status?: string } | undefined;
  if (normality) {
    out.push({
      label: "Normalitas residual",
      value: `${normality.status || "-"}${normality.jarque_bera_p != null ? ` (p=${formatNumber(normality.jarque_bera_p, 4)})` : ""}`,
    });
  }
  const bp = assumptions?.homoscedasticity_breusch_pagan as { p_value?: number | null; status?: string } | undefined;
  if (bp) {
    out.push({
      label: "Heteroskedastisitas (BP)",
      value: `${bp.status || "-"}${bp.p_value != null ? ` (p=${formatNumber(bp.p_value, 4)})` : ""}`,
    });
  }
  const dw = assumptions?.independence_durbin_watson as { stat?: number | null; status?: string } | undefined;
  if (dw) out.push({ label: "Durbin-Watson", value: `${formatNumber(dw.stat, 3)} (${dw.status || "-"})` });
  const ac = model?.residual_autocorrelation;
  if (ac) {
    out.push({
      label: "Autokorelasi residual",
      value: `${ac.status || "-"}${ac.ljung_box_p != null ? ` (Ljung-Box p=${formatNumber(ac.ljung_box_p, 4)})` : ""}`,
    });
  }
  if (model?.adjacent_accuracy != null) {
    out.push({ label: "Adjacent accuracy", value: formatNumber(model.adjacent_accuracy) });
  }
  if (model?.probabilities?.mean_max_confidence != null) {
    out.push({ label: "Rata-rata keyakinan probabilitas", value: formatNumber(model.probabilities.mean_max_confidence) });
  }
  const pi = ml.uncertainty?.prediction_interval;
  if (pi && pi.residual_lower != null && pi.residual_upper != null) {
    out.push({
      label: `Interval prediksi ${Math.round((pi.confidence_level || 0.95) * 100)}%`,
      value: `prediksi ${formatNumber(pi.residual_lower)} s.d. ${formatNumber(pi.residual_upper)}`,
    });
  }
  return out;
}
