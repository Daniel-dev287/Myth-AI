"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  api, postJson,
  type AnalysisPreview, type ChartItem, type DataAnalysisReport, type DatasetDetail, type DatasetItem,
  type HealthFixResult, type LatestML, type LatestRefinery, type MLEvaluationResult, type MLRecommendation,
  type MLResult, type RefineryResult, type ReportItem, type SandboxOutput, type Verification,
} from "@/lib/api";
import {
  DEFAULT_CODE, SUBTABS, diagnosticHighlights, modelCvValue, num, primaryMetricForTask, suggestTarget,
} from "./helpers";
import { buildDraft } from "./reportDraft";
import type { SubTab } from "./types";

export function useDataLab() {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [subtab, setSubtab] = useState<SubTab>("ringkasan");
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [loadingDataset, setLoadingDataset] = useState(false);

  const [charts, setCharts] = useState<ChartItem[]>([]);
  const [loadingCharts, setLoadingCharts] = useState(false);
  const [chartsError, setChartsError] = useState("");
  const chartsForRef = useRef("");

  const [ml, setMl] = useState<LatestML | null>(null);
  const [mlTarget, setMlTarget] = useState("");
  const [mlTask, setMlTask] = useState("");
  const [mlStrategy, setMlStrategy] = useState("cv");
  const [mlFolds, setMlFolds] = useState(5);
  const [mlRepeats, setMlRepeats] = useState(1);
  const [mlTimeColumn, setMlTimeColumn] = useState("");
  const [mlHorizon, setMlHorizon] = useState(1);
  const [mlClassOrder, setMlClassOrder] = useState("");
  const [mlRec, setMlRec] = useState<MLRecommendation | null>(null);
  const [mlRecLoading, setMlRecLoading] = useState(false);
  const [mlRecError, setMlRecError] = useState("");
  const mlTaskTouchedRef = useRef(false);
  const [mlTestSize, setMlTestSize] = useState(0.2);
  const [mlUseAi, setMlUseAi] = useState(false);
  const [mlAlgos, setMlAlgos] = useState("");
  const [mlRunning, setMlRunning] = useState(false);
  const [mlError, setMlError] = useState("");
  const [mlErrorObj, setMlErrorObj] = useState<Error | null>(null);
  const [analysis, setAnalysis] = useState<DataAnalysisReport | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState("");
  const [selectedFixes, setSelectedFixes] = useState<Set<string>>(new Set());
  const [applyingFixes, setApplyingFixes] = useState(false);
  const [fixNotice, setFixNotice] = useState("");
  const [preview, setPreview] = useState<AnalysisPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [evalFile, setEvalFile] = useState<File | null>(null);
  const [evalRunning, setEvalRunning] = useState(false);
  const [evalResult, setEvalResult] = useState<MLEvaluationResult | null>(null);
  const [evalError, setEvalError] = useState("");

  const [refinery, setRefinery] = useState<LatestRefinery | null>(null);
  const [refTarget, setRefTarget] = useState("");
  const [refUseAi, setRefUseAi] = useState(false);
  const [refRunning, setRefRunning] = useState(false);
  const [refError, setRefError] = useState("");

  const [code, setCode] = useState(DEFAULT_CODE);
  const [sandboxRunning, setSandboxRunning] = useState(false);
  const [sandboxOut, setSandboxOut] = useState<SandboxOutput | null>(null);
  const [sandboxError, setSandboxError] = useState("");

  const [reports, setReports] = useState<ReportItem[]>([]);
  const [reportTitle, setReportTitle] = useState("");
  const [reportMd, setReportMd] = useState("");
  const [reportView, setReportView] = useState<"tulis" | "pratinjau">("tulis");
  const [reportRunning, setReportRunning] = useState(false);
  const [reportError, setReportError] = useState("");
  const [reportCheck, setReportCheck] = useState<Verification | null>(null);
  const [reportCheckLoading, setReportCheckLoading] = useState(false);
  const [reportCheckError, setReportCheckError] = useState("");
  const [createdReport, setCreatedReport] = useState<ReportItem | null>(null);
  const [lineageRefresh, setLineageRefresh] = useState(0);

  useEffect(() => {
    const sub = new URLSearchParams(window.location.search).get("sub") as SubTab | null;
    if (sub && SUBTABS.some((t) => t.id === sub)) setSubtab(sub);
  }, []);

  const changeSubtab = (next: SubTab) => {
    setSubtab(next);
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("tab", "datalab");
      url.searchParams.set("sub", next);
      window.history.replaceState(null, "", url.toString());
    } catch {
      // history tidak tersedia
    }
  };

  const loadDatasets = useCallback(async (preferId?: string) => {
    try {
      const res = await api<{ datasets: DatasetItem[] }>("/datasets");
      setDatasets(res.datasets);
      setSelectedId((prev) => {
        if (preferId) return preferId;
        if (prev && res.datasets.some((d) => d.id === prev)) return prev;
        return res.datasets[0]?.id || "";
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal memuat daftar dataset");
    }
  }, []);

  useEffect(() => {
    void loadDatasets();
  }, [loadDatasets]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      setMl(null);
      setRefinery(null);
      setReports([]);
      setCharts([]);
      return;
    }
    let cancelled = false;
    chartsForRef.current = "";
    setLoadingDataset(true);
    setError("");
    setDetail(null);
    setCharts([]);
    setChartsError("");
    setMl(null);
    setMlRec(null);
    setMlRecError("");
    setMlTask("");
    setMlTimeColumn("");
    setMlStrategy("cv");
    setMlFolds(5);
    setMlRepeats(1);
    setMlHorizon(1);
    setMlClassOrder("");
    mlTaskTouchedRef.current = false;
    setRefinery(null);
    setReports([]);
    setRefTarget("");
    setCreatedReport(null);
    setReportMd("");
    setSandboxOut(null);
    setSandboxError("");
    setMlError("");
    setEvalFile(null);
    setEvalResult(null);
    setEvalError("");
    setRefError("");
    setReportError("");
    setReportCheck(null);
    setReportCheckError("");
    setReportCheckLoading(false);
    (async () => {
      try {
        const [d, m, r, rep] = await Promise.all([
          api<DatasetDetail>(`/datasets/${selectedId}`),
          api<LatestML>(`/datasets/${selectedId}/automl/latest`),
          api<LatestRefinery>(`/datasets/${selectedId}/refinery/latest`),
          api<{ reports: ReportItem[] }>(`/datasets/${selectedId}/reports`),
        ]);
        if (cancelled) return;
        setDetail(d);
        setMl(m.result ? m : null);
        setRefinery(r.result ? r : null);
        setReports(rep.reports);
        setMlTarget((prev) => (d.columns.includes(prev) && prev ? prev : suggestTarget(d.columns)));
        setReportTitle((prev) => prev || `Laporan Analisis Data - ${d.name}`);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : "Gagal memuat detail dataset");
      } finally {
        if (!cancelled) setLoadingDataset(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const refreshDatasetDetail = useCallback(async () => {
    if (!selectedId) return;
    try {
      const d = await api<DatasetDetail>(`/datasets/${selectedId}`);
      setDetail(d);
      setLineageRefresh((n) => n + 1);
    } catch {
      // detail akan dimuat ulang saat dataset dipilih kembali
    }
  }, [selectedId]);

  const loadAnalysis = useCallback(async () => {
    if (!selectedId) return;
    setAnalysisLoading(true);
    setAnalysisError("");
    try {
      const a = await api<DataAnalysisReport>(`/datasets/${selectedId}/analysis`);
      setAnalysis(a);
      setPreview(null);
      setPreviewError("");
      const defaults = new Set<string>();
      for (const issue of a.issues) {
        if (issue.fixes.length > 0) defaults.add(`${issue.id}:${issue.fixes[0].id}`);
      }
      setSelectedFixes(defaults);
      if (a.suggested_target) setRefTarget((prev) => prev || a.suggested_target || "");
    } catch (e) {
      setAnalysis(null);
      setAnalysisError(e instanceof Error ? e.message : "Gagal memuat analisis dataset");
    } finally {
      setAnalysisLoading(false);
    }
  }, [selectedId]);

  useEffect(() => {
    if (!selectedId) {
      setAnalysis(null);
      setPreview(null);
      setSelectedFixes(new Set());
      setFixNotice("");
      return;
    }
    void loadAnalysis();
  }, [selectedId, loadAnalysis]);

  const toggleFix = useCallback((key: string) => {
    setSelectedFixes((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }, []);

  const selectedFixesList = useCallback(
    () =>
      Array.from(selectedFixes)
        .map((key) => {
          const [issue_id, fix_id] = key.split(":");
          return issue_id && fix_id ? { issue_id, fix_id } : null;
        })
        .filter((f): f is { issue_id: string; fix_id: string } => f !== null),
    [selectedFixes],
  );

  // Jalur cepat: terapkan perbaikan dari error ramah (mis. tombol di Auto-ML).
  const applyHealthFixes = useCallback(async (keys: string[]) => {
    if (!selectedId || keys.length === 0) return;
    setApplyingFixes(true);
    setAnalysisError("");
    setFixNotice("");
    try {
      const fixes = keys
        .map((key) => {
          const [issue_id, fix_id] = key.split(":");
          return issue_id && fix_id ? { issue_id, fix_id } : null;
        })
        .filter((f): f is { issue_id: string; fix_id: string } => f !== null);
      const res = await postJson<HealthFixResult>(`/datasets/${selectedId}/health/fix`, { fixes });
      setFixNotice(res.summary);
      await refreshDatasetDetail();
      await loadAnalysis();
      const suggestedTime = res.remaining_report.suggested_time_column;
      if (suggestedTime) {
        setMlTimeColumn((prev) => (prev && prev !== suggestedTime ? prev : suggestedTime));
      }
    } catch (e) {
      setAnalysisError(e instanceof Error ? e.message : "Gagal menerapkan perbaikan data");
    } finally {
      setApplyingFixes(false);
    }
  }, [selectedId, refreshDatasetDetail, loadAnalysis]);

  // Langkah 2 Olah Data: pratinjau before/after tanpa menyimpan apa pun.
  const runPreview = useCallback(async () => {
    if (!selectedId) return;
    const fixes = selectedFixesList();
    if (fixes.length === 0) {
      setPreviewError("Pilih minimal satu perbaikan dulu.");
      return;
    }
    setPreviewLoading(true);
    setPreviewError("");
    setPreview(null);
    try {
      const res = await postJson<AnalysisPreview>(`/datasets/${selectedId}/analysis/preview`, { fixes });
      setPreview(res);
    } catch (e) {
      setPreviewError(e instanceof Error ? e.message : "Gagal membuat pratinjau");
    } finally {
      setPreviewLoading(false);
    }
  }, [selectedId, selectedFixesList]);

  const onUpload = async (file: File | null | undefined) => {
    if (!file) return;
    setError("");
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await api<DatasetDetail>("/datasets", { method: "POST", body: fd });
      await loadDatasets(res.id);
      changeSubtab("ringkasan");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal mengunggah dataset");
    } finally {
      setUploading(false);
    }
  };

  const removeDataset = async () => {
    if (!selectedId) return;
    if (!window.confirm("Hapus dataset ini beserta file unggahannya?")) return;
    try {
      await api(`/datasets/${selectedId}`, { method: "DELETE" });
      setSelectedId("");
      await loadDatasets();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal menghapus dataset");
    }
  };

  const generateCharts = useCallback(async (id: string) => {
    if (!id) return;
    setLoadingCharts(true);
    setChartsError("");
    try {
      const res = await postJson<{ charts: ChartItem[]; theme: string }>(`/datasets/${id}/charts`, {});
      setCharts(res.charts);
    } catch (e) {
      setChartsError(e instanceof Error ? e.message : "Gagal membuat grafik");
    } finally {
      setLoadingCharts(false);
    }
  }, []);

  useEffect(() => {
    if (subtab !== "grafik" || !selectedId || chartsForRef.current === selectedId) return;
    chartsForRef.current = selectedId;
    void generateCharts(selectedId);
  }, [subtab, selectedId, generateCharts]);

  useEffect(() => {
    if (!selectedId || !mlTarget || !detail) {
      setMlRec(null);
      return;
    }
    let cancelled = false;
    setMlRecLoading(true);
    setMlRecError("");
    api<MLRecommendation>(`/datasets/${selectedId}/automl/recommendation?target=${encodeURIComponent(mlTarget)}`)
      .then((rec) => {
        if (cancelled) return;
        setMlRec(rec);
        if (!mlTaskTouchedRef.current) {
          setMlTask(rec.recommended);
          const firstTime = rec.time_columns?.[0];
          if (firstTime) {
            setMlTimeColumn((prev) => (prev && detail.columns.includes(prev) ? prev : firstTime));
          }
        }
      })
      .catch((e) => {
        if (!cancelled) {
          setMlRec(null);
          setMlRecError(e instanceof Error ? e.message : "Gagal memuat rekomendasi jenis masalah");
        }
      })
      .finally(() => {
        if (!cancelled) setMlRecLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, mlTarget, detail]);

  const runAutoml = async () => {
    if (!selectedId || !detail) return;
    if (!mlTarget) {
      setMlError("Pilih kolom target terlebih dahulu.");
      return;
    }
    setMlRunning(true);
    setMlError("");
    setMlErrorObj(null);
    setEvalResult(null);
    setEvalError("");
    try {
      const algorithms = mlAlgos.trim() ? mlAlgos.split(",").map((s) => s.trim()).filter(Boolean) : undefined;
      const classOrder = mlTask === "ordinal_classification" && mlClassOrder.trim()
        ? mlClassOrder.split(",").map((s) => s.trim()).filter(Boolean)
        : undefined;
      const usesTime = mlTask === "time_series_forecast" || mlStrategy.startsWith("temporal");
      const result = await postJson<MLResult>(`/datasets/${selectedId}/automl`, {
        target: mlTarget,
        task: mlTask || "auto",
        test_size: mlTestSize,
        random_state: 42,
        use_ai: mlUseAi,
        algorithms,
        validation_strategy: mlTask === "time_series_forecast" ? "temporal" : mlStrategy,
        cv_folds: mlFolds,
        cv_repeats: mlTask === "time_series_forecast" ? 1 : mlRepeats,
        time_column: usesTime ? (mlTimeColumn || undefined) : undefined,
        forecast_horizon: mlHorizon,
        class_order: classOrder,
      });
      setMl({ result, target: result.target, task: result.task, run_id: result.run_id_db, created_at: new Date().toISOString() });
      setLineageRefresh((n) => n + 1);
      if (chartsForRef.current === selectedId) chartsForRef.current = "";
    } catch (e) {
      const err = e instanceof Error ? e : new Error("Auto-ML gagal");
      setMlError(err.message);
      setMlErrorObj(err);
    } finally {
      setMlRunning(false);
    }
  };

  const runEvaluateAdditional = async () => {
    if (!selectedId || !evalFile) return;
    setEvalRunning(true);
    setEvalError("");
    try {
      const fd = new FormData();
      fd.append("file", evalFile);
      const result = await api<MLEvaluationResult>(`/datasets/${selectedId}/automl/evaluate`, { method: "POST", body: fd });
      setEvalResult(result);
      setLineageRefresh((n) => n + 1);
    } catch (e) {
      setEvalError(e instanceof Error ? e.message : "Evaluasi data tambahan gagal");
    } finally {
      setEvalRunning(false);
    }
  };

  const runRefinery = async () => {
    if (!selectedId) return;
    setRefRunning(true);
    setRefError("");
    try {
      const result = await postJson<RefineryResult>(`/datasets/${selectedId}/refinery`, {
        target: refTarget || undefined, use_ai: refUseAi,
        fixes: selectedFixesList(),
      });
      setRefinery({ result, target: result.target, run_id: result.run_id_db, created_at: new Date().toISOString() });
      setLineageRefresh((n) => n + 1);
      try {
        const d = await api<DatasetDetail>(`/datasets/${selectedId}`);
        setDetail(d);
      } catch {
        // profil lama tetap ditampilkan bila pemuatan ulang gagal
      }
      if (chartsForRef.current === selectedId) chartsForRef.current = "";
      void loadAnalysis();
    } catch (e) {
      setRefError(e instanceof Error ? e.message : "Olah Data gagal");
    } finally {
      setRefRunning(false);
    }
  };

  const runSandbox = async () => {
    if (!selectedId || !code.trim()) return;
    setSandboxRunning(true);
    setSandboxError("");
    try {
      const result = await postJson<SandboxOutput>(`/datasets/${selectedId}/sandbox`, { code });
      setSandboxOut(result);
      setLineageRefresh((n) => n + 1);
    } catch (e) {
      setSandboxError(e instanceof Error ? e.message : "Sandbox gagal dijalankan");
    } finally {
      setSandboxRunning(false);
    }
  };

  const fillDraft = () => {
    if (!detail) return;
    setReportMd(buildDraft(detail, ml?.result || null, refinery?.result || null));
    setReportError("");
    setCreatedReport(null);
  };

  const checkReportClaims = async () => {
    if (!selectedId || reportMd.trim().length < 10) return;
    setReportCheckLoading(true);
    setReportCheckError("");
    try {
      const res = await postJson<Verification>("/research/verify", { text: reportMd, dataset_id: selectedId });
      setReportCheck(res);
    } catch (e) {
      setReportCheckError(e instanceof Error ? e.message : "Verifikasi klaim laporan gagal");
      setReportCheck(null);
    } finally {
      setReportCheckLoading(false);
    }
  };

  const submitReport = async () => {
    if (!selectedId || !detail) return;
    if (reportMd.trim().length < 40) {
      setReportError("Isi laporan minimal 40 karakter. Gunakan tombol 'Isi draf otomatis' bila perlu.");
      return;
    }
    setReportRunning(true);
    setReportError("");
    try {
      const result = await postJson<ReportItem>(`/datasets/${selectedId}/reports`, {
        title: reportTitle.trim() || `Laporan Analisis Data - ${detail.name}`,
        markdown: reportMd,
      });
      setCreatedReport(result);
      setLineageRefresh((n) => n + 1);
      const rep = await api<{ reports: ReportItem[] }>(`/datasets/${selectedId}/reports`);
      setReports(rep.reports);
    } catch (e) {
      setReportError(e instanceof Error ? e.message : "Gagal membuat laporan");
    } finally {
      setReportRunning(false);
    }
  };

  const mlResult = ml?.result || null;
  const refResult = refinery?.result || null;
  const mlPrimaryKey = mlResult
    ? (mlResult.validation?.primary_metric || mlResult.cv?.primary_metric || primaryMetricForTask(mlResult.task))
    : "";
  const mlBestModelResult = mlResult ? mlResult.models[mlResult.best_model] : undefined;
  const mlCvMean = mlResult
    ? (num(mlResult.best_cv_metrics?.mean) ?? modelCvValue(mlBestModelResult || {}, mlPrimaryKey).mean)
    : null;
  const mlCvStd = mlResult
    ? (num(mlResult.best_cv_metrics?.std) ?? modelCvValue(mlBestModelResult || {}, mlPrimaryKey).std)
    : null;
  const mlTestValue = mlResult ? num(mlResult.best_metrics[mlPrimaryKey]) : null;
  const mlCI = mlResult
    ? (mlResult.uncertainty?.bootstrap?.metrics?.[mlPrimaryKey]
      ?? mlBestModelResult?.test?.confidence_interval?.[mlPrimaryKey])
    : undefined;
  const mlWarnings = mlResult
    ? Array.from(new Set([
      ...(mlResult.diagnostics?.data?.warnings || []),
      ...(mlResult.diagnostics?.model?.warnings || []),
    ]))
    : [];
  const mlHighlights = mlResult ? diagnosticHighlights(mlResult) : [];
  const mlUsesTime = mlTask === "time_series_forecast" || mlStrategy.startsWith("temporal");
  const mlForecast = mlTask === "time_series_forecast";

  return {
    datasets,
    setDatasets,
    selectedId,
    setSelectedId,
    detail,
    setDetail,
    subtab,
    setSubtab,
    error,
    setError,
    uploading,
    setUploading,
    loadingDataset,
    setLoadingDataset,
    charts,
    setCharts,
    loadingCharts,
    setLoadingCharts,
    chartsError,
    setChartsError,
    ml,
    setMl,
    mlTarget,
    setMlTarget,
    mlTask,
    setMlTask,
    mlStrategy,
    setMlStrategy,
    mlFolds,
    setMlFolds,
    mlRepeats,
    setMlRepeats,
    mlTimeColumn,
    setMlTimeColumn,
    mlHorizon,
    setMlHorizon,
    mlClassOrder,
    setMlClassOrder,
    mlRec,
    setMlRec,
    mlRecLoading,
    setMlRecLoading,
    mlRecError,
    setMlRecError,
    mlTestSize,
    setMlTestSize,
    mlUseAi,
    setMlUseAi,
    mlAlgos,
    setMlAlgos,
    mlRunning,
    setMlRunning,
    mlError,
    setMlError,
    mlErrorObj,
    setMlErrorObj,
    analysis,
    setAnalysis,
    analysisLoading,
    setAnalysisLoading,
    analysisError,
    setAnalysisError,
    selectedFixes,
    setSelectedFixes,
    applyingFixes,
    setApplyingFixes,
    fixNotice,
    setFixNotice,
    preview,
    setPreview,
    previewLoading,
    setPreviewLoading,
    previewError,
    setPreviewError,
    evalFile,
    setEvalFile,
    evalRunning,
    setEvalRunning,
    evalResult,
    setEvalResult,
    evalError,
    setEvalError,
    refinery,
    setRefinery,
    refTarget,
    setRefTarget,
    refUseAi,
    setRefUseAi,
    refRunning,
    setRefRunning,
    refError,
    setRefError,
    code,
    setCode,
    sandboxRunning,
    setSandboxRunning,
    sandboxOut,
    setSandboxOut,
    sandboxError,
    setSandboxError,
    reports,
    setReports,
    reportTitle,
    setReportTitle,
    reportMd,
    setReportMd,
    reportView,
    setReportView,
    reportRunning,
    setReportRunning,
    reportError,
    setReportError,
    reportCheck,
    setReportCheck,
    reportCheckLoading,
    setReportCheckLoading,
    reportCheckError,
    setReportCheckError,
    createdReport,
    setCreatedReport,
    lineageRefresh,
    setLineageRefresh,
    changeSubtab,
    loadDatasets,
    refreshDatasetDetail,
    loadAnalysis,
    toggleFix,
    selectedFixesList,
    applyHealthFixes,
    runPreview,
    onUpload,
    removeDataset,
    generateCharts,
    runAutoml,
    runEvaluateAdditional,
    runRefinery,
    runSandbox,
    fillDraft,
    checkReportClaims,
    submitReport,
    mlResult,
    refResult,
    mlPrimaryKey,
    mlBestModelResult,
    mlCvMean,
    mlCvStd,
    mlTestValue,
    mlCI,
    mlWarnings,
    mlHighlights,
    mlUsesTime,
    mlForecast,
    mlTaskTouchedRef,
  };
}

export type DataLabController = ReturnType<typeof useDataLab>;
