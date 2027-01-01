"use client";

import { BarChart3, Brain, RefreshCw, Upload } from "lucide-react";
import Markdown from "../Markdown";
import { ErrorBanner, FriendlyError, Notice, SectionCard, StatCard } from "../ui";
import { artifactUrl, BTN_PRIMARY, BTN_SECONDARY, INPUT, LABEL, formatDate, formatNumber } from "@/lib/api";
import ConfusionMatrixTable from "./ConfusionMatrixTable";
import { TASK_LABELS, metricLabel, modelCvValue, num, taskLabel } from "./helpers";
import type { DataLabController } from "./useDataLab";

export default function AutoMlTab({ ctrl }: { ctrl: DataLabController }) {
  const { applyHealthFixes, applyingFixes, detail, evalError, evalFile, evalResult, evalRunning, ml, mlAlgos, mlCI, mlClassOrder, mlCvMean, mlCvStd, mlError, mlErrorObj, mlFolds, mlForecast, mlHighlights, mlHorizon, mlPrimaryKey, mlRec, mlRecError, mlRecLoading, mlRepeats, mlResult, mlRunning, mlStrategy, mlTarget, mlTask, mlTaskTouchedRef, mlTestSize, mlTestValue, mlTimeColumn, mlUseAi, mlUsesTime, mlWarnings, runAutoml, runEvaluateAdditional, setEvalError, setEvalFile, setEvalResult, setMlAlgos, setMlClassOrder, setMlError, setMlErrorObj, setMlFolds, setMlHorizon, setMlRepeats, setMlStrategy, setMlTarget, setMlTask, setMlTestSize, setMlTimeColumn, setMlUseAi } = ctrl;
  if (!detail) return null;
  return (
            <div className="space-y-4">
              <Notice>
                Tip: olah data dulu di tab <strong>Olah Data</strong> (analisis pola → pilih perbaikan → pratinjau) supaya Auto-ML memakai data yang lebih bersih.
              </Notice>
              <SectionCard
                title="Auto-ML"
                subtitle="Validasi ilmiah: CV/stratified/temporal dengan test set terkunci, jenis masalah eksplisit, diagnostik statistik, dan confidence interval"
              >
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <div>
                    <label className={LABEL} htmlFor="ml-target">Kolom target</label>
                    <select
                      id="ml-target"
                      value={mlTarget}
                      onChange={(e) => {
                        setMlTarget(e.target.value);
                        mlTaskTouchedRef.current = false;
                        setMlTask("");
                      }}
                      className={INPUT}
                    >
                      {detail.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                    </select>
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-task">Jenis masalah (eksplisit)</label>
                    <select
                      id="ml-task"
                      value={mlTask || "auto"}
                      onChange={(e) => {
                        mlTaskTouchedRef.current = true;
                        setMlTask(e.target.value);
                      }}
                      className={INPUT}
                    >
                      <option value="auto">Otomatis (pakai rekomendasi)</option>
                      {Object.entries(TASK_LABELS).map(([value, label]) => (
                        <option key={value} value={value}>{label}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-strategy">Strategi validasi</label>
                    <select
                      id="ml-strategy"
                      value={mlForecast ? "temporal" : mlStrategy}
                      onChange={(e) => setMlStrategy(e.target.value)}
                      disabled={mlForecast}
                      className={INPUT}
                    >
                      <option value="cv">Cross-validation (default)</option>
                      <option value="holdout">Holdout train/validasi/test</option>
                      <option value="temporal">Temporal rolling-origin</option>
                    </select>
                  </div>
                  <div>
                    <label className={LABEL} htmlFor="ml-test">Proporsi data uji</label>
                    <input
                      id="ml-test" type="number" min={0.05} max={0.5} step={0.05} value={mlTestSize}
                      onChange={(e) => setMlTestSize(Number(e.target.value) || 0.2)} className={INPUT}
                    />
                  </div>
                  {mlStrategy !== "holdout" && (
                    <div>
                      <label className={LABEL} htmlFor="ml-folds">Jumlah fold CV</label>
                      <input
                        id="ml-folds" type="number" min={2} max={20} step={1} value={mlFolds}
                        onChange={(e) => setMlFolds(Number(e.target.value) || 5)} className={INPUT}
                      />
                    </div>
                  )}
                  {mlStrategy !== "holdout" && !mlForecast && (
                    <div>
                      <label className={LABEL} htmlFor="ml-repeats">Repeat CV</label>
                      <input
                        id="ml-repeats" type="number" min={1} max={10} step={1} value={mlRepeats}
                        onChange={(e) => setMlRepeats(Number(e.target.value) || 1)} className={INPUT}
                      />
                    </div>
                  )}
                  {mlUsesTime && (
                    <div>
                      <label className={LABEL} htmlFor="ml-time">Kolom waktu</label>
                      <select
                        id="ml-time"
                        value={mlTimeColumn}
                        onChange={(e) => setMlTimeColumn(e.target.value)}
                        className={INPUT}
                      >
                        <option value="">Otomatis deteksi</option>
                        {detail.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select>
                    </div>
                  )}
                  {mlUsesTime && (
                    <div>
                      <label className={LABEL} htmlFor="ml-horizon">
                        {mlForecast ? "Horizon peramalan (langkah)" : "Horizon / purge gap (langkah)"}
                      </label>
                      <input
                        id="ml-horizon" type="number" min={1} max={100} step={1} value={mlHorizon}
                        onChange={(e) => setMlHorizon(Number(e.target.value) || 1)} className={INPUT}
                      />
                    </div>
                  )}
                  {mlTask === "ordinal_classification" && (
                    <div>
                      <label className={LABEL} htmlFor="ml-order">Urutan kelas (opsional)</label>
                      <input
                        id="ml-order" value={mlClassOrder} onChange={(e) => setMlClassOrder(e.target.value)}
                        placeholder="mis. rendah,sedang,tinggi (kosong = urut alami)" className={INPUT}
                      />
                    </div>
                  )}
                  <div>
                    <label className={LABEL} htmlFor="ml-algos">Algoritma (opsional)</label>
                    <input
                      id="ml-algos" value={mlAlgos} onChange={(e) => setMlAlgos(e.target.value)}
                      placeholder="pisahkan koma, kosongkan = default" className={INPUT}
                    />
                  </div>
                </div>
                {mlRecLoading && <p className="mt-3 text-xs text-slate-500">Menyusun rekomendasi jenis masalah...</p>}
                {mlRecError && <p className="mt-3 text-xs text-amber-300">{mlRecError}</p>}
                {mlRec && !mlRecLoading && (
                  <div className="mt-3 rounded-xl border border-cyan-500/20 bg-cyan-500/[0.06] p-3 text-xs leading-relaxed text-slate-300">
                    <p>
                      <span className="font-semibold text-cyan-200">
                        Rekomendasi sistem: {mlRec.recommended_label || taskLabel(mlRec.recommended)}
                      </span>
                      {" — "}{mlRec.reason}
                    </p>
                    {mlRec.alternatives && mlRec.alternatives.length > 0 && (
                      <p className="mt-1 text-slate-400">
                        Alternatif yang dapat dipilih manual:{" "}
                        {mlRec.alternatives.map((a) => `${a.label} (${a.reason})`).join(" · ")}
                      </p>
                    )}
                  </div>
                )}
                {mlForecast && (
                  <p className="mt-2 text-xs text-slate-500">
                    Peramalan time series selalu memakai rolling-origin temporal tanpa shuffle; purge gap mengikuti horizon agar target masa depan tidak bocor ke data latih.
                  </p>
                )}
                {mlUsesTime && !mlForecast && (
                  <p className="mt-2 text-xs text-slate-500">
                    Regresi dengan validasi temporal memakai nilai horizon sebagai purge gap agar target masa depan tidak bocor ke data latih. Untuk meramalkan nilai masa depan, pilih jenis masalah Peramalan Time Series.
                  </p>
                )}
                <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
                  <label className="flex items-center gap-2 text-xs text-slate-300">
                    <input type="checkbox" checked={mlUseAi} onChange={(e) => setMlUseAi(e.target.checked)} className="h-4 w-4 accent-cyan-500" />
                    Gunakan AI (9Router) untuk memilih algoritma
                  </label>
                  <button type="button" onClick={() => void runAutoml()} disabled={mlRunning} className={BTN_PRIMARY}>
                    {mlRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <Brain className="h-4 w-4" aria-hidden />}
                    {mlRunning ? "Melatih model..." : "Latih Model"}
                  </button>
                </div>
                {mlError && (
                  <div className="mt-3">
                    <FriendlyError
                      error={mlErrorObj ?? mlError}
                      onClose={() => {
                        setMlError("");
                        setMlErrorObj(null);
                      }}
                      onAutoFix={(fixes) =>
                        void applyHealthFixes(fixes.map((f) => `${f.issue_id}:${f.fix_id}`))
                      }
                      fixing={applyingFixes}
                    />
                  </div>
                )}
              </SectionCard>

              {mlResult && (
                <>
                  <SectionCard
                    title="Hasil Auto-ML"
                    subtitle={`Target: ${mlResult.target} · ${mlResult.task_label || taskLabel(mlResult.task)}${ml?.created_at ? ` · ${formatDate(ml.created_at)}` : ""}`}
                  >
                    {(() => {
                      const info = ml?.reproducibility || mlResult.reproducibility;
                      if (!info) return null;
                      if (info.legacy) {
                        return (
                          <div className="mb-4">
                            <Notice>
                              {info.note || "Run Auto-ML ini adalah run lama tanpa manifest reproduksibilitas."} Latih ulang model untuk membuat manifest yang dapat diverifikasi dan di-replay.
                            </Notice>
                          </div>
                        );
                      }
                      return (
                        <div className="mb-4">
                          <Notice>
                            Manifest reproduksibilitas <strong>#{info.manifest_id}</strong> tersimpan
                            {info.manifest_sha256 ? ` (sha256 ${info.manifest_sha256.slice(0, 16)}…)` : ""}.
                            Buka tab <strong>Lineage &amp; Versi</strong> untuk memeriksa integritas artefak dan menjalankan replay metrik.
                          </Notice>
                        </div>
                      );
                    })()}
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                      <StatCard label="Model terbaik" value={<span className="text-base">{mlResult.best_model}</span>} />
                      <StatCard
                        label="CV (mean ± std)"
                        value={mlCvMean != null ? `${formatNumber(mlCvMean)}${mlCvStd != null ? ` ± ${formatNumber(mlCvStd)}` : ""}` : "-"}
                        hint={`${metricLabel(mlPrimaryKey)} · ${mlResult.validation?.strategy || mlResult.cv?.strategy || "CV"}`}
                      />
                      <StatCard
                        label={`Test ${metricLabel(mlPrimaryKey)}`}
                        value={mlTestValue != null ? formatNumber(mlTestValue) : "-"}
                        hint={mlCI && mlCI.lower != null && mlCI.upper != null
                          ? `CI ${Math.round((mlResult.uncertainty?.confidence_level || 0.95) * 100)}%: [${formatNumber(mlCI.lower)}, ${formatNumber(mlCI.upper)}]`
                          : "tanpa interval"}
                      />
                      {mlResult.task === "classification" && (
                        <>
                          <StatCard label="Akurasi" value={formatNumber(mlResult.best_metrics.accuracy)} />
                          <StatCard label="Presisi / Recall" value={`${formatNumber(mlResult.best_metrics.precision_macro, 3)} / ${formatNumber(mlResult.best_metrics.recall_macro, 3)}`} />
                        </>
                      )}
                      {mlResult.task === "ordinal_classification" && (
                        <>
                          <StatCard label="Akurasi" value={formatNumber(mlResult.best_metrics.accuracy)} />
                          <StatCard label="MAE ordinal" value={formatNumber(mlResult.best_metrics.mae)} />
                        </>
                      )}
                      {mlResult.task === "count_prediction" && (
                        <>
                          <StatCard label="MAE" value={formatNumber(mlResult.best_metrics.mae)} />
                          <StatCard label="R²" value={formatNumber(mlResult.best_metrics.r2)} />
                        </>
                      )}
                      {mlResult.task === "time_series_forecast" && (
                        <>
                          <StatCard label="R²" value={formatNumber(mlResult.best_metrics.r2)} />
                          <StatCard label="MAPE" value={mlResult.best_metrics.mape_pct != null ? `${formatNumber(mlResult.best_metrics.mape_pct, 2)}%` : "-"} />
                        </>
                      )}
                      {mlResult.task === "regression" && (
                        <>
                          <StatCard label="MAE" value={formatNumber(mlResult.best_metrics.mae)} />
                          <StatCard label="RMSE" value={formatNumber(mlResult.best_metrics.rmse)} />
                        </>
                      )}
                    </div>
                    <p className="mt-3 text-xs text-slate-500">
                      {mlResult.n_rows} baris valid · {mlResult.n_train} non-test / {mlResult.n_test} uji · {mlResult.n_features} fitur
                      {mlResult.validation && (
                        <>
                          {" "}· {mlResult.validation.strategy}
                          {mlResult.validation.cv_folds_used ? ` (${mlResult.validation.cv_folds_used} fold × ${mlResult.validation.cv_repeats || 1} repeat)` : ""}
                          {" "}· metrik seleksi {metricLabel(mlPrimaryKey)} · test terkunci
                        </>
                      )}
                    </p>
                    {mlResult.validation?.selection && (
                      <p className="mt-1 text-xs text-cyan-300/80">{mlResult.validation.selection}</p>
                    )}
                    {mlResult.model_card && (
                      <div className="mt-4 rounded-2xl border border-white/[0.07] bg-black/25 p-4">
                        <h4 className="mb-2 text-sm font-semibold tracking-tight text-slate-50">Model card</h4>
                        <Markdown content={mlResult.model_card.narrative} compact />
                        {mlResult.model_card.limitations?.length > 0 && (
                          <ul className="mt-2 space-y-1 text-xs text-slate-400">
                            {mlResult.model_card.limitations.map((l, i) => <li key={i}>• {l}</li>)}
                          </ul>
                        )}
                        <p className="mt-2 text-[11px] text-slate-500">
                          Reprodusibilitas: random_state {mlResult.model_card.reproducibility?.random_state}, test_size {mlResult.model_card.reproducibility?.test_size}
                          {mlResult.model_card.reproducibility?.validation_strategy
                            ? `, ${mlResult.model_card.reproducibility.validation_strategy} (${mlResult.model_card.reproducibility.cv_folds} fold × ${mlResult.model_card.reproducibility.cv_repeats} repeat)`
                            : ""}
                        </p>
                      </div>
                    )}
                    {mlResult.notes?.length > 0 && (
                      <div className="mt-3 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3.5 text-xs leading-relaxed text-slate-400">
                        <p className="mb-1 font-semibold text-slate-300">Catatan proses</p>
                        <ul className="space-y-1">{mlResult.notes.map((n, i) => <li key={i}>• {n}</li>)}</ul>
                      </div>
                    )}
                  </SectionCard>

                  <div className="grid gap-4 lg:grid-cols-2">
                    <SectionCard title="Perbandingan model" subtitle="Peringkat berdasarkan CV; test final hanya untuk model terpilih">
                      <div className="overflow-x-auto">
                        <table className="w-full min-w-[420px] text-left text-xs">
                          <thead className="text-slate-400">
                            <tr className="border-b border-slate-800">
                              <th className="py-2 pr-3 font-medium">Model</th>
                              <th className="py-2 pr-3 font-medium">CV {metricLabel(mlPrimaryKey)} (mean ± std)</th>
                              <th className="py-2 pr-3 font-medium">Test final</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(mlResult.models).map(([name, metrics]) => {
                              const cv = modelCvValue(metrics, mlPrimaryKey);
                              const testValue = num(metrics.test?.metrics?.[mlPrimaryKey]);
                              return (
                                <tr key={name} className={`border-b border-slate-800/60 ${name === mlResult.best_model ? "text-cyan-200" : "text-slate-300"}`}>
                                  <td className="py-2 pr-3 font-medium">{name}</td>
                                  <td className="py-2 pr-3">
                                    {cv.mean != null ? `${formatNumber(cv.mean)}${cv.std != null ? ` ± ${formatNumber(cv.std)}` : ""}` : "-"}
                                  </td>
                                  <td className="py-2 pr-3">{testValue != null ? formatNumber(testValue) : "-"}</td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </SectionCard>

                    <SectionCard title="Feature importance">
                      {mlResult.feature_importance?.length > 0 ? (
                        <div className="space-y-2">
                          {mlResult.feature_importance.slice(0, 10).map((f) => {
                            const max = Math.max(...mlResult.feature_importance.map((x) => Number(x.importance) || 0), 0.0001);
                            const pct = Math.max(2, Math.round((Number(f.importance) / max) * 100));
                            return (
                              <div key={f.feature}>
                                <div className="flex justify-between text-xs text-slate-300">
                                  <span className="truncate pr-2">{f.feature}</span>
                                  <span className="font-mono text-slate-400">{formatNumber(f.importance)}</span>
                                </div>
                                <div className="mt-1 h-1.5 rounded-full bg-slate-800">
                                  <div className="h-1.5 rounded-full bg-cyan-500" style={{ width: `${pct}%` }} />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="text-xs text-slate-500">Feature importance tidak tersedia untuk model ini.</p>
                      )}
                    </SectionCard>
                  </div>

                  <SectionCard
                    title="Diagnostik statistik & ketidakpastian"
                    subtitle="Distribusi, outlier, multikolinearitas, asumsi residual, kalibrasi, dan interval kepercayaan"
                  >
                    {mlWarnings.length > 0 ? (
                      <ul className="space-y-1.5 text-xs text-amber-200">
                        {mlWarnings.map((w, i) => <li key={i} className="flex gap-2"><span aria-hidden>•</span><span>{w}</span></li>)}
                      </ul>
                    ) : (
                      <p className="text-xs text-slate-500">Tidak ada peringatan diagnostik utama yang dilaporkan.</p>
                    )}
                    {mlHighlights.length > 0 && (
                      <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                        {mlHighlights.map((item) => (
                          <div key={item.label} className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                            <p className="text-[11px] uppercase tracking-wide text-slate-500">{item.label}</p>
                            <p className="mt-0.5 text-xs text-slate-200">{item.value}</p>
                          </div>
                        ))}
                      </div>
                    )}
                    {(mlResult.diagnostics?.model?.per_class?.length || 0) > 0 && (
                      <div className="mt-4 overflow-x-auto">
                        <p className="mb-2 text-xs font-semibold text-slate-300">Metrik per kelas (data uji)</p>
                        <table className="w-full min-w-[380px] text-left text-xs">
                          <thead className="text-slate-400">
                            <tr className="border-b border-slate-800">
                              <th className="py-2 pr-3 font-medium">Kelas</th>
                              <th className="py-2 pr-3 font-medium">Presisi</th>
                              <th className="py-2 pr-3 font-medium">Recall</th>
                              <th className="py-2 pr-3 font-medium">F1</th>
                              <th className="py-2 font-medium">Support</th>
                            </tr>
                          </thead>
                          <tbody>
                            {(mlResult.diagnostics?.model?.per_class || []).slice(0, 20).map((row) => (
                              <tr key={row.class} className="border-b border-slate-800/60 text-slate-300">
                                <td className="py-2 pr-3 font-medium text-slate-100">{row.class}</td>
                                <td className="py-2 pr-3">{formatNumber(row.precision)}</td>
                                <td className="py-2 pr-3">{formatNumber(row.recall)}</td>
                                <td className="py-2 pr-3">{formatNumber(row.f1)}</td>
                                <td className="py-2">{formatNumber(row.support)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    {mlResult.diagnostics?.model?.confusion_matrix?.labels?.length ? (
                      <div className="mt-4">
                        <p className="mb-2 text-xs font-semibold text-slate-300">Confusion matrix (data uji)</p>
                        <ConfusionMatrixTable
                          labels={mlResult.diagnostics.model.confusion_matrix.labels}
                          matrix={mlResult.diagnostics.model.confusion_matrix.matrix}
                        />
                      </div>
                    ) : null}
                    {mlResult.uncertainty?.note && (
                      <p className="mt-3 text-[11px] text-slate-500">{mlResult.uncertainty.note}</p>
                    )}
                  </SectionCard>

                  {mlResult.charts?.length > 0 && (
                    <SectionCard title="Grafik hasil model & diagnostik">
                      <div className="grid gap-4 sm:grid-cols-2">
                        {mlResult.charts.map((chart, i) => (
                          <figure key={`${chart.path}-${i}`} className="overflow-hidden rounded-xl border border-slate-800 bg-white">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={artifactUrl(chart.path)} alt={chart.title} className="w-full object-contain" />
                            <figcaption className="border-t border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                              <span className="font-semibold text-slate-800">{chart.title}.</span> {chart.caption}
                            </figcaption>
                          </figure>
                        ))}
                      </div>
                    </SectionCard>
                  )}

                  <SectionCard
                    title="Evaluasi Data Tambahan"
                    subtitle="Uji model terbaik pada data baru berlabel tanpa melatih ulang; tampilkan akurasi, recall, F1, confusion matrix, dan metrik lain"
                  >
                    <div className="grid gap-3 sm:grid-cols-[1fr_auto] sm:items-end">
                      <div>
                        <label className={LABEL} htmlFor="ml-eval-file">
                          File data tambahan (wajib memuat kolom target <span className="text-slate-200">{mlResult.target}</span>)
                        </label>
                        <div className="flex flex-wrap items-center gap-2">
                          <label className={`${BTN_SECONDARY} cursor-pointer`}>
                            <Upload className="h-4 w-4" aria-hidden /> Pilih File
                            <input
                              id="ml-eval-file"
                              type="file"
                              accept=".csv,.tsv,.txt,.xlsx,.xlsm"
                              className="hidden"
                              onChange={(e) => {
                                setEvalFile(e.target.files?.[0] || null);
                                setEvalError("");
                                setEvalResult(null);
                              }}
                            />
                          </label>
                          <span className="truncate text-xs text-slate-400">{evalFile ? evalFile.name : "Belum ada file dipilih"}</span>
                        </div>
                        <p className="mt-2 text-[11px] text-slate-500">
                          Model: {mlResult.best_model} · {mlResult.task_label || taskLabel(mlResult.task)} · target {mlResult.target}. Kolom fitur harus sama dengan data latih; kolom tambahan diabaikan.
                        </p>
                      </div>
                      <button type="button" onClick={() => void runEvaluateAdditional()} disabled={evalRunning || !evalFile} className={BTN_PRIMARY}>
                        {evalRunning ? <RefreshCw className="h-4 w-4 animate-spin" aria-hidden /> : <BarChart3 className="h-4 w-4" aria-hidden />}
                        {evalRunning ? "Mengevaluasi..." : "Evaluasi Data Tambahan"}
                      </button>
                    </div>
                    {evalError && <div className="mt-3"><ErrorBanner message={evalError} onClose={() => setEvalError("")} /></div>}
                    {evalResult && (
                      <div className="mt-4 space-y-4">
                        <p className="text-xs text-slate-400">
                          {evalResult.n_rows_evaluated} baris dievaluasi dari {evalResult.n_rows_uploaded} baris diunggah
                          {evalResult.n_rows_dropped > 0 ? ` (${evalResult.n_rows_dropped} baris tanpa target valid/awal histori tidak dihitung)` : ""}
                          {" "}· model {evalResult.model} · {evalResult.task_label || taskLabel(evalResult.task)}
                        </p>
                        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                          {(evalResult.task === "classification" || evalResult.task === "ordinal_classification") && (
                            <StatCard label="Akurasi" value={formatNumber(evalResult.metrics.accuracy)} />
                          )}
                          {evalResult.task === "classification" && (
                            <>
                              <StatCard label="Recall (macro)" value={formatNumber(evalResult.metrics.recall_macro)} />
                              <StatCard label="Presisi (macro)" value={formatNumber(evalResult.metrics.precision_macro)} />
                              <StatCard label="F1-macro" value={formatNumber(evalResult.metrics.f1_macro)} />
                              <StatCard label="F1-weighted" value={formatNumber(evalResult.metrics.f1_weighted)} />
                            </>
                          )}
                          {evalResult.task === "ordinal_classification" && (
                            <>
                              <StatCard label="QWK" value={formatNumber(evalResult.metrics.qwk)} />
                              <StatCard label="MAE ordinal" value={formatNumber(evalResult.metrics.mae)} />
                              <StatCard label="Adjacent accuracy" value={formatNumber(evalResult.adjacent_accuracy)} />
                            </>
                          )}
                          {(evalResult.task === "regression" || evalResult.task === "time_series_forecast") && (
                            <>
                              <StatCard label="R²" value={formatNumber(evalResult.metrics.r2)} />
                              <StatCard label="RMSE" value={formatNumber(evalResult.metrics.rmse)} />
                              <StatCard label="MAE" value={formatNumber(evalResult.metrics.mae)} />
                              {evalResult.metrics.mape_pct != null && (
                                <StatCard label="MAPE" value={`${formatNumber(evalResult.metrics.mape_pct, 2)}%`} />
                              )}
                            </>
                          )}
                          {evalResult.task === "count_prediction" && (
                            <>
                              <StatCard label="RMSE" value={formatNumber(evalResult.metrics.rmse)} />
                              <StatCard label="MAE" value={formatNumber(evalResult.metrics.mae)} />
                              <StatCard label="R²" value={formatNumber(evalResult.metrics.r2)} />
                              <StatCard label="Poisson deviance" value={formatNumber(evalResult.metrics.poisson_deviance)} />
                            </>
                          )}
                        </div>
                        {evalResult.confusion_matrix?.labels?.length ? (
                          <div>
                            <p className="mb-2 text-xs font-semibold text-slate-300">Confusion matrix (data tambahan)</p>
                            <ConfusionMatrixTable
                              labels={evalResult.confusion_matrix.labels}
                              matrix={evalResult.confusion_matrix.matrix}
                            />
                          </div>
                        ) : null}
                        {(evalResult.per_class?.length || 0) > 0 && (
                          <div className="overflow-x-auto">
                            <p className="mb-2 text-xs font-semibold text-slate-300">Metrik per kelas (data tambahan)</p>
                            <table className="w-full min-w-[380px] text-left text-xs">
                              <thead className="text-slate-400">
                                <tr className="border-b border-slate-800">
                                  <th className="py-2 pr-3 font-medium">Kelas</th>
                                  <th className="py-2 pr-3 font-medium">Presisi</th>
                                  <th className="py-2 pr-3 font-medium">Recall</th>
                                  <th className="py-2 pr-3 font-medium">F1</th>
                                  <th className="py-2 font-medium">Support</th>
                                </tr>
                              </thead>
                              <tbody>
                                {(evalResult.per_class || []).slice(0, 20).map((row) => (
                                  <tr key={row.class} className="border-b border-slate-800/60 text-slate-300">
                                    <td className="py-2 pr-3 font-medium text-slate-100">{row.class}</td>
                                    <td className="py-2 pr-3">{formatNumber(row.precision)}</td>
                                    <td className="py-2 pr-3">{formatNumber(row.recall)}</td>
                                    <td className="py-2 pr-3">{formatNumber(row.f1)}</td>
                                    <td className="py-2">{formatNumber(row.support)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                        {evalResult.warnings && evalResult.warnings.length > 0 && (
                          <ul className="space-y-1 text-xs text-amber-200">
                            {evalResult.warnings.map((w, i) => <li key={i}>• {w}</li>)}
                          </ul>
                        )}
                        {evalResult.notes && evalResult.notes.length > 0 && (
                          <ul className="space-y-1 text-xs text-slate-400">
                            {evalResult.notes.map((n, i) => <li key={i}>• {n}</li>)}
                          </ul>
                        )}
                      </div>
                    )}
                  </SectionCard>
                </>
              )}
            </div>
  );
}
