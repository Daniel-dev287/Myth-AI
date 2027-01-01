import type { DatasetDetail, MLResult, RefineryResult } from "@/lib/api";
import { metricLabel, modelCvValue, num, primaryMetricForTask, round, taskLabel } from "./helpers";

export function buildDraft(detail: DatasetDetail, ml: MLResult | null, refinery: RefineryResult | null): string {
  const profile = detail.profile;
  const lines: string[] = [];
  const numericCols = profile.types?.numeric || [];
  const categoricalCols = profile.types?.categorical || [];

  lines.push("## Ringkasan Eksekutif");
  lines.push("");
  lines.push(
    `Laporan ini merangkum analisis dataset **${detail.name}** yang terdiri dari ${detail.rows} baris dan ${detail.cols} kolom. ` +
    `Total sel kosong tercatat ${profile.total_nulls} (${profile.missing_pct}% dari seluruh sel) dan ditemukan ${profile.duplicate_rows} baris duplikat. ` +
    (numericCols.length ? `Dataset memiliki ${numericCols.length} kolom numerik dan ${categoricalCols.length} kolom kategorikal. ` : "") +
    (ml ? `Pemodelan Auto-ML terbaik menggunakan **${ml.best_model}** untuk target **${ml.target}** (${ml.task}). ` : "") +
    (refinery ? `Tahap Olah Data memilih target **${refinery.target}** dan menghasilkan ${refinery.importance.features?.length || 0} fitur yang dianalisis.` : ""),
  );
  lines.push("");

  lines.push("## Gambaran Data dan Kualitas Data");
  lines.push("");
  lines.push("| Kolom | Jenis | Null (%) | Nilai unik |");
  lines.push("| --- | --- | --- | --- |");
  for (const col of profile.columns.slice(0, 20)) {
    lines.push(`| ${col.name} | ${col.kind} | ${col.null_pct} | ${col.unique} |`);
  }
  lines.push("");
  if (profile.quality_issues?.length) {
    lines.push("Masalah kualitas data yang terdeteksi sistem:");
    lines.push("");
    for (const issue of profile.quality_issues) lines.push(`- ${issue}`);
  } else {
    lines.push("Tidak ada masalah kualitas data utama yang dilaporkan sistem.");
  }
  lines.push("");

  lines.push("## Temuan Utama");
  lines.push("");
  const findings: string[] = [];
  findings.push(`Dataset berisi ${detail.rows} baris dan ${detail.cols} kolom dengan proporsi sel kosong ${profile.missing_pct}%.`);
  findings.push(`Jumlah baris duplikat yang terdeteksi adalah ${profile.duplicate_rows}.`);
  const firstNum = numericCols[0];
  const stats = firstNum ? profile.numeric_describe?.[firstNum] : undefined;
  if (firstNum && stats && typeof stats.mean === "number") {
    const parts = [`rata-rata ${round(stats.mean)}`];
    if (typeof stats.min === "number") parts.push(`minimum ${round(stats.min)}`);
    if (typeof stats.max === "number") parts.push(`maksimum ${round(stats.max)}`);
    findings.push(`Kolom numerik **${firstNum}** memiliki ${parts.join(", ")}.`);
  }
  const topFeature = ml?.feature_importance?.[0];
  if (ml) {
    const primaryKey = ml.validation?.primary_metric || ml.cv?.primary_metric || primaryMetricForTask(ml.task);
    const testValue = num(ml.best_metrics[primaryKey]);
    const cvMean = num(ml.best_cv_metrics?.mean) ?? modelCvValue(ml.models[ml.best_model] || {}, primaryKey).mean;
    const cvStd = num(ml.best_cv_metrics?.std) ?? modelCvValue(ml.models[ml.best_model] || {}, primaryKey).std;
    const parts: string[] = [];
    if (cvMean != null) parts.push(`CV ${metricLabel(primaryKey)} ${round(cvMean, 3)}${cvStd != null ? ` ± ${round(cvStd, 3)}` : ""}`);
    if (testValue != null) parts.push(`test final ${metricLabel(primaryKey)} ${round(testValue, 3)}`);
    findings.push(
      `Model terbaik **${ml.best_model}** untuk memprediksi **${ml.target}** (${ml.task_label || taskLabel(ml.task)}) memperoleh ${parts.join(" dan ") || "metrik pada tabel model"}.`,
    );
    if (topFeature) findings.push(`Fitur paling berpengaruh dalam model adalah **${topFeature.feature}** dengan importance ${round(topFeature.importance, 3)}.`);
  }
  if (refinery) {
    findings.push(
      `Pembersihan Olah Data memakai ${refinery.cleaning.rows_original} baris awal, menghapus ${refinery.cleaning.duplicates_removed} duplikat, ` +
      `dan menyisakan ${refinery.cleaning.rows_after} baris untuk analisis fitur.`,
    );
    const tok = refinery.tokenization?.[0];
    if (tok && tok.top_tokens?.length) {
      findings.push(
        `Pada kolom teks **${tok.column}** terdapat ${tok.total_tokens} token dengan kosakata ${tok.vocab_size}; ` +
        `token tersering adalah "${tok.top_tokens[0].token}" (${tok.top_tokens[0].count} kemunculan).`,
      );
    }
    const refTop = refinery.importance?.features?.[0];
    if (refTop) findings.push(`Fitur paling penting pada Olah Data adalah **${refTop.feature}** dengan importance ${round(refTop.importance, 3)}.`);
  }
  for (const f of findings) lines.push(`- ${f}`);
  lines.push("");

  lines.push("## Analisis Mendalam");
  lines.push("");
  if (ml) {
    const primaryKey = ml.validation?.primary_metric || ml.cv?.primary_metric || primaryMetricForTask(ml.task);
    const strategy = ml.validation?.strategy || "split";
    const folds = ml.validation?.cv_folds_used;
    const repeats = ml.validation?.cv_repeats || 1;
    lines.push(
      `Auto-ML memakai ${ml.n_train} baris non-test dan ${ml.n_test} baris test terkunci dengan ${ml.n_features} fitur. ` +
      `Validasi: ${strategy}${folds ? ` (${folds} fold × ${repeats} repeat)` : ""}; model dipilih dari metrik CV ` +
      `${metricLabel(primaryKey)} dan test hanya dievaluasi sekali untuk model terpilih. ` +
      `Pemilihan algoritma dilakukan secara ${ml.algorithm_choice?.source === "ai" ? "oleh AI" : "deterministik oleh sistem"} dengan seed ${ml.validation?.random_state ?? 42}.`,
    );
    lines.push("");
    const ranking = Object.entries(ml.models || {}).slice(0, 6);
    if (ranking.length) {
      lines.push(`| Model | CV ${metricLabel(primaryKey)} (mean ± std) | Test final |`);
      lines.push("| --- | --- | --- |");
      for (const [name, metrics] of ranking) {
        const cv = modelCvValue(metrics, primaryKey);
        const testValue = num(metrics.test?.metrics?.[primaryKey]);
        const cvText = cv.mean != null
          ? `${round(cv.mean, 3)}${cv.std != null ? ` ± ${round(cv.std, 3)}` : ""}`
          : "-";
        lines.push(`| ${name} | ${cvText} | ${testValue != null ? round(testValue, 3) : "-"} |`);
      }
      lines.push("");
    }
    const ci = ml.uncertainty?.bootstrap?.metrics?.[primaryKey] ?? ml.models[ml.best_model]?.test?.confidence_interval?.[primaryKey];
    if (ci && ci.lower != null && ci.upper != null) {
      const level = Math.round((ml.uncertainty?.confidence_level || 0.95) * 100);
      lines.push(`Interval kepercayaan ${level}% bootstrap untuk ${metricLabel(primaryKey)}: [${round(ci.lower, 3)}, ${round(ci.upper, 3)}].`);
      lines.push("");
    }
    if (ml.model_card?.narrative) {
      lines.push(ml.model_card.narrative);
      lines.push("");
    }
  }
  if (refinery?.insight?.error) {
    lines.push("Catatan: insight naratif AI tidak dibuat pada Olah Data (" + refinery.insight.error + "), sehingga analisis ini memakai hasil komputasi deterministik.");
    lines.push("");
  }
  if (refinery?.insight?.content) {
    lines.push(refinery.insight.content);
    lines.push("");
  }
  if (!ml && !refinery) {
    lines.push("Belum ada hasil Auto-ML atau Olah Data yang tersimpan untuk dataset ini. Jalankan tab Auto-ML atau Olah Data terlebih dahulu agar laporan memuat temuan model dan fitur.");
    lines.push("");
  }

  lines.push("## Rekomendasi");
  lines.push("");
  if (profile.duplicate_rows > 0) lines.push("- Bersihkan baris duplikat sebelum analisis lanjutan agar tidak terjadi pengulangan bukti.");
  if (profile.total_nulls > 0) lines.push("- Tindak lanjuti nilai kosong pada kolom dengan null tertinggi menggunakan imputasi atau pengumpulan data ulang.");
  if (topFeature) lines.push(`- Validasi lebih lanjut variabel **${topFeature.feature}** dengan data baru sebelum dijadikan dasar keputusan; importance bukan bukti sebab-akibat.`);
  lines.push("- Lakukan validasi tambahan (misalnya validasi silang atau data periode berikutnya) sebelum model dipakai untuk keputusan operasional.");
  lines.push("- Cocokkan temuan dengan literatur jurnal relevan melalui panel Second Brain dan cantumkan sitasi pada laporan final.");
  lines.push("");

  lines.push("## Metodologi");
  lines.push("");
  lines.push(
    `Analisis dijalankan dengan tool deterministik Myth AI: profil data (${detail.rows} baris, ${detail.cols} kolom), ` +
    `Auto-ML dengan validasi ${ml?.validation?.strategy || "split"} dan proporsi data uji ${ml ? ml.test_size : 0.2}, ` +
    "Olah Data (pembersihan, tokenisasi/TF-IDF, feature importance), diagnostik statistik, " +
    "serta verifikasi angka terhadap bukti hasil tool. Nilai yang ditampilkan dihitung langsung dari dataset yang diunggah.",
  );
  return lines.join("\n");
}
