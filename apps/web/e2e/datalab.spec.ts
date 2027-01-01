import { expect, test } from "@playwright/test";
import { BASE_URL, E2E_PREFIX, cleanupTestArtifacts, gotoTab, loginViaUI, randomTestIp } from "./helpers";

test.use({ extraHTTPHeaders: { "X-Forwarded-For": randomTestIp() } });

function buildCsv(): Buffer {
  const lines = ["tanggal,kelompok,fitur_1,fitur_2,skor_tambahan,nilai,konstan"];
  const start = Date.UTC(2024, 0, 1);
  for (let i = 0; i < 36; i += 1) {
    const date = new Date(start + i * 86_400_000).toISOString().slice(0, 10);
    const group = ["A", "B", "C"][i % 3];
    const f1 = ((i * 7) % 13) + 1.25;
    const f2 = ((i * 5) % 11) + 0.5;
    const score = i % 12 === 0 ? "" : (((i * 3) % 17) + 2).toFixed(1);
    const value = (2 * f1 + 0.8 * f2 + (i % 5) * 0.3 + (i % 2 ? 0.4 : -0.2)).toFixed(3);
    lines.push(`${date},${group},${f1},${f2},${score},${value},tetap`);
  }
  return Buffer.from(`${lines.join("\n")}\n`, "utf8");
}

test.afterEach(async ({ request }) => {
  await cleanupTestArtifacts(request);
});

test("alur inti Data Lab lewat browser: unggah, pratinjau, olah data, Auto-ML, laporan, lineage, hapus", async ({ page }) => {
  const runId = `${Date.now()}-${Math.floor(Math.random() * 10000)}`;
  const datasetName = `${E2E_PREFIX}${runId}.csv`;
  const reportTitle = `E2E Laporan ${E2E_PREFIX}${runId}`;

  await loginViaUI(page);
  await gotoTab(page, "Data Lab");
  await expect(page.locator("#dataset-select")).toBeVisible();

  // Unggah dataset uji.
  const uploadInput = page.locator('main input[type="file"][accept*=".csv"]').first();
  await uploadInput.setInputFiles({ name: datasetName, mimeType: "text/csv", buffer: buildCsv() });
  await expect(page.locator("#dataset-select option:checked")).toContainText(datasetName, { timeout: 30_000 });
  await expect(page.getByText("Ringkasan teks dataset (konteks LLM)")).toBeVisible();
  await expect(page.locator("main")).toContainText("36");

  // Olah Data: analisis -> pratinjau -> jalankan.
  const main = page.locator("main");
  await main.getByRole("button", { name: "Olah Data", exact: true }).click();
  await expect(page.getByText("Langkah 1 · Temukan Pola")).toBeVisible();
  await expect(page.getByText("Ada data kosong").first()).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Ada kolom yang nilainya sama terus").first()).toBeVisible();
  await expect(page.getByText("Perbaikan yang diterapkan")).toBeVisible();

  await page.getByRole("button", { name: "Pratinjau perubahan", exact: true }).click();
  await expect(page.getByText("Pratinjau perubahan (belum disimpan)")).toBeVisible();

  await page.getByRole("button", { name: "Jalankan Olah Data", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Hasil Olah Data" })).toBeVisible({ timeout: 90_000 });
  await page.getByRole("button", { name: /Lanjut ke Auto-ML/ }).click();

  // Auto-ML tanpa AI.
  await expect(page.locator("#ml-target")).toBeVisible();
  await page.locator("#ml-target").selectOption("nilai");
  await page.locator("#ml-task").selectOption("regression");
  await page.locator("#ml-folds").fill("3");
  await expect(page.getByLabel("Gunakan AI (9Router) untuk memilih algoritma")).not.toBeChecked();
  await page.getByRole("button", { name: "Latih Model", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Hasil Auto-ML" })).toBeVisible({ timeout: 120_000 });
  await expect(page.getByText("Model terbaik", { exact: true })).toBeVisible();
  await expect(page.getByText("Manifest reproduksibilitas").first()).toBeVisible();

  // Laporan: draf otomatis, verifikasi klaim, buat, unduh, hapus.
  await main.getByRole("button", { name: "Laporan", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Buat laporan ilmiah" })).toBeVisible();
  await page.getByRole("button", { name: "Isi draf otomatis", exact: true }).click();
  await expect(page.locator("#report-md")).not.toHaveValue("");
  const markdown = await page.locator("#report-md").inputValue();
  expect(markdown.length).toBeGreaterThan(40);
  await page.locator("#report-title").fill(reportTitle);

  await page.getByRole("button", { name: "Periksa Klaim & Sitasi", exact: true }).click();
  await expect(page.getByText("Pratinjau verifikasi klaim & sitasi")).toBeVisible({ timeout: 30_000 });

  await page.getByRole("button", { name: "Buat Laporan (DOCX + PDF)", exact: true }).click();
  const createdSection = page.locator("section").filter({ has: page.getByRole("heading", { name: "Laporan berhasil dibuat" }) });
  await expect(createdSection).toBeVisible({ timeout: 120_000 });
  await expect(createdSection).toContainText(reportTitle);

  for (const [label, format] of [["PDF", "pdf"], ["DOCX", "docx"], ["MD", "md"]] as const) {
    const href = await createdSection.getByRole("link", { name: label, exact: true }).getAttribute("href");
    expect(href).toContain(`/api/reports/`);
    expect(href).toContain(`fmt=${format}`);
    const download = await page.request.get(new URL(href as string, BASE_URL).toString());
    expect(download.ok()).toBeTruthy();
    const body = await download.body();
    expect(body.length).toBeGreaterThan(100);
    if (format === "pdf") expect(body.subarray(0, 4).toString("latin1")).toBe("%PDF");
    if (format === "docx") expect(body.subarray(0, 2).toString("latin1")).toBe("PK");
    if (format === "md") expect(body.toString("utf8")).toContain(reportTitle);
  }

  page.once("dialog", (dialog) => void dialog.accept());
  await createdSection.getByRole("button", { name: "Hapus laporan" }).click();
  await expect(createdSection).toHaveCount(0);

  // Lineage & versi.
  await main.getByRole("button", { name: "Lineage & Versi", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Versi dataset" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("heading", { name: "Manifest & uji reproduksibilitas" })).toBeVisible();
  await expect(page.getByText("Versi aktif", { exact: true }).first()).toBeVisible();
  await expect(page.getByRole("heading", { name: "Riwayat lineage" })).toBeVisible();

  // Bersihkan dataset uji lewat UI.
  page.once("dialog", (dialog) => void dialog.accept());
  await page.getByRole("button", { name: "Hapus", exact: true }).click();
  await expect(page.locator("#dataset-select option", { hasText: datasetName })).toHaveCount(0);
});
