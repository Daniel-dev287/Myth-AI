import { expect, test, type APIRequestContext } from "@playwright/test";
import { BASE_URL, gotoSettingsTab, loginViaUI, randomTestIp, readPassword } from "./helpers";

test.use({ extraHTTPHeaders: { "X-Forwarded-For": randomTestIp() } });

type StoredSettings = { default_provider: string; default_model: string; chart_theme: string };
let initialSettings: StoredSettings | null = null;
const cleanupIp = randomTestIp();

async function fetchSettingsViaApi(request: APIRequestContext, ip: string): Promise<StoredSettings | null> {
  const headers = { Origin: BASE_URL, "X-Forwarded-For": ip };
  const login = await request.post(`${BASE_URL}/api/auth/login`, { data: { password: readPassword() }, headers });
  if (!login.ok()) return null;
  const res = await request.get(`${BASE_URL}/api/settings`, { headers });
  if (!res.ok()) return null;
  return ((await res.json()) as { settings?: StoredSettings }).settings || null;
}

test.afterEach(async ({ request }) => {
  if (!initialSettings) return;
  const ip = cleanupIp;
  const headers = { Origin: BASE_URL, "X-Forwarded-For": ip };
  const current = await fetchSettingsViaApi(request, ip);
  if (!current) return;
  for (const key of ["default_provider", "default_model", "chart_theme"] as const) {
    if (current[key] !== initialSettings[key]) {
      await request.put(`${BASE_URL}/api/settings`, { data: { key, value: initialSettings[key] }, headers });
    }
  }
  initialSettings = null;
});

test("Pengaturan menampilkan status engine, menyimpan preferensi, tetap berfungsi saat daftar model gagal, lalu memulihkan setelan awal", async ({ page }) => {
  await loginViaUI(page);
  const settingsRes = await page.request.get(`${BASE_URL}/api/settings`);
  expect(settingsRes.ok()).toBeTruthy();
  initialSettings = ((await settingsRes.json()) as { settings: StoredSettings }).settings;

  // Jawaban /models selalu deterministik agar tes tidak bergantung 9Router hidup.
  const storedProvider = initialSettings.default_provider || "9router";
  const fakeModels = [
    ...(initialSettings.default_model
      ? [{ provider: storedProvider, id: initialSettings.default_model, label: initialSettings.default_model }]
      : []),
    { provider: "9router", id: "e2e-dummy-model", label: "e2e-dummy-model" },
  ];
  let modelsMode: "ok" | "fail" = "ok";
  await page.route("**/api/models", async (route) => {
    if (modelsMode === "fail") {
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({ detail: "9Router tidak aktif (simulasi E2E)." }),
      });
      return;
    }
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ models: fakeModels }),
    });
  });

  await gotoSettingsTab(page);

  const statusSection = page.locator("section").filter({ has: page.getByRole("heading", { name: "Status engine" }) });
  await expect(statusSection).toContainText("Terhubung");

  const themeSelect = page.locator("#chart-theme");
  const providerSelect = page.locator("#default-provider");
  const modelSelect = page.locator("#default-model");
  const originalTheme = await themeSelect.inputValue();
  const originalProvider = await providerSelect.inputValue();
  const originalModel = await modelSelect.inputValue();
  const otherTheme = originalTheme === "dark" ? "light" : "dark";

  // Simulasikan 9Router mati: hanya endpoint /models yang gagal.
  modelsMode = "fail";
  await statusSection.getByRole("button", { name: /Muat ulang/ }).click();
  await expect(page.getByRole("status")).toContainText("Daftar model belum tersedia");
  await expect(statusSection).toContainText("Terhubung");
  await expect(themeSelect).toBeVisible();
  await expect(providerSelect).toHaveValue(originalProvider);
  await expect(modelSelect).toHaveValue(originalModel);

  // Preferensi tetap bisa diubah dan disimpan saat daftar model tidak tersedia.
  await themeSelect.selectOption(otherTheme);
  await page.getByRole("button", { name: "Simpan Pengaturan", exact: true }).click();
  await expect(page.getByText("Pengaturan berhasil disimpan.")).toBeVisible();
  await page.reload();
  await expect(page.locator("#chart-theme")).toHaveValue(otherTheme);
  await expect(page.locator("#default-provider")).toHaveValue(originalProvider);
  await expect(page.locator("#default-model")).toHaveValue(originalModel);
  await expect(page.getByRole("status")).toContainText("Daftar model belum tersedia");

  // Pulihkan setelan awal dan pastikan daftar model kembali normal.
  await page.locator("#chart-theme").selectOption(originalTheme);
  await page.getByRole("button", { name: "Simpan Pengaturan", exact: true }).click();
  await expect(page.getByText("Pengaturan berhasil disimpan.")).toBeVisible();
  modelsMode = "ok";
  await page.reload();
  await expect(page.locator("#chart-theme")).toHaveValue(originalTheme);
  await expect(page.locator("#default-provider")).toHaveValue(originalProvider);
  await expect(page.locator("#default-model")).toHaveValue(originalModel);
  await expect(page.getByRole("status")).toHaveCount(0);

  const restored = await fetchSettingsViaApi(page.request, cleanupIp);
  expect(restored?.chart_theme).toBe(initialSettings.chart_theme);
});
