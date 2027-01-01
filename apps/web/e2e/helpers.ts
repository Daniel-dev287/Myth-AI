import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { expect, type APIRequestContext, type Page } from "@playwright/test";

export const BASE_URL = (process.env.BASE_URL || "http://127.0.0.1:3000").replace(/\/$/, "");
export const E2E_PREFIX = "e2e-myth-";

export function randomTestIp(): string {
  const octet = 20 + Math.floor(Math.random() * 200);
  return `198.51.100.${octet}`;
}

function parseEnvFile(path: string): Record<string, string> {
  const out: Record<string, string> = {};
  if (!existsSync(path)) return out;
  for (const rawLine of readFileSync(path, "utf8").split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || !line.includes("=")) continue;
    const idx = line.indexOf("=");
    const key = line.slice(0, idx).trim();
    let value = line.slice(idx + 1).trim();
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    }
    out[key] = value;
  }
  return out;
}

function findRootEnv(): string | null {
  let dir = process.cwd();
  for (let depth = 0; depth < 6; depth += 1) {
    const candidate = resolve(dir, ".env");
    if (existsSync(candidate)) return candidate;
    const parent = dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return null;
}

export function readPassword(): string {
  if (process.env.APP_PASSWORD) return process.env.APP_PASSWORD;
  const rootEnv = findRootEnv();
  const parsed = rootEnv ? parseEnvFile(rootEnv) : {};
  if (!parsed.APP_PASSWORD) {
    throw new Error("APP_PASSWORD tidak ditemukan di environment maupun .env root.");
  }
  return parsed.APP_PASSWORD;
}

export async function loginViaUI(page: Page): Promise<void> {
  await page.goto("/");
  await expect(page.locator("#admin-password")).toBeVisible();
  await page.locator("#admin-password").fill(readPassword());
  await page.getByRole("button", { name: "Masuk", exact: true }).click();
  await expect(page.locator('aside nav[aria-label="Navigasi utama"]')).toBeVisible();
}

export async function gotoTab(page: Page, label: string): Promise<void> {
  await page
    .locator('aside nav[aria-label="Navigasi utama"]')
    .getByRole("button", { name: label, exact: true })
    .click();
}

export async function gotoSettingsTab(page: Page): Promise<void> {
  await gotoTab(page, "Pengaturan");
  await expect(page.locator("#chart-theme")).toBeVisible();
}

export async function cleanupTestArtifacts(request: APIRequestContext, cleanupIp?: string): Promise<void> {
  const headers = { Origin: BASE_URL, "X-Forwarded-For": cleanupIp || randomTestIp() };
  const login = await request.post(`${BASE_URL}/api/auth/login`, {
    data: { password: readPassword() },
    headers,
  });
  if (!login.ok()) return;

  const datasetsRes = await request.get(`${BASE_URL}/api/datasets`, { headers });
  if (!datasetsRes.ok()) return;
  const datasets = ((await datasetsRes.json()) as { datasets?: Array<{ id: string; name: string }> }).datasets || [];
  const testIds = new Set(datasets.filter((d) => d.name.startsWith(E2E_PREFIX)).map((d) => d.id));

  const reportsRes = await request.get(`${BASE_URL}/api/reports`, { headers });
  if (reportsRes.ok()) {
    const reports = ((await reportsRes.json()) as { reports?: Array<{ id: number; title: string; dataset_id: string }> }).reports || [];
    for (const report of reports) {
      if (testIds.has(report.dataset_id) || report.title.startsWith(`E2E Laporan ${E2E_PREFIX}`)) {
        await request.delete(`${BASE_URL}/api/reports/${report.id}`, { headers });
      }
    }
  }

  for (const id of testIds) {
    await request.delete(`${BASE_URL}/api/datasets/${id}`, { headers });
  }
}
