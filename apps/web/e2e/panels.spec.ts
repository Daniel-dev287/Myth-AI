import { expect, test } from "@playwright/test";
import { gotoTab, loginViaUI, randomTestIp } from "./helpers";

test.use({ extraHTTPHeaders: { "X-Forwarded-For": randomTestIp() } });

test("tab Laporan, Second Brain, dan navigasi mobile ter-render", async ({ page }) => {
  await loginViaUI(page);

  await gotoTab(page, "Laporan");
  await expect(page.locator("#report-filter")).toBeVisible();
  await expect(page.getByRole("button", { name: /Muat ulang/ })).toBeVisible();

  await gotoTab(page, "Second Brain");
  await expect(page.getByRole("heading", { name: "Unggah jurnal" })).toBeVisible();
  await expect(page.locator("#journal-file")).toBeAttached();
  await expect(page.locator("#journal-query")).toBeVisible();
  await expect(page.getByRole("button", { name: "Cari Jurnal", exact: true })).toBeVisible();

  await page.setViewportSize({ width: 390, height: 844 });
  const mobileNav = page.getByRole("navigation", { name: "Navigasi utama mobile" });
  await expect(mobileNav).toBeVisible();
  await mobileNav.getByRole("button", { name: "Data Lab", exact: true }).click();
  await expect(page.locator("#dataset-select")).toBeVisible();
  await expect(page.locator("main label").filter({ hasText: "Unggah Dataset" })).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(page.locator('aside nav[aria-label="Navigasi utama"]')).toBeVisible();
});
