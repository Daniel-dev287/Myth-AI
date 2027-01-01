import { expect, test } from "@playwright/test";
import { randomTestIp, readPassword } from "./helpers";

test.use({ extraHTTPHeaders: { "X-Forwarded-For": randomTestIp() } });

test("login menolak password salah, sesi bertahan setelah reload, dan logout mengakhiri sesi", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Masuk ke Myth AI" })).toBeVisible();

  await page.locator("#admin-password").fill("password-salah-e2e");
  await page.getByRole("button", { name: "Masuk", exact: true }).click();
  await expect(page.locator('form [role="alert"]')).toContainText("Password salah");

  await page.locator("#admin-password").fill(readPassword());
  await page.getByRole("button", { name: "Masuk", exact: true }).click();
  await expect(page.locator('aside nav[aria-label="Navigasi utama"]')).toBeVisible();

  const me = await page.evaluate(async () => {
    const res = await fetch("/api/auth/me", { cache: "no-store" });
    return (await res.json()) as { authenticated?: boolean };
  });
  expect(me.authenticated).toBe(true);

  await page.reload();
  await expect(page.locator('aside nav[aria-label="Navigasi utama"]')).toBeVisible();
  await expect(page.locator("#admin-password")).toHaveCount(0);

  const protectedStatus = await page.evaluate(async () => {
    const res = await fetch("/api/datasets", { cache: "no-store" });
    return res.status;
  });
  expect(protectedStatus).toBe(200);

  await page.getByRole("button", { name: "Keluar dari Myth AI" }).click();
  await expect(page.getByRole("heading", { name: "Masuk ke Myth AI" })).toBeVisible();

  const afterLogout = await page.evaluate(async () => {
    const res = await fetch("/api/datasets", { cache: "no-store" });
    return res.status;
  });
  expect(afterLogout).toBe(401);
});
