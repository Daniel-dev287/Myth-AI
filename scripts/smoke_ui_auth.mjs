#!/usr/bin/env node
// Smoke test UI terautentikasi memakai Chrome headless + CDP tanpa dependensi npm.
import { spawn } from "node:child_process";
import { access, mkdtemp, rm, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = join(fileURLToPath(import.meta.url), "..");
const repoRoot = resolve(scriptDir, "..");
const BASE_URL = (process.env.BASE_URL || "http://127.0.0.1:3000").replace(/\/$/, "");

async function findChrome() {
  if (process.env.CHROME) return process.env.CHROME;
  const candidates = [
    "/opt/google/chrome/chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  for (const candidate of candidates) {
    try {
      await access(candidate);
      return candidate;
    } catch {
      // coba kandidat berikutnya
    }
  }
  throw new Error("Chrome/Chromium tidak ditemukan. Set CHROME=/path/ke/chrome.");
}

async function readPassword() {
  if (process.env.MYTH_SMOKE_PASSWORD) return process.env.MYTH_SMOKE_PASSWORD;
  try {
    const env = await readFile(join(repoRoot, ".env"), "utf8");
    const match = env.match(/^APP_PASSWORD=(.*)$/m);
    if (match) return match[1].trim();
  } catch {
    // pakai pesan di bawah
  }
  throw new Error("Password smoke test tidak ditemukan. Set MYTH_SMOKE_PASSWORD atau APP_PASSWORD di .env.");
}

async function waitForPortFile(userDataDir) {
  const path = join(userDataDir, "DevToolsActivePort");
  for (let attempt = 0; attempt < 100; attempt += 1) {
    try {
      const text = await readFile(path, "utf8");
      const port = Number.parseInt(text.split("\n")[0], 10);
      if (Number.isFinite(port) && port > 0) return port;
    } catch {
      // Chrome belum menulis file port.
    }
    await new Promise((resolveWait) => setTimeout(resolveWait, 100));
  }
  throw new Error("Chrome headless tidak menulis DevToolsActivePort.");
}

function connect(wsUrl) {
  return new Promise((resolveConnect, rejectConnect) => {
    const ws = new WebSocket(wsUrl);
    ws.addEventListener("open", () => resolveConnect(ws), { once: true });
    ws.addEventListener("error", (event) => rejectConnect(event.error || new Error("CDP WebSocket gagal")), { once: true });
  });
}

function makeClient(ws) {
  let nextId = 0;
  const pending = new Map();
  ws.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const { resolve: done, reject } = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) reject(new Error(message.error.message));
      else done(message.result);
    }
  });
  return (method, params = {}) =>
    new Promise((resolveSend, rejectSend) => {
      const id = ++nextId;
      pending.set(id, { resolve: resolveSend, reject: rejectSend });
      ws.send(JSON.stringify({ id, method, params }));
    });
}

async function evaluate(command, expression) {
  const result = await command("Runtime.evaluate", {
    expression,
    awaitPromise: true,
    returnByValue: true,
  });
  if (result.exceptionDetails) {
    throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
  }
  return result.result?.value;
}

async function navigateAndWait(command, url, marker, timeoutMs = 20000) {
  await command("Page.navigate", { url });
  const deadline = Date.now() + timeoutMs;
  let lastError = "";
  while (Date.now() < deadline) {
    try {
      const ready = await evaluate(command, "document.readyState");
      const hasMarker = await evaluate(
        command,
        `Boolean(document.body && document.body.innerText && document.body.innerText.toLowerCase().includes(${JSON.stringify(marker.toLowerCase())}))`,
      );
      if (ready === "complete" && hasMarker) return;
    } catch (error) {
      lastError = error instanceof Error ? error.message : String(error);
    }
    await new Promise((resolveWait) => setTimeout(resolveWait, 250));
  }
  let snippet = "";
  try {
    snippet = await evaluate(command, "document.body ? document.body.innerText.slice(0, 500) : ''");
  } catch {
    // abaikan bila halaman sedang berpindah
  }
  throw new Error(`Halaman tidak memuat penanda ${JSON.stringify(marker)}: ${lastError || "timeout"}; isi: ${JSON.stringify(snippet)}`);
}

const chrome = await findChrome();
const password = await readPassword();
const userDataDir = await mkdtemp(join(tmpdir(), "myth-smoke-chrome-"));
const chromeProcess = spawn(chrome, [
  "--headless=new",
  "--no-sandbox",
  "--disable-gpu",
  "--disable-dev-shm-usage",
  "--no-first-run",
  "--no-default-browser-check",
  "--window-size=1440,900",
  `--user-data-dir=${userDataDir}`,
  "--remote-debugging-port=0",
  "about:blank",
], { stdio: "ignore" });

let ws;
try {
  const port = await waitForPortFile(userDataDir);
  const versionResponse = await fetch(`http://127.0.0.1:${port}/json/version`);
  if (!versionResponse.ok) throw new Error(`CDP /json/version gagal: ${versionResponse.status}`);
  const version = await versionResponse.json();
  const targetResponse = await fetch(`http://127.0.0.1:${port}/json/new?${encodeURIComponent(BASE_URL)}`, { method: "PUT" });
  if (!targetResponse.ok) throw new Error(`CDP /json/new gagal: ${targetResponse.status}`);
  const target = await targetResponse.json();
  ws = await connect(target.webSocketDebuggerUrl);
  const command = makeClient(ws);
  await command("Page.enable");
  await command("Runtime.enable");

  console.log("3. Render login + tab terautentikasi dengan headless Chrome...");
  await navigateAndWait(command, `${BASE_URL}/`, "Masuk ke Myth AI");
  const publicStatus = await evaluate(
    command,
    `(async () => {
      const health = await fetch('/api/health', { cache: 'no-store' });
      const protectedRes = await fetch('/api/datasets', { cache: 'no-store' });
      return { health: health.status, protected: protectedRes.status };
    })()`,
  );
  if (publicStatus.health !== 200 || publicStatus.protected !== 401) {
    throw new Error(`Status auth tidak sesuai: health ${publicStatus.health}, protected ${publicStatus.protected}`);
  }
  console.log("   login page + /api/health publik + /api/datasets 401 OK");

  const loginResult = await evaluate(
    command,
    `(async () => {
      const res = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password: ${JSON.stringify(password)} }),
        cache: 'no-store',
      });
      return { status: res.status, body: await res.json().catch(() => ({})) };
    })()`,
  );
  if (loginResult.status !== 200) {
    throw new Error(`Login gagal (${loginResult.status}): ${JSON.stringify(loginResult.body)}`);
  }
  console.log("   login password OK");

  const tabs = [
    ["chat", "Percakapan Baru"],
    ["datalab", "Dataset aktif"],
    ["journals", "Unggah jurnal"],
    ["reports", "Filter dataset"],
    ["settings", "Status engine"],
  ];
  for (const [tab, marker] of tabs) {
    await navigateAndWait(command, `${BASE_URL}/?tab=${tab}`, marker);
    console.log(`   tab '${tab}' OK`);
  }

  const logoutResult = await evaluate(
    command,
    `(async () => {
      const logout = await fetch('/api/auth/logout', { method: 'POST', cache: 'no-store' });
      const after = await fetch('/api/datasets', { cache: 'no-store' });
      return { logout: logout.status, after: after.status };
    })()`,
  );
  if (logoutResult.logout !== 200 || logoutResult.after !== 401) {
    throw new Error(`Logout tidak benar: ${JSON.stringify(logoutResult)}`);
  }
  console.log("   logout + API kembali 401 OK");
  console.log("Smoke test UI terautentikasi lulus.");
} finally {
  if (ws && ws.readyState === WebSocket.OPEN) ws.close();
  chromeProcess.kill("SIGTERM");
  await new Promise((resolveWait) => setTimeout(resolveWait, 300));
  if (!chromeProcess.killed) chromeProcess.kill("SIGKILL");
  await rm(userDataDir, { recursive: true, force: true });
}
