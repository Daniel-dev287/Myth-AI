import { createHmac, randomUUID, timingSafeEqual } from "crypto";
import type { NextRequest } from "next/server";

export const SESSION_COOKIE = "myth_session";
const SESSION_VERSION = 1;
const MIN_SECRET_LENGTH = 32;

export class AuthConfigurationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AuthConfigurationError";
  }
}

function env(name: string, fallback = ""): string {
  const value = process.env[name];
  return value == null || value.trim() === "" ? fallback : value.trim();
}

export function appPassword(): string {
  return env("APP_PASSWORD");
}

export function sessionSecret(): string {
  const secret = env("SESSION_SECRET");
  if (secret.length < MIN_SECRET_LENGTH) {
    throw new AuthConfigurationError(
      `SESSION_SECRET belum diatur atau terlalu pendek (minimal ${MIN_SECRET_LENGTH} karakter).`,
    );
  }
  return secret;
}

export function internalApiToken(): string {
  return env("INTERNAL_API_TOKEN");
}

export function sessionDays(): number {
  const raw = Number.parseInt(env("SESSION_DAYS", "7"), 10);
  if (!Number.isFinite(raw) || raw < 1 || raw > 365) return 7;
  return raw;
}

export function cookieSecure(req: NextRequest): boolean {
  const explicit = env("SESSION_COOKIE_SECURE", "").toLowerCase();
  if (explicit === "true" || explicit === "1") return true;
  if (explicit === "false" || explicit === "0") return false;
  return req.nextUrl.protocol === "https:";
}

function sign(payload: string, secret: string): string {
  return createHmac("sha256", secret).update(payload).digest("base64url");
}

export function createSessionToken(secret: string, days = sessionDays()): { token: string; expiresAt: Date } {
  const now = Math.floor(Date.now() / 1000);
  const expiresAt = new Date((now + days * 24 * 60 * 60) * 1000);
  const payload = Buffer.from(
    JSON.stringify({
      v: SESSION_VERSION,
      sub: "admin",
      iat: now,
      exp: now + days * 24 * 60 * 60,
      jti: randomUUID(),
    }),
    "utf8",
  ).toString("base64url");
  return { token: `${payload}.${sign(payload, secret)}`, expiresAt };
}

export function verifySessionToken(token: string | undefined, secret: string): { valid: boolean; expiresAt?: Date } {
  if (!token) return { valid: false };
  const parts = token.split(".");
  if (parts.length !== 2) return { valid: false };
  const [payload, signature] = parts;
  const expected = sign(payload, secret);
  const providedBuffer = Buffer.from(signature, "base64url");
  const expectedBuffer = Buffer.from(expected, "base64url");
  if (providedBuffer.length !== expectedBuffer.length || !timingSafeEqual(providedBuffer, expectedBuffer)) {
    return { valid: false };
  }
  try {
    const claims = JSON.parse(Buffer.from(payload, "base64url").toString("utf8")) as {
      v?: number;
      sub?: string;
      exp?: number;
    };
    if (claims.v !== SESSION_VERSION || claims.sub !== "admin") return { valid: false };
    if (typeof claims.exp !== "number" || claims.exp * 1000 <= Date.now()) return { valid: false };
    return { valid: true, expiresAt: new Date(claims.exp * 1000) };
  } catch {
    return { valid: false };
  }
}

export function isSameOriginRequest(req: NextRequest): boolean {
  const candidate = req.headers.get("origin") || req.headers.get("referer");
  if (!candidate) return false;
  try {
    const origin = new URL(candidate);
    const expectedHosts = new Set<string>();
    const host = req.headers.get("host");
    if (host) expectedHosts.add(host.toLowerCase());
    if (req.nextUrl.host) expectedHosts.add(req.nextUrl.host.toLowerCase());
    return expectedHosts.has(origin.host.toLowerCase());
  } catch {
    return false;
  }
}
