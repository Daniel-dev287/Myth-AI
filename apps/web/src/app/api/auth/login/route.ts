import { NextRequest, NextResponse } from "next/server";
import { createHash, timingSafeEqual } from "crypto";
import {
  AuthConfigurationError,
  appPassword,
  cookieSecure,
  createSessionToken,
  isSameOriginRequest,
  SESSION_COOKIE,
  sessionDays,
  sessionSecret,
} from "@/lib/auth";
import { checkRateLimit, clientIp, rateLimits, tooManyRequestsResponse } from "@/lib/rate-limit";

const MAX_LOGIN_BODY_BYTES = 8192;

export async function POST(req: NextRequest) {
  if (!isSameOriginRequest(req)) {
    return Response.json({ detail: "Permintaan login harus berasal dari origin yang sama." }, { status: 403 });
  }

  const ip = clientIp(req.headers);
  const limit = checkRateLimit(`login:${ip}`, rateLimits().login, 5 * 60 * 1000);
  if (!limit.allowed) return tooManyRequestsResponse(limit.retryAfter);

  const configuredPassword = appPassword();
  if (!configuredPassword) {
    return Response.json(
      { detail: "Autentikasi belum dikonfigurasi. Atur APP_PASSWORD di server." },
      { status: 503 },
    );
  }

  const declaredLength = Number(req.headers.get("content-length") || "0");
  if (declaredLength > MAX_LOGIN_BODY_BYTES) {
    return Response.json({ detail: "Body login terlalu besar." }, { status: 413 });
  }

  let password = "";
  try {
    const body = (await req.json()) as { password?: unknown };
    password = typeof body.password === "string" ? body.password : "";
  } catch {
    return Response.json({ detail: "Body login harus berupa JSON valid." }, { status: 400 });
  }
  if (!password.trim()) {
    return Response.json({ detail: "Password tidak boleh kosong." }, { status: 400 });
  }

  const expected = createHash("sha256").update(configuredPassword).digest();
  const actual = createHash("sha256").update(password).digest();
  if (expected.length !== actual.length || !timingSafeEqual(expected, actual)) {
    return Response.json({ detail: "Password salah." }, { status: 401 });
  }

  let session;
  try {
    session = createSessionToken(sessionSecret(), sessionDays());
  } catch (error) {
    const detail =
      error instanceof AuthConfigurationError
        ? error.message
        : "Konfigurasi sesi autentikasi tidak valid.";
    return Response.json({ detail }, { status: 503 });
  }

  const res = NextResponse.json({ authenticated: true, expires_at: session.expiresAt.toISOString() });
  res.cookies.set(SESSION_COOKIE, session.token, {
    httpOnly: true,
    sameSite: "lax",
    secure: cookieSecure(req),
    path: "/",
    maxAge: sessionDays() * 24 * 60 * 60,
  });
  return res;
}
