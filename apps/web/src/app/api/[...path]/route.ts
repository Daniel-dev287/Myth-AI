import { NextRequest } from "next/server";
import {
  AuthConfigurationError,
  internalApiToken,
  isSameOriginRequest,
  SESSION_COOKIE,
  sessionSecret,
  verifySessionToken,
} from "@/lib/auth";
import { checkRateLimit, clientIp, rateLimits, tooManyRequestsResponse } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const API_BASE = (process.env.API_INTERNAL_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const MAX_JSON_BODY_BYTES = 2 * 1024 * 1024;

function maxUploadBytes(): number {
  const raw = Number.parseInt(process.env.MAX_UPLOAD_MB || "100", 10);
  const mb = Number.isFinite(raw) && raw > 0 ? raw : 100;
  return mb * 1024 * 1024;
}

function isMutatingMethod(method: string): boolean {
  return ["POST", "PUT", "PATCH", "DELETE"].includes(method.toUpperCase());
}

function actionRateKey(path: string[], method: string): string | null {
  const verb = method.toUpperCase();
  if (verb === "GET" || verb === "HEAD") return null;
  if (path[0] === "chat" && verb === "POST") return "chat";
  if (verb !== "POST") return "action";
  if (path[0] === "datasets" && path.length === 1) return "upload";
  if (path[0] === "rag" && path[1] === "journals") return "upload";
  if (path[0] === "datasets" && ["charts", "automl", "refinery", "sandbox", "reports"].includes(path[2] || "")) {
    return "action";
  }
  return "action";
}

function limitExceededBody(req: NextRequest, maxBytes: number): { body?: ReadableStream; exceeded: () => boolean } {
  let exceeded = false;
  if (!req.body) return { body: undefined, exceeded: () => exceeded };
  let received = 0;
  const body = req.body.pipeThrough(
    new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        received += chunk.byteLength;
        if (received > maxBytes) {
          exceeded = true;
          controller.error(new Error("Request body terlalu besar."));
          return;
        }
        controller.enqueue(chunk);
      },
    }),
  );
  return { body, exceeded: () => exceeded };
}

async function proxy(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  const { path } = await ctx.params;
  const verb = req.method.toUpperCase();

  if (path[0] === "health") {
    // Health tetap publik agar halaman login bisa menampilkan status engine.
  } else {
    if (isMutatingMethod(verb) && !isSameOriginRequest(req)) {
      return Response.json(
        { detail: "Permintaan perubahan harus berasal dari origin yang sama." },
        { status: 403 },
      );
    }
    try {
      const secret = sessionSecret();
      const cookie = req.cookies.get(SESSION_COOKIE)?.value;
      const session = verifySessionToken(cookie, secret);
      if (!session.valid) {
        return Response.json({ detail: "Sesi tidak valid. Silakan masuk kembali." }, { status: 401 });
      }
    } catch (error) {
      const detail =
        error instanceof AuthConfigurationError
          ? error.message
          : "Autentikasi gagal diproses.";
      return Response.json({ detail }, { status: 503 });
    }

    const ip = clientIp(req.headers);
    const limits = rateLimits();
    const global = checkRateLimit(`global:${ip}`, limits.global, 60 * 1000);
    if (!global.allowed) return tooManyRequestsResponse(global.retryAfter);
    const action = actionRateKey(path, verb);
    if (action) {
      const actionLimit = checkRateLimit(`${action}:${ip}`, limits[action === "chat" ? "chat" : action === "upload" ? "upload" : "action"], 60 * 1000);
      if (!actionLimit.allowed) return tooManyRequestsResponse(actionLimit.retryAfter);
    }
  }

  const target = `${API_BASE}/${path.map((part) => encodeURIComponent(part)).join("/")}${req.nextUrl.search}`;
  const headers = new Headers();
  const contentType = req.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  const accept = req.headers.get("accept");
  if (accept) headers.set("accept", accept);
  const authorization = req.headers.get("authorization");
  if (authorization) headers.set("authorization", authorization);
  const token = internalApiToken();
  if (token) headers.set("x-internal-token", token);

  let body: ReadableStream | undefined;
  let bodyTooLarge = () => false;
  if (verb !== "GET" && verb !== "HEAD") {
    const multipart = (contentType || "").toLowerCase().includes("multipart/form-data");
    const maxBytes = multipart ? maxUploadBytes() + 2 * 1024 * 1024 : MAX_JSON_BODY_BYTES;
    const declaredLength = Number(req.headers.get("content-length") || "0");
    if (declaredLength > maxBytes) {
      return Response.json(
        { detail: `Ukuran request melebihi batas ${Math.floor(maxBytes / (1024 * 1024))} MB.` },
        { status: 413 },
      );
    }
    const limited = limitExceededBody(req, maxBytes);
    body = limited.body;
    bodyTooLarge = limited.exceeded;
  }

  try {
    const upstream = await fetch(target, {
      method: req.method,
      headers,
      body,
      redirect: "manual",
      cache: "no-store",
      duplex: "half",
    } as RequestInit);
    const out = new Headers();
    const upstreamType = upstream.headers.get("content-type");
    if (upstreamType) out.set("content-type", upstreamType);
    const disposition = upstream.headers.get("content-disposition");
    if (disposition) out.set("content-disposition", disposition);
    out.set("cache-control", "no-store");
    return new Response(upstream.body, { status: upstream.status, headers: out });
  } catch {
    if (bodyTooLarge()) {
      return Response.json({ detail: "Ukuran body request melebihi batas yang diizinkan." }, { status: 413 });
    }
    return Response.json(
      { detail: "Engine Myth AI tidak dapat dihubungi. Pastikan API FastAPI berjalan." },
      { status: 502 },
    );
  }
}

export { proxy as GET, proxy as POST, proxy as PUT, proxy as DELETE, proxy as PATCH };
