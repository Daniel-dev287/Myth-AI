type Bucket = { hits: number[] };

const buckets = new Map<string, Bucket>();
const MAX_BUCKETS = 10_000;

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw == null || raw.trim() === "") return fallback;
  const value = Number.parseInt(raw, 10);
  return Number.isFinite(value) && value > 0 ? value : fallback;
}

export function rateLimitEnabled(): boolean {
  const value = process.env.RATE_LIMIT_ENABLED;
  return value == null || value.trim() === "" || value.trim().toLowerCase() !== "false";
}

export function rateLimits() {
  return {
    login: envNumber("RATE_LIMIT_LOGIN_PER_5M", 5),
    chat: envNumber("RATE_LIMIT_CHAT_PER_MIN", 10),
    upload: envNumber("RATE_LIMIT_UPLOAD_PER_MIN", 10),
    action: envNumber("RATE_LIMIT_ACTION_PER_MIN", 10),
    global: envNumber("RATE_LIMIT_GLOBAL_PER_MIN", 240),
  };
}

export function clientIp(headers: Headers): string {
  // Next.js mengisi x-forwarded-for dari socket bila header tidak ada. Nilai
  // paling kanan dipakai karena proxy terdekat biasanya menambahkannya di akhir.
  const forwarded = headers.get("x-forwarded-for");
  if (forwarded) {
    const parts = forwarded.split(",").map((item) => item.trim()).filter(Boolean);
    if (parts.length) return parts[parts.length - 1];
  }
  return headers.get("x-real-ip") || "local";
}

export function checkRateLimit(key: string, limit: number, windowMs: number): { allowed: boolean; retryAfter: number } {
  if (!rateLimitEnabled()) return { allowed: true, retryAfter: 0 };
  const now = Date.now();
  const cutoff = now - windowMs;
  const bucket = buckets.get(key) || { hits: [] };
  bucket.hits = bucket.hits.filter((hit) => hit > cutoff);
  if (bucket.hits.length >= limit) {
    const retryAfter = Math.max(1, Math.ceil((bucket.hits[0] + windowMs - now) / 1000));
    buckets.set(key, bucket);
    return { allowed: false, retryAfter };
  }
  bucket.hits.push(now);
  buckets.set(key, bucket);
  if (buckets.size > MAX_BUCKETS) {
    for (const [mapKey, mapBucket] of buckets) {
      if (mapBucket.hits.length === 0 || mapBucket.hits[mapBucket.hits.length - 1] <= cutoff) {
        buckets.delete(mapKey);
      }
    }
  }
  return { allowed: true, retryAfter: 0 };
}

export function tooManyRequestsResponse(retryAfter: number): Response {
  return Response.json(
    { detail: `Terlalu banyak permintaan. Coba lagi dalam ${retryAfter} detik.` },
    { status: 429, headers: { "Retry-After": String(retryAfter) } },
  );
}
