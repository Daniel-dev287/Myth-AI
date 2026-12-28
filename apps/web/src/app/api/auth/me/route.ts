import { cookies } from "next/headers";
import {
  AuthConfigurationError,
  SESSION_COOKIE,
  sessionSecret,
  verifySessionToken,
} from "@/lib/auth";

export async function GET() {
  try {
    const secret = sessionSecret();
    const store = await cookies();
    const session = verifySessionToken(store.get(SESSION_COOKIE)?.value, secret);
    return Response.json({
      authenticated: session.valid,
      user: session.valid ? "admin" : null,
      expires_at: session.expiresAt?.toISOString() ?? null,
    });
  } catch (error) {
    const detail =
      error instanceof AuthConfigurationError
        ? error.message
        : "Status autentikasi tidak dapat dibaca.";
    return Response.json({ detail }, { status: 503 });
  }
}
