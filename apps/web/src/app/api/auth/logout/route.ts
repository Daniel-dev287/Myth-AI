import { NextRequest, NextResponse } from "next/server";
import { isSameOriginRequest, SESSION_COOKIE } from "@/lib/auth";

export async function POST(req: NextRequest) {
  if (!isSameOriginRequest(req)) {
    return Response.json({ detail: "Permintaan logout harus berasal dari origin yang sama." }, { status: 403 });
  }
  const res = NextResponse.json({ authenticated: false });
  res.cookies.set(SESSION_COOKIE, "", {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production" && req.nextUrl.protocol === "https:",
    path: "/",
    maxAge: 0,
  });
  return res;
}
