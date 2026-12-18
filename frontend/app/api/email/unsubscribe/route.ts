import { NextResponse } from "next/server";
import { createServiceClient } from "@/lib/supabase-server";
import {
  unsubscribeSecret,
  verifyUnsubscribeToken,
} from "@/lib/retention/unsubscribe";

export const dynamic = "force-dynamic";

function htmlPage(title: string, body: string): NextResponse {
  const html = `<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>${title}</title>
<style>
  body{font-family:system-ui,sans-serif;max-width:28rem;margin:3rem auto;padding:0 1rem;color:#1a1a1a;line-height:1.5}
  h1{font-size:1.25rem}
  p{color:#444}
</style>
</head>
<body><h1>${title}</h1><p>${body}</p></body>
</html>`;
  return new NextResponse(html, {
    status: 200,
    headers: { "Content-Type": "text/html; charset=utf-8" },
  });
}

async function optOut(userId: string): Promise<{ ok: true } | { error: string }> {
  if (!process.env.SUPABASE_SERVICE_ROLE_KEY) {
    return { error: "Service unavailable" };
  }
  const supabase = await createServiceClient();
  const { error } = await supabase.from("user_privacy_settings").upsert(
    {
      user_id: userId,
      email_notifications_opt_in: false,
    },
    { onConflict: "user_id" },
  );
  if (error) return { error: error.message };
  return { ok: true };
}

function resolveUserId(request: Request): string | null {
  const secret = unsubscribeSecret();
  if (!secret) return null;
  const url = new URL(request.url);
  const token = url.searchParams.get("token")?.trim() ?? "";
  if (!token) return null;
  return verifyUnsubscribeToken(token, secret);
}

/** One-click GET unsubscribe (also works from List-Unsubscribe links). */
export async function GET(request: Request) {
  const userId = resolveUserId(request);
  if (!userId) {
    return htmlPage(
      "Unsubscribe link invalid",
      "This unsubscribe link is invalid or expired. You can turn off email reminders anytime in MindMap Settings.",
    );
  }
  const result = await optOut(userId);
  if ("error" in result) {
    return htmlPage(
      "Something went wrong",
      "We could not update your preference right now. Please try again from Settings → Email reminders.",
    );
  }
  return htmlPage(
    "You're unsubscribed",
    "Email reminders are off. You can re-enable them anytime in MindMap Settings. We never include how you're feeling in these emails.",
  );
}

/** RFC 8058 one-click POST (List-Unsubscribe=One-Click). */
export async function POST(request: Request) {
  const userId = resolveUserId(request);
  if (!userId) {
    return NextResponse.json({ error: "Invalid token" }, { status: 400 });
  }
  const result = await optOut(userId);
  if ("error" in result) {
    return NextResponse.json({ error: result.error }, { status: 500 });
  }
  return NextResponse.json({ ok: true });
}
