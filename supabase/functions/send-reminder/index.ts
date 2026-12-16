import { createClient } from "https://esm.sh/@supabase/supabase-js@2.45.4";

const SUPABASE_URL = Deno.env.get("SUPABASE_URL")!;
const SERVICE_ROLE = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
const CRON_SECRET = Deno.env.get("CRON_SECRET") ?? SERVICE_ROLE;
const BATCH_LIMIT = 100;

type Occurrence = { id: string; reminder_id: string; user_id: string; scheduled_for: string };
type DeviceToken = { id: string; user_id: string; platform: "ios" | "android" | "web"; provider: "apns" | "fcm" | "expo" | "web_push"; token: string };
type Reminder = { id: string; title: string; description: string | null };

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

async function sendApns(_token: string, _title: string, _body: string): Promise<string> {
  return `apns-stub-${crypto.randomUUID()}`;
}
async function sendFcm(_token: string, _title: string, _body: string): Promise<string> {
  return `fcm-stub-${crypto.randomUUID()}`;
}
async function sendExpo(token: string, title: string, body: string): Promise<string> {
  const res = await fetch("https://exp.host/--/api/v2/push/send", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Accept": "application/json" },
    body: JSON.stringify({ to: token, title, body, sound: "default" }),
  });
  if (!res.ok) throw new Error(`Expo push failed: ${res.status}`);
  const json = await res.json();
  return json?.data?.id ?? "expo-no-id";
}
async function dispatch(token: DeviceToken, title: string, body: string): Promise<string> {
  switch (token.provider) {
    case "apns": return sendApns(token.token, title, body);
    case "fcm": return sendFcm(token.token, title, body);
    case "expo": return sendExpo(token.token, title, body);
    default: throw new Error(`Unsupported provider: ${token.provider}`);
  }
}

Deno.serve(async (req) => {
  const auth = req.headers.get("Authorization") ?? "";
  const provided = auth.startsWith("Bearer ") ? auth.slice(7) : "";
  if (provided !== CRON_SECRET && provided !== SERVICE_ROLE) {
    return jsonResponse({ error: "Unauthorized" }, 401);
  }

  const admin = createClient(SUPABASE_URL, SERVICE_ROLE, { auth: { persistSession: false } });

  const now = new Date().toISOString();
  const { data: due, error: dueErr } = await admin
    .from("reminder_occurrences")
    .select("id, reminder_id, user_id, scheduled_for")
    .eq("status", "pending")
    .lte("scheduled_for", now)
    .order("scheduled_for", { ascending: true })
    .limit(BATCH_LIMIT);

  if (dueErr) return jsonResponse({ error: dueErr.message }, 500);
  if (!due || due.length === 0) return jsonResponse({ ok: true, processed: 0 });

  let sent = 0;
  let failed = 0;

  for (const occ of due as Occurrence[]) {
    const { data: claimed } = await admin
      .from("reminder_occurrences")
      .update({ status: "triggered" })
      .eq("id", occ.id)
      .eq("status", "pending")
      .select("id")
      .single();
    if (!claimed) continue;

    const [{ data: reminder }, { data: tokens }] = await Promise.all([
      admin.from("mindmap_reminders").select("id, title, description").eq("id", occ.reminder_id).single(),
      admin.from("device_push_tokens").select("id, user_id, platform, provider, token").eq("user_id", occ.user_id).eq("is_active", true),
    ]);

    if (!reminder || !tokens || tokens.length === 0) {
      await admin.from("notification_delivery_log").insert({
        user_id: occ.user_id,
        reminder_id: occ.reminder_id,
        channel: "push",
        title: reminder?.title ?? "Reminder",
        status: "failed",
        error_message: !reminder ? "Reminder not found" : "No active devices",
        scheduled_for: occ.scheduled_for,
      });
      failed++;
      continue;
    }

    const r = reminder as Reminder;
    for (const t of tokens as DeviceToken[]) {
      try {
        const providerMessageId = await dispatch(t, r.title, r.description ?? "");
        await admin.from("notification_delivery_log").insert({
          user_id: occ.user_id,
          reminder_id: occ.reminder_id,
          device_token_id: t.id,
          channel: "push",
          title: r.title,
          body: r.description,
          status: "sent",
          provider_message_id: providerMessageId,
          scheduled_for: occ.scheduled_for,
          sent_at: new Date().toISOString(),
        });
        sent++;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        await admin.from("notification_delivery_log").insert({
          user_id: occ.user_id,
          reminder_id: occ.reminder_id,
          device_token_id: t.id,
          channel: "push",
          title: r.title,
          body: r.description,
          status: "failed",
          error_message: msg,
          scheduled_for: occ.scheduled_for,
        });
        failed++;
      }
    }
  }

  return jsonResponse({ ok: true, processed: due.length, sent, failed });
});
