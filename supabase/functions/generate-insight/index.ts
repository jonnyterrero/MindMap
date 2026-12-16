import { createClient } from "https://esm.sh/@supabase/supabase-js@2.45.4";

const SUPABASE_URL = Deno.env.get("SUPABASE_URL")!;
const SERVICE_ROLE = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
const ANON_KEY = Deno.env.get("SUPABASE_ANON_KEY") ?? Deno.env.get("SB_PUBLISHABLE_KEY") ?? "";
const MODEL_VERSION = "rules-v1";
const DEFAULT_LOOKBACK_DAYS = 30;
const DISCLAIMER = "This insight is for self-tracking and wellness reflection only. It is not a diagnosis, treatment, or medical advice.";

type Entry = { entry_date: string; sleep_minutes: number | null; sleep_quality: number | null; mood_valence: number | null; anxiety: number | null; depression: number | null; focus: number | null };
type Insight = { user_id: string; insight_type: string; risk_level: "low" | "medium" | "high" | null; score: number | null; confidence: number; reasons: string[]; recommendation: string | null; model_version: string; disclaimer: string };

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  return xs.reduce((s, x) => s + x, 0) / xs.length;
}

function pearson(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return 0;
  const mx = mean(xs.slice(0, n));
  const my = mean(ys.slice(0, n));
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    const a = xs[i] - mx;
    const b = ys[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  if (dx === 0 || dy === 0) return 0;
  return num / Math.sqrt(dx * dy);
}

function computeInsights(userId: string, rows: Entry[]): Insight[] {
  const insights: Insight[] = [];
  if (rows.length < 7) return insights;

  const sleepHrs = rows.map((r) => (r.sleep_minutes ?? 0) / 60).filter((v) => v > 0);
  const mood = rows.map((r) => r.mood_valence ?? 0).filter((v) => v !== 0);
  const minLen = Math.min(sleepHrs.length, mood.length);
  if (minLen >= 7) {
    const corr = pearson(sleepHrs.slice(0, minLen), mood.slice(0, minLen));
    if (Math.abs(corr) >= 0.3) {
      insights.push({
        user_id: userId,
        insight_type: "sleep_mood_pattern",
        risk_level: null,
        score: corr,
        confidence: Math.min(0.95, Math.abs(corr)),
        reasons: [`Detected correlation r=${corr.toFixed(2)} between sleep duration and mood`, `Based on ${minLen} days of data`],
        recommendation: corr > 0
          ? "Your mood pattern tends to track with how much sleep you log. Consistent sleep windows may help reflection."
          : "Your mood and sleep duration appear inversely related in this window. Consider noting context (medication, stress) when journaling.",
        model_version: MODEL_VERSION,
        disclaimer: DISCLAIMER,
      });
    }
  }

  const anx = rows.map((r) => r.anxiety ?? 0);
  if (anx.length >= 14) {
    const recent = mean(anx.slice(-7));
    const prior = mean(anx.slice(-14, -7));
    const delta = recent - prior;
    if (Math.abs(delta) >= 1.0) {
      insights.push({
        user_id: userId,
        insight_type: "anxiety_trend",
        risk_level: delta > 0 ? "medium" : "low",
        score: delta,
        confidence: 0.7,
        reasons: [`7-day anxiety average: ${recent.toFixed(1)}`, `Prior 7-day average: ${prior.toFixed(1)}`, `Change: ${delta > 0 ? "+" : ""}${delta.toFixed(1)}`],
        recommendation: delta > 0
          ? "Your logged anxiety has trended up over the past week. This is a wellness signal — consider what context has changed."
          : "Your logged anxiety has trended down over the past week.",
        model_version: MODEL_VERSION,
        disclaimer: DISCLAIMER,
      });
    }
  }

  if (rows.length >= 14) {
    insights.push({
      user_id: userId,
      insight_type: "logging_streak",
      risk_level: null,
      score: rows.length,
      confidence: 1.0,
      reasons: [`Logged ${rows.length} days in the analysis window`],
      recommendation: "Consistent self-tracking improves the quality of patterns you can reflect on.",
      model_version: MODEL_VERSION,
      disclaimer: DISCLAIMER,
    });
  }

  return insights;
}

async function generateForUser(admin: ReturnType<typeof createClient>, userId: string, lookbackDays: number): Promise<number> {
  const since = new Date(Date.now() - lookbackDays * 86400 * 1000).toISOString().slice(0, 10);
  const { data, error } = await admin
    .from("mindmap_entries")
    .select("entry_date, sleep_minutes, sleep_quality, mood_valence, anxiety, depression, focus")
    .eq("user_id", userId)
    .is("deleted_at", null)
    .gte("entry_date", since)
    .order("entry_date", { ascending: true });
  if (error || !data) return 0;
  const insights = computeInsights(userId, data as Entry[]);
  if (insights.length === 0) return 0;
  const rows = insights.map((i) => ({ ...i, computed_at: new Date().toISOString() }));
  const { error: insErr } = await admin.from("mindmap_insights").insert(rows);
  if (insErr) {
    console.error("Insight insert failed for", userId, insErr.message);
    return 0;
  }
  return rows.length;
}

Deno.serve(async (req) => {
  const auth = req.headers.get("Authorization") ?? "";
  const provided = auth.startsWith("Bearer ") ? auth.slice(7) : "";
  const cronSecret = Deno.env.get("CRON_SECRET");

  const admin = createClient(SUPABASE_URL, SERVICE_ROLE, { auth: { persistSession: false } });

  let callerUserId: string | null = null;
  const isCron = Boolean(cronSecret) && provided === cronSecret;
  if (!isCron) {
    // User-scoped invoke: validate JWT (never accept the service role as a bearer).
    if (!provided) return jsonResponse({ error: "Unauthorized" }, 401);
    if (!ANON_KEY) {
      return jsonResponse({ error: "SUPABASE_ANON_KEY is not configured" }, 500);
    }
    const userClient = createClient(SUPABASE_URL, ANON_KEY, {
      global: { headers: { Authorization: `Bearer ${provided}` } },
      auth: { persistSession: false },
    });
    const { data: userData, error: userErr } = await userClient.auth.getUser(provided);
    if (userErr || !userData?.user) return jsonResponse({ error: "Invalid token" }, 401);
    callerUserId = userData.user.id;
  }

  // Bulk mode requires CRON_SECRET; never the service role key as bearer.
  if (isCron && (!cronSecret || cronSecret.trim() === "")) {
    return jsonResponse({ error: "CRON_SECRET is not configured" }, 500);
  }

  let payload: { user_id?: string; lookback_days?: number } = {};
  if (req.method === "POST") {
    try { payload = await req.json(); } catch { payload = {}; }
  }
  const lookback = payload.lookback_days ?? DEFAULT_LOOKBACK_DAYS;

  if (callerUserId || payload.user_id) {
    const target = callerUserId ?? payload.user_id!;
    const count = await generateForUser(admin, target, lookback);
    return jsonResponse({ ok: true, user_id: target, insights_created: count });
  }

  const since = new Date(Date.now() - lookback * 86400 * 1000).toISOString().slice(0, 10);
  const { data: users, error: usersErr } = await admin
    .from("mindmap_entries")
    .select("user_id")
    .gte("entry_date", since)
    .is("deleted_at", null);
  if (usersErr) return jsonResponse({ error: usersErr.message }, 500);

  const uniqueUsers = Array.from(new Set((users ?? []).map((r) => r.user_id as string)));
  let total = 0;
  for (const uid of uniqueUsers) {
    total += await generateForUser(admin, uid, lookback);
  }
  return jsonResponse({ ok: true, users_processed: uniqueUsers.length, insights_created: total });
});
