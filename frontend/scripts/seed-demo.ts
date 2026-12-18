#!/usr/bin/env node
/**
 * Seed a demo account with ~28 days of realistic, internally-correlated data
 * so every screen (Home, Today, Insights, Dashboard, Baseline, Journal,
 * Medications, Routines, Body map) looks compelling for a live demo.
 *
 * SAFETY / IDEMPOTENCY (important — this runs against PRODUCTION):
 *   - NON-DESTRUCTIVE: never deletes or overwrites an existing entry's fields.
 *     Entries are created only for dates the account does not already have.
 *   - Child rows (routine completions, med adherence, body sensations) are
 *     attached ONLY to entries this script creates, so real history is never
 *     edited. Weather + routines + med schedules are insert-if-absent.
 *   - Re-running only fills remaining gaps. Safe to run repeatedly.
 *   - The profile is nudged to a demo-ready state (onboarded, consented,
 *     weather/AI-reflection on) but real values (name, location, focus,
 *     chosen cards) are preserved when already set.
 *
 * The MindMap Score and insights are computed by the SAME engines the app
 * uses (lib/mindmap-score, lib/insights-engine), so seeded numbers match prod.
 * Tuned so migraine_risk => "moderate" and mood_trend => "stable": realistic,
 * encouraging, non-alarming.
 *
 * Prerequisites (same as the backfill script):
 *   - SUPABASE_URL (or NEXT_PUBLIC_SUPABASE_URL) + SUPABASE_SERVICE_ROLE_KEY
 *     in the environment. This script auto-loads frontend/.env.local when run
 *     from the frontend/ directory.
 *
 * Usage (run from frontend/, dry-run by default):
 *   node --import ./scripts/register-test-hooks.mjs scripts/seed-demo.ts --email=you@example.com
 *   node --import ./scripts/register-test-hooks.mjs scripts/seed-demo.ts --email=you@example.com --apply
 *   (optional) --days=28   --tz=America/New_York
 */
/* eslint-disable no-console */

import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { calculateMindMapScore } from "../lib/mindmap-score";
import { computeMigraineRisk, computeMoodTrend } from "../lib/insights-engine";
import { randomUUID } from "node:crypto";
import {
  DEMO_BODY_PART,
  DEMO_CONSENT_TYPES,
  DEMO_MED_FREQUENCY,
  DEMO_SENSATION,
  normalizePgTime,
  takenAtIso,
  takenAtSqlLiteral,
} from "./seed-demo-helpers";

try {
  // Node 20.12+/25: load frontend/.env.local without a dependency.
  (process as unknown as { loadEnvFile: (p: string) => void }).loadEnvFile(".env.local");
} catch {
  /* env may already be present in the shell; continue */
}

// ─── args ────────────────────────────────────────────────────────────────────
function arg(name: string): string | undefined {
  const hit = process.argv.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : undefined;
}
const APPLY = process.argv.includes("--apply");
const EMAIL = (arg("email") ?? process.env.SEED_EMAIL ?? "").trim().toLowerCase();
const DAYS = Math.max(14, Math.min(60, Number(arg("days") ?? 28)));
const TZ = arg("tz") ?? "America/New_York";
// Emit-SQL mode: print idempotent SQL instead of using the admin API. Used
// when the legacy service_role key is disabled and we apply via a SQL path.
const EMIT_SQL = process.argv.includes("--emit-sql");
const USER_ID = (arg("user-id") ?? "").trim();
const ROUTINE_IDS = (arg("routine-ids") ?? "").split(",").map((s) => s.trim()).filter(Boolean);

// ─── deterministic PRNG (stable values across runs) ───────────────────────────
function mulberry32(seed: number) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry32(0x5eed1234);
const ri = (lo: number, hi: number) => lo + Math.floor(rnd() * (hi - lo + 1));
const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n));

// ─── date helpers (calendar dates in the profile timezone) ────────────────────
function todayInTz(tz: string): string {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: tz,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(new Date());
}
function minusDays(isoDate: string, d: number): string {
  const [y, m, day] = isoDate.split("-").map(Number);
  const anchor = Date.UTC(y, m - 1, day) - d * 86_400_000;
  const dt = new Date(anchor);
  const mm = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const dd = String(dt.getUTCDate()).padStart(2, "0");
  return `${dt.getUTCFullYear()}-${mm}-${dd}`;
}
function addMinutesToTime(hhmm: string, mins: number): string {
  const [h, m] = hhmm.split(":").map(Number);
  const total = (h * 60 + m + mins) % 1440;
  const hh = String(Math.floor(total / 60)).padStart(2, "0");
  const mm = String(total % 60).padStart(2, "0");
  return `${hh}:${mm}`;
}

// ─── the day model ────────────────────────────────────────────────────────────
type Day = {
  date: string;
  offset: number; // 0 = today
  sleep_minutes: number;
  sleep_quality: number;
  bed_time: string;
  wake_time: string;
  hrv: number;
  mood_valence: number;
  anxiety: number;
  depression: number;
  mania: number;
  focus: number;
  productivity: number;
  therapy_minutes: number | null;
  outside_minutes: number | null;
  migraine: boolean;
  migraine_intensity: number | null;
  migraine_aura: boolean;
  notes: string | null;
  // weather for the same date
  pressure: number;
  pressure_change: number;
  humidity: number;
  temp_max: number;
  temp_min: number;
  precipitation: number;
  weather_code: number;
  aqi: number;
  pm25: number;
  pollen_level: string;
};

const NOTE_POOL = [
  "Felt steadier today. A short walk helped clear my head.",
  "Busy day — noticed tension building by the afternoon.",
  "Slept poorly and it showed. Trying to wind down earlier tonight.",
  "Good focus this morning. Protected a block of deep work.",
  "Grateful for a quiet evening. Stretched before bed.",
  "Head was tender; took it easy and hydrated.",
  "Reconnected with a friend — small thing, big lift.",
];

/** Explicit recent week tuned to land migraine_risk=moderate, mood_trend=stable. */
const RECENT7: Array<Partial<Day> & { sleep_minutes: number; anxiety: number; depression: number; mood_valence: number; focus: number; productivity: number; migraine: boolean }> = [
  // mood_valence is a -3..3 valence scale (DB CHECK). Higher = more positive.
  { sleep_minutes: 390, sleep_quality: 3, mood_valence: 1, anxiety: 5, depression: 3, focus: 6, productivity: 6, migraine: false },
  { sleep_minutes: 450, sleep_quality: 4, mood_valence: 2, anxiety: 4, depression: 2, focus: 7, productivity: 7, migraine: false },
  { sleep_minutes: 360, sleep_quality: 2, mood_valence: 0, anxiety: 6, depression: 4, focus: 5, productivity: 5, migraine: false },
  { sleep_minutes: 345, sleep_quality: 2, mood_valence: -1, anxiety: 7, depression: 4, focus: 4, productivity: 4, migraine: true, migraine_intensity: 6 },
  { sleep_minutes: 420, sleep_quality: 3, mood_valence: 1, anxiety: 4, depression: 3, focus: 6, productivity: 6, migraine: false },
  { sleep_minutes: 465, sleep_quality: 4, mood_valence: 3, anxiety: 3, depression: 2, focus: 8, productivity: 8, migraine: false },
  { sleep_minutes: 435, sleep_quality: 4, mood_valence: 2, anxiety: 4, depression: 3, focus: 7, productivity: 7, migraine: false },
];

function buildDays(today: string): Day[] {
  const days: Day[] = [];
  for (let d = 0; d < DAYS; d++) {
    const date = minusDays(today, d);
    let base: Omit<Day, "date" | "offset" | "bed_time" | "wake_time" | "pressure" | "pressure_change" | "humidity" | "temp_max" | "temp_min" | "precipitation" | "weather_code" | "aqi" | "pm25" | "pollen_level">;

    if (d < RECENT7.length) {
      const r = RECENT7[d];
      base = {
        sleep_minutes: r.sleep_minutes,
        sleep_quality: r.sleep_quality ?? 3,
        hrv: clamp(Math.round(40 + r.sleep_minutes / 18 - r.anxiety * 2), 25, 90),
        mood_valence: r.mood_valence,
        anxiety: r.anxiety,
        depression: r.depression,
        mania: 0,
        focus: r.focus,
        productivity: r.productivity,
        therapy_minutes: d === 2 ? 50 : null,
        outside_minutes: r.migraine ? 10 : ri(20, 75),
        migraine: r.migraine,
        migraine_intensity: r.migraine ? r.migraine_intensity ?? 6 : null,
        migraine_aura: false,
        notes: d % 2 === 0 ? NOTE_POOL[d % NOTE_POOL.length] : null,
      };
    } else {
      // Older days: generate with correlation (poor sleep -> higher anxiety ->
      // lower mood; migraines cluster on low-sleep/low-pressure days).
      const lowSleep = rnd() < 0.34;
      const sleep = lowSleep ? ri(330, 390) : ri(410, 510);
      const anxiety = lowSleep ? ri(6, 8) : ri(2, 5);
      const depression = clamp(lowSleep ? ri(4, 6) : ri(1, 3), 0, 10);
      // mood_valence on the -3..3 scale, inversely tracking anxiety.
      const mood = clamp(3 - Math.round(anxiety / 2), -3, 3);
      const focus = lowSleep ? ri(3, 5) : ri(6, 9);
      const productivity = clamp(focus + ri(-1, 1), 1, 10);
      const migraine = lowSleep && rnd() < 0.6;
      base = {
        sleep_minutes: sleep,
        sleep_quality: lowSleep ? ri(1, 2) : ri(3, 5),
        hrv: clamp(Math.round(40 + sleep / 18 - anxiety * 2), 25, 90),
        mood_valence: mood,
        anxiety,
        depression,
        mania: 0,
        focus,
        productivity,
        therapy_minutes: d % 7 === 0 ? 50 : null,
        outside_minutes: migraine ? ri(0, 15) : ri(15, 80),
        migraine,
        migraine_intensity: migraine ? ri(5, 8) : null,
        migraine_aura: migraine && rnd() < 0.3,
        notes: rnd() < 0.33 ? NOTE_POOL[ri(0, NOTE_POOL.length - 1)] : null,
      };
    }

    // Weather: pressure drops on migraine days -> drives a pressure/migraine
    // correlation; humidity a touch higher. Fort Myers, FL in November.
    const migraineDay = base.migraine;
    const pressure = migraineDay ? 1002 + rnd() * 5 : 1012 + rnd() * 9;
    const day: Day = {
      date,
      offset: d,
      ...base,
      bed_time: "23:00",
      wake_time: addMinutesToTime("23:00", base.sleep_minutes),
      pressure: Math.round(pressure * 10) / 10,
      pressure_change: migraineDay ? -(6 + rnd() * 4) : Math.round((rnd() * 4 - 2) * 10) / 10,
      humidity: Math.round((migraineDay ? 72 + rnd() * 15 : 55 + rnd() * 20)),
      temp_max: Math.round((27 + rnd() * 4) * 10) / 10,
      temp_min: Math.round((19 + rnd() * 3) * 10) / 10,
      precipitation: migraineDay && rnd() < 0.5 ? Math.round(rnd() * 8 * 10) / 10 : 0,
      weather_code: migraineDay ? 61 : 1,
      aqi: ri(28, 62),
      pm25: Math.round((5 + rnd() * 12) * 10) / 10,
      pollen_level: ["low", "low", "moderate"][ri(0, 2)],
    };
    days.push(day);
  }
  return days;
}

// ─── demo library content ─────────────────────────────────────────────────────
const ROUTINES = ["Morning walk", "Meditation", "Hydration", "Wind-down by 11pm"];
const MEDS = [
  { name: "Propranolol", dosage: "40 mg", dose_mg: 40, frequency: DEMO_MED_FREQUENCY, reminder_time: "08:00" },
  { name: "Magnesium", dosage: "400 mg", dose_mg: 400, frequency: DEMO_MED_FREQUENCY, reminder_time: "21:00" },
];
const JOURNALS: Array<{ offset: number; title: string; content: string; mood_tags: string[] }> = [
  { offset: 1, title: "A steadier day", content: "Today felt more manageable than most. I got outside for a bit and noticed my shoulders weren't up by my ears for once. Trying to hold onto the small wins.", mood_tags: ["calm", "gratitude"] },
  { offset: 6, title: "Rough night, slow morning", content: "Didn't sleep well and could feel it in my focus all morning. Reminding myself that one tired day isn't a setback — it's just data. Earlier bedtime tonight.", mood_tags: ["fatigue", "sleep"] },
  { offset: 12, title: "Work stress creeping in", content: "Deadlines stacked up and I felt the familiar tension behind my eyes. Took a few breaks and a short walk, which helped more than I expected.", mood_tags: ["stress", "work"] },
  { offset: 19, title: "Good conversation", content: "Caught up with an old friend and it lifted my whole evening. Funny how connection resets things. Went to bed feeling lighter.", mood_tags: ["connection", "joy"] },
  { offset: 25, title: "Noticing patterns", content: "Looking back over the week, the rough days really do line up with the nights I slept badly. Seeing it written down makes it easier to take the wind-down routine seriously.", mood_tags: ["reflection", "progress"] },
];

// ─── emit-sql mode (no DB connection; apply the output via a SQL path) ────────
function sqlLit(v: unknown): string {
  if (v === null || v === undefined) return "null";
  if (typeof v === "number") return Number.isFinite(v) ? String(v) : "null";
  if (typeof v === "boolean") return v ? "true" : "false";
  return `'${String(v).replace(/'/g, "''")}'`;
}
function sqlTextArray(items: string[]): string {
  if (!items.length) return "'{}'::text[]";
  return `array[${items.map((s) => `'${s.replace(/'/g, "''")}'`).join(",")}]::text[]`;
}
function sqlJsonb(obj: unknown): string {
  return `'${JSON.stringify(obj).replace(/'/g, "''")}'::jsonb`;
}

function emitSql(): void {
  if (!USER_ID) {
    console.error("--emit-sql requires --user-id=<uuid>");
    process.exit(1);
  }
  const uid = USER_ID;
  const today = todayInTz(TZ);
  const days = buildDays(today);
  const out: string[] = ["begin;"];

  // Profile → demo-ready, preserving any real values already set.
  out.push(
    `update public.profiles set ` +
      `onboarding_complete=true, onboarding_completed_at=coalesce(onboarding_completed_at, now()), ` +
      `weather_enabled=true, ai_reflection_enabled=true, ` +
      `timezone=coalesce(timezone,'America/New_York'), selected_focus=coalesce(selected_focus,'migraine'), ` +
      `selected_checkin_cards=case when selected_checkin_cards is null or array_length(selected_checkin_cards,1) is null ` +
      `then array['sleep','mood','focus','migraine','medication','routines','journal']::text[] else selected_checkin_cards end, ` +
      `weather_lat=coalesce(weather_lat,26.64), weather_lon=coalesce(weather_lon,-81.87), weather_label=coalesce(weather_label,'Fort Myers, FL'), ` +
      `display_name=coalesce(display_name,'Jonny') where id=${sqlLit(uid)};`,
  );

  // Medication schedules (explicit ids, per-name guard).
  const medIds = MEDS.map(() => randomUUID());
  MEDS.forEach((m, i) => {
    out.push(
      `insert into public.mindmap_medication_schedule (id,user_id,name,dosage,dose_mg,frequency,reminder_time,is_active) ` +
        `select ${sqlLit(medIds[i])},${sqlLit(uid)},${sqlLit(m.name)},${sqlLit(m.dosage)},${m.dose_mg},${sqlLit(m.frequency)},${sqlLit(m.reminder_time)},true ` +
        `where not exists (select 1 from public.mindmap_medication_schedule where user_id=${sqlLit(uid)} and name=${sqlLit(m.name)} and deleted_at is null);`,
    );
  });

  // Routines: use provided ids; create defaults only if none were passed.
  let routineIds = ROUTINE_IDS;
  if (routineIds.length === 0) {
    routineIds = ROUTINES.map(() => randomUUID());
    ROUTINES.forEach((name, i) => {
      out.push(
        `insert into public.mindmap_routines (id,user_id,name,is_active) ` +
          `select ${sqlLit(routineIds[i])},${sqlLit(uid)},${sqlLit(name)},true ` +
          `where not exists (select 1 from public.mindmap_routines where user_id=${sqlLit(uid)} and name=${sqlLit(name)} and deleted_at is null);`,
      );
    });
  }

  // Entries + weather + child rows (entries only on dates not already present).
  const entryIdByDate = new Map<string, string>();
  for (const d of days) {
    const payload = {
      sleep_minutes: d.sleep_minutes, sleep_quality: d.sleep_quality, bed_time: d.bed_time, wake_time: d.wake_time,
      mood_valence: d.mood_valence, anxiety: d.anxiety, depression: d.depression, mania: d.mania,
      focus: d.focus, productivity: d.productivity, migraine: d.migraine, migraine_intensity: d.migraine_intensity, notes: d.notes,
    };
    const score = calculateMindMapScore(payload, {
      routineLogged: true, medicationLogged: true, journalLogged: Boolean(d.notes), bodySymptomLogged: d.migraine,
    });
    const id = randomUUID();
    entryIdByDate.set(d.date, id);
    out.push(
      `insert into public.mindmap_entries (id,user_id,entry_date,sleep_minutes,sleep_quality,bed_time,wake_time,hrv,mood_valence,anxiety,depression,mania,focus,productivity,therapy_minutes,outside_minutes,migraine,migraine_intensity,migraine_aura,notes,mindmap_score) ` +
        `select ${sqlLit(id)},${sqlLit(uid)},${sqlLit(d.date)},${d.sleep_minutes},${d.sleep_quality},${sqlLit(d.bed_time)},${sqlLit(d.wake_time)},${d.hrv},${d.mood_valence},${d.anxiety},${d.depression},${d.mania},${d.focus},${d.productivity},${sqlLit(d.therapy_minutes)},${sqlLit(d.outside_minutes)},${d.migraine},${sqlLit(d.migraine_intensity)},${d.migraine_aura},${sqlLit(d.notes)},${score} ` +
        `where not exists (select 1 from public.mindmap_entries where user_id=${sqlLit(uid)} and entry_date=${sqlLit(d.date)} and deleted_at is null);`,
    );
    out.push(
      `insert into public.mindmap_weather_daily (user_id,entry_date,temp_max,temp_min,humidity,pressure,pressure_change,precipitation,weather_code,aqi,pm25,pollen_level) ` +
        `select ${sqlLit(uid)},${sqlLit(d.date)},${d.temp_max},${d.temp_min},${d.humidity},${d.pressure},${d.pressure_change},${d.precipitation},${d.weather_code},${d.aqi},${d.pm25},${sqlLit(d.pollen_level)} ` +
        `where not exists (select 1 from public.mindmap_weather_daily where user_id=${sqlLit(uid)} and entry_date=${sqlLit(d.date)});`,
    );
    routineIds.forEach((rid, i) => {
      const completed = (i + d.offset) % 4 !== 0;
      out.push(
        `insert into public.mindmap_entry_routines (entry_id,routine_id,completed) ` +
          `select ${sqlLit(id)},${sqlLit(rid)},${completed} where exists (select 1 from public.mindmap_entries where id=${sqlLit(id)}) ` +
          `on conflict (entry_id,routine_id) do nothing;`,
      );
    });
    medIds.forEach((mid, i) => {
      const taken = !((d.offset + i) % 7 === 3);
      const scheduled = normalizePgTime(MEDS[i].reminder_time);
      const takenAt = takenAtSqlLiteral(d.date, MEDS[i].reminder_time, taken);
      out.push(
        `insert into public.mindmap_medication_adherence (medication_schedule_id,entry_id,scheduled_time,was_taken,was_skipped,taken_at) ` +
          `select ${sqlLit(mid)},${sqlLit(id)},${sqlLit(scheduled)},${taken},${!taken},${takenAt} ` +
          `where exists (select 1 from public.mindmap_entries where id=${sqlLit(id)}) and exists (select 1 from public.mindmap_medication_schedule where id=${sqlLit(mid)}) ` +
          `on conflict (medication_schedule_id,entry_id) do nothing;`,
      );
    });
    if (d.migraine) {
      out.push(
        `insert into public.mindmap_body_sensations (entry_id,body_part,sensation,intensity) ` +
          `select ${sqlLit(id)},${sqlLit(DEMO_BODY_PART)},${sqlLit(DEMO_SENSATION)},${d.migraine_intensity ?? 6} ` +
          `where exists (select 1 from public.mindmap_entries where id=${sqlLit(id)}) and not exists (select 1 from public.mindmap_body_sensations where entry_id=${sqlLit(id)} and body_part=${sqlLit(DEMO_BODY_PART)});`,
      );
    }
  }

  // Journal entries (plaintext; encryption is off in prod).
  for (const j of JOURNALS) {
    if (j.offset >= DAYS) continue;
    const date = minusDays(today, j.offset);
    out.push(
      `insert into public.mindmap_journal_entries (id,user_id,entry_date,entry_time,title,content,mood_tags,is_private,encryption_algo) ` +
        `select ${sqlLit(randomUUID())},${sqlLit(uid)},${sqlLit(date)},'20:30',${sqlLit(j.title)},${sqlLit(j.content)},${sqlTextArray(j.mood_tags)},false,'none' ` +
        `where not exists (select 1 from public.mindmap_journal_entries where user_id=${sqlLit(uid)} and entry_date=${sqlLit(date)} and title=${sqlLit(j.title)});`,
    );
  }

  // Insights — computed by the engine over the seeded series, attached to today.
  const seriesDesc = [...days].sort((a, b) => (a.date < b.date ? 1 : -1)) as unknown as Record<string, unknown>[];
  const todayId = entryIdByDate.get(today)!;
  for (const ins of [computeMigraineRisk(seriesDesc), computeMoodTrend(seriesDesc)]) {
    out.push(
      `insert into public.mindmap_insights (user_id,entry_id,insight_type,risk_level,score,reasons,signals,recommendation,computed_at) ` +
        `select ${sqlLit(uid)},${sqlLit(todayId)},${sqlLit(ins.insight_type)},${sqlLit(ins.risk_level)},${ins.score},${sqlTextArray(ins.reasons)},${sqlJsonb(ins.signals)},${sqlLit(ins.recommendation)},now() ` +
        `where exists (select 1 from public.mindmap_entries where id=${sqlLit(todayId)}) ` +
        `on conflict (user_id,entry_id,insight_type) do update set risk_level=excluded.risk_level, score=excluded.score, reasons=excluded.reasons, signals=excluded.signals, recommendation=excluded.recommendation, computed_at=excluded.computed_at;`,
    );
  }

  out.push("commit;");
  console.log(out.join("\n"));
}

// ─── main ──────────────────────────────────────────────────────────────────────
async function findUserByEmail(admin: SupabaseClient, email: string): Promise<{ id: string; email: string; confirmed: boolean } | null> {
  // 17 users today; one page is plenty. Bump perPage if the base grows.
  const { data, error } = await admin.auth.admin.listUsers({ page: 1, perPage: 1000 });
  if (error) throw new Error(`listUsers failed: ${error.message}`);
  const u = data.users.find((x) => (x.email ?? "").toLowerCase() === email);
  if (!u) return null;
  return { id: u.id, email: u.email ?? "", confirmed: Boolean(u.email_confirmed_at) };
}

async function main() {
  if (EMIT_SQL) {
    emitSql();
    return;
  }
  if (!EMAIL) {
    console.error("Pass --email=<the account to seed>. Nothing was changed.");
    process.exit(1);
  }
  const url = process.env.SUPABASE_URL || process.env.NEXT_PUBLIC_SUPABASE_URL;
  const serviceKey = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!url || !serviceKey) {
    console.error("Set SUPABASE_URL (or NEXT_PUBLIC_SUPABASE_URL) and SUPABASE_SERVICE_ROLE_KEY (frontend/.env.local).");
    process.exit(1);
  }

  const admin = createClient(url, serviceKey, { auth: { persistSession: false } });
  console.log(APPLY ? "MODE: apply (writes to PRODUCTION)" : "MODE: dry-run (no writes; pass --apply to write)");
  console.log(`Target: ${EMAIL} | window: ${DAYS} days | tz: ${TZ}\n`);

  const user = await findUserByEmail(admin, EMAIL);
  if (!user) {
    console.error(`No account found for ${EMAIL}. Nothing was changed.`);
    process.exit(1);
  }
  if (!user.confirmed) {
    console.warn(`WARNING: ${EMAIL} is not email-confirmed — it can't sign in on stage. Confirm it first.`);
  }
  const uid = user.id;
  console.log(`Found user ${uid} (confirmed=${user.confirmed})`);

  const today = todayInTz(TZ);
  const days = buildDays(today);

  // Which dates already exist? We never touch those entries.
  const { data: existingRows, error: exErr } = await admin
    .from("mindmap_entries")
    .select("entry_date")
    .eq("user_id", uid)
    .gte("entry_date", days[days.length - 1].date)
    .lte("entry_date", days[0].date);
  if (exErr) throw new Error(`read existing entries failed: ${exErr.message}`);
  const existing = new Set((existingRows ?? []).map((r) => r.entry_date as string));
  const toCreate = days.filter((d) => !existing.has(d.date));

  console.log(`Entries: ${existing.size} already present in window, ${toCreate.length} to create.`);

  // Preview the insight outcome the seed will produce (computed over the full
  // intended series so the dry-run tells the truth).
  const seriesDesc = [...days].sort((a, b) => (a.date < b.date ? 1 : -1)); // newest first
  const mig = computeMigraineRisk(seriesDesc as unknown as Record<string, unknown>[]);
  const mood = computeMoodTrend(seriesDesc as unknown as Record<string, unknown>[]);
  console.log(`Projected insight: migraine_risk=${mig.risk_level} (${mig.score}); mood_trend=${mood.risk_level} (${mood.score})`);
  console.log(`  migraine reasons: ${mig.reasons.join(" | ")}`);

  if (!APPLY) {
    console.log(`\nDry-run: would create ${toCreate.length} entries + weather, ` +
      `${ROUTINES.length} routines, ${MEDS.length} meds (if absent), ` +
      `${JOURNALS.filter((j) => j.offset < DAYS).length} journal entries (if absent), ` +
      `and upsert 2 insights. Re-run with --apply to write.`);
    process.exit(0);
  }

  // 1) Profile: make demo-ready, preserving real values where present.
  const { data: prof } = await admin
    .from("profiles")
    .select("display_name, timezone, selected_focus, selected_checkin_cards, weather_lat")
    .eq("id", uid)
    .maybeSingle();
  const profilePatch: Record<string, unknown> = {
    id: uid,
    onboarding_complete: true,
    onboarding_completed_at: new Date().toISOString(),
    weather_enabled: true,
    ai_reflection_enabled: true,
  };
  if (!prof?.display_name) profilePatch.display_name = "Jonny";
  if (!prof?.timezone) profilePatch.timezone = TZ;
  if (!prof?.selected_focus) profilePatch.selected_focus = "migraine";
  if (!prof?.selected_checkin_cards || (prof.selected_checkin_cards as string[]).length === 0)
    profilePatch.selected_checkin_cards = ["sleep", "mood", "focus", "migraine", "medication", "routines", "journal"];
  if (prof?.weather_lat == null) {
    profilePatch.weather_lat = 26.64;
    profilePatch.weather_lon = -81.87;
    profilePatch.weather_label = "Fort Myers, FL";
  }
  const { error: profErr } = await admin.from("profiles").upsert(profilePatch, { onConflict: "id" });
  if (profErr) throw new Error(`profile upsert failed: ${profErr.message}`);
  console.log("Profile set to demo-ready (preserved existing name/location/focus/cards).");

  // 2) Consent (insert once if absent) so the (app) layout never bounces.
  const { data: consent } = await admin
    .from("consent_records")
    .select("id")
    .eq("user_id", uid)
    .eq("consent_type", "terms_of_service")
    .eq("consent_given", true)
    .limit(1)
    .maybeSingle();
  if (!consent) {
    const { error } = await admin.from("consent_records").insert(
      DEMO_CONSENT_TYPES.map((t) => ({
        user_id: uid,
        consent_type: t,
        consent_given: true,
        consent_version: "1.0",
      })),
    );
    if (error) throw new Error(`consent insert failed: ${error.message}`);
    console.log("Inserted consent records.");
  }

  // 3) Weather (insert-if-absent for the whole window).
  const { data: existWeather } = await admin
    .from("mindmap_weather_daily")
    .select("entry_date")
    .eq("user_id", uid)
    .gte("entry_date", days[days.length - 1].date)
    .lte("entry_date", days[0].date);
  const haveWeather = new Set((existWeather ?? []).map((r) => r.entry_date as string));
  const weatherRows = days.filter((d) => !haveWeather.has(d.date)).map((d) => ({
    user_id: uid,
    entry_date: d.date,
    temp_max: d.temp_max,
    temp_min: d.temp_min,
    humidity: d.humidity,
    pressure: d.pressure,
    pressure_change: d.pressure_change,
    precipitation: d.precipitation,
    weather_code: d.weather_code,
    aqi: d.aqi,
    pm25: d.pm25,
    pollen_level: d.pollen_level,
  }));
  if (weatherRows.length) {
    const { error } = await admin.from("mindmap_weather_daily").insert(weatherRows);
    if (error) throw new Error(`weather insert failed: ${error.message}`);
  }
  console.log(`Weather: inserted ${weatherRows.length} days.`);

  // 4) Routines (create if the user has none active).
  const { data: existRoutines } = await admin
    .from("mindmap_routines")
    .select("id, name")
    .eq("user_id", uid)
    .eq("is_active", true);
  let routineIds = (existRoutines ?? []).map((r) => r.id as string);
  if (routineIds.length === 0) {
    const { data: ins, error } = await admin
      .from("mindmap_routines")
      .insert(ROUTINES.map((name) => ({ user_id: uid, name, is_active: true })))
      .select("id");
    if (error) throw new Error(`routines insert failed: ${error.message}`);
    routineIds = (ins ?? []).map((r) => r.id as string);
    console.log(`Routines: created ${routineIds.length}.`);
  } else {
    console.log(`Routines: ${routineIds.length} already active — leaving as-is.`);
  }

  // 5) Medication schedules (create if the user has none active).
  const { data: existMeds } = await admin
    .from("mindmap_medication_schedule")
    .select("id, name, reminder_time")
    .eq("user_id", uid)
    .eq("is_active", true);
  let medSchedules = (existMeds ?? []).map((m) => ({ id: m.id as string, reminder_time: (m.reminder_time as string) ?? "08:00" }));
  if (medSchedules.length === 0) {
    const { data: ins, error } = await admin
      .from("mindmap_medication_schedule")
      .insert(MEDS.map((m) => ({ user_id: uid, ...m, is_active: true })))
      .select("id, reminder_time");
    if (error) throw new Error(`meds insert failed: ${error.message}`);
    medSchedules = (ins ?? []).map((m) => ({ id: m.id as string, reminder_time: (m.reminder_time as string) ?? "08:00" }));
    console.log(`Medications: created ${medSchedules.length} schedules.`);
  } else {
    console.log(`Medications: ${medSchedules.length} already active — leaving as-is.`);
  }

  // 6) Entries (only for missing dates) + score, then child rows on those.
  let createdEntries = 0;
  const createdByDate = new Map<string, string>();
  for (const d of toCreate) {
    const payload = {
      sleep_minutes: d.sleep_minutes,
      sleep_quality: d.sleep_quality,
      bed_time: d.bed_time,
      wake_time: d.wake_time,
      hrv: d.hrv,
      mood_valence: d.mood_valence,
      anxiety: d.anxiety,
      depression: d.depression,
      mania: d.mania,
      focus: d.focus,
      productivity: d.productivity,
      therapy_minutes: d.therapy_minutes,
      outside_minutes: d.outside_minutes,
      migraine: d.migraine,
      migraine_intensity: d.migraine_intensity,
      migraine_aura: d.migraine_aura,
      notes: d.notes,
    };
    const score = calculateMindMapScore(payload, {
      routineLogged: true,
      medicationLogged: true,
      journalLogged: Boolean(d.notes),
      bodySymptomLogged: d.migraine,
    });
    const { data: ins, error } = await admin
      .from("mindmap_entries")
      .insert({ user_id: uid, entry_date: d.date, ...payload, mindmap_score: score })
      .select("id")
      .single();
    if (error) throw new Error(`entry insert (${d.date}) failed: ${error.message}`);
    createdByDate.set(d.date, ins.id as string);
    createdEntries++;

    // routine completions (~3 of 4 per day)
    const rc = routineIds.map((rid, i) => ({ entry_id: ins.id as string, routine_id: rid, completed: (i + d.offset) % 4 !== 0 }));
    if (rc.length) {
      const { error: rcErr } = await admin.from("mindmap_entry_routines").upsert(rc, { onConflict: "entry_id,routine_id" });
      if (rcErr) throw new Error(`routine upsert (${d.date}) failed: ${rcErr.message}`);
    }

    // med adherence (taken most days)
    const ad = medSchedules.map((m, i) => {
      const taken = !((d.offset + i) % 7 === 3); // skip ~1/7
      const scheduled = normalizePgTime(m.reminder_time);
      return {
        medication_schedule_id: m.id,
        entry_id: ins.id as string,
        scheduled_time: scheduled,
        was_taken: taken,
        was_skipped: !taken,
        taken_at: taken ? takenAtIso(d.date, m.reminder_time) : null,
      };
    });
    if (ad.length) {
      const { error: adErr } = await admin
        .from("mindmap_medication_adherence")
        .upsert(ad, { onConflict: "medication_schedule_id,entry_id" });
      if (adErr) throw new Error(`med adherence upsert (${d.date}) failed: ${adErr.message}`);
    }

    // body sensation on migraine days
    if (d.migraine) {
      const { error: sensErr } = await admin.from("mindmap_body_sensations").insert({
        entry_id: ins.id as string,
        body_part: DEMO_BODY_PART,
        sensation: DEMO_SENSATION,
        intensity: d.migraine_intensity ?? 6,
      });
      if (sensErr) throw new Error(`body sensation insert (${d.date}) failed: ${sensErr.message}`);
    }
  }
  console.log(`Entries: created ${createdEntries} (with score, routines, meds, body sensations).`);

  // 7) Journal entries (plaintext; encryption is off in prod) — insert if absent.
  let journalsCreated = 0;
  for (const j of JOURNALS) {
    if (j.offset >= DAYS) continue;
    const date = minusDays(today, j.offset);
    const { data: exists } = await admin
      .from("mindmap_journal_entries")
      .select("id")
      .eq("user_id", uid)
      .eq("entry_date", date)
      .eq("title", j.title)
      .limit(1)
      .maybeSingle();
    if (exists) continue;
    const { error } = await admin.from("mindmap_journal_entries").insert({
      user_id: uid,
      entry_date: date,
      entry_time: "20:30",
      title: j.title,
      content: j.content,
      mood_tags: j.mood_tags,
      is_private: false,
      encryption_algo: "none",
    });
    if (error) throw new Error(`journal insert (${date}) failed: ${error.message}`);
    journalsCreated++;
  }
  console.log(`Journal: created ${journalsCreated} entries.`);

  // 8) Insights — mirror generateInsights(): compute over latest 30 entries,
  //    attach to the latest entry id, upsert.
  const { data: recent } = await admin
    .from("mindmap_entries")
    .select("*")
    .eq("user_id", uid)
    .order("entry_date", { ascending: false })
    .limit(30);
  const entries = (recent ?? []) as Record<string, unknown>[];
  if (entries.length) {
    const latestId = entries[0].id as string;
    const insights = [computeMigraineRisk(entries), computeMoodTrend(entries)];
    for (const i of insights) {
      const { error } = await admin.from("mindmap_insights").upsert(
        {
          user_id: uid,
          entry_id: latestId,
          insight_type: i.insight_type,
          risk_level: i.risk_level,
          score: i.score,
          reasons: i.reasons,
          signals: i.signals,
          recommendation: i.recommendation,
          computed_at: new Date().toISOString(),
        },
        { onConflict: "user_id,entry_id,insight_type" },
      );
      if (error) throw new Error(`insight upsert (${i.insight_type}) failed: ${error.message}`);
    }
    console.log(`Insights: upserted migraine_risk=${insights[0].risk_level}, mood_trend=${insights[1].risk_level}.`);
  }

  console.log("\nDone. The account is demo-ready.");
  process.exit(0);
}

const isDirectRun =
  typeof process.argv[1] === "string" &&
  /seed-demo\.ts$/.test(process.argv[1]);

if (isDirectRun) {
  main().catch((e) => {
    console.error(e instanceof Error ? e.message : e);
    process.exit(1);
  });
}
