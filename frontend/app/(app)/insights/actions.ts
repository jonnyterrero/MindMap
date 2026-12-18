"use server";

import { createClient } from "@/lib/supabase-server";
import {
  applyInsightFeedbackGate,
  computeMigraineRisk,
  computeMoodTrend,
  type InsightFeedbackSignal,
} from "@/lib/insights-engine";
import { computeCorrelations, type Correlation } from "@/lib/correlation-engine";
import { revalidatePath } from "next/cache";
import { AnalyticsEvent } from "@/lib/analytics-events";
import { captureServerEvent } from "@/lib/analytics-server";
import { BASELINE_DAYS } from "@/lib/guided-plan";
import { ML_SUMMARY_STUB_FILTER, isMlSummaryFeedbackStub } from "./summary-types";

const CORRELATION_MIN_DAYS = BASELINE_DAYS;

export async function generateInsights() {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const { data: entries } = await supabase
    .from("mindmap_entries")
    .select("*")
    .eq("user_id", user.id)
    .order("entry_date", { ascending: false })
    .limit(30);

  if (!entries || entries.length === 0) return { error: "No data yet" };

  // Newest feedback first so the gate respects the latest thumbs-down.
  const { data: feedbackRows } = await supabase
    .from("mindmap_insight_feedback")
    .select("insight_type, helpful, updated_at")
    .eq("user_id", user.id)
    .not("insight_type", "like", "ml_%")
    .order("updated_at", { ascending: false })
    .limit(50);

  const feedback: InsightFeedbackSignal[] = (feedbackRows ?? []).map((row) => ({
    insight_type: row.insight_type as string,
    helpful: row.helpful as boolean,
  }));

  const latestEntry = entries[0];
  const insights = [
    applyInsightFeedbackGate(computeMigraineRisk(entries), feedback),
    applyInsightFeedbackGate(computeMoodTrend(entries), feedback),
  ];

  for (const insight of insights) {
    await supabase.from("mindmap_insights").upsert(
      {
        user_id: user.id,
        entry_id: latestEntry.id,
        insight_type: insight.insight_type,
        risk_level: insight.risk_level,
        score: insight.score,
        reasons: insight.reasons,
        signals: insight.signals,
        recommendation: insight.recommendation,
        computed_at: new Date().toISOString(),
      },
      { onConflict: "user_id,entry_id,insight_type", ignoreDuplicates: false }
    );
  }

  revalidatePath("/insights");
  revalidatePath("/dashboard");
  await captureServerEvent(user.id, AnalyticsEvent.InsightsGenerated);

  const { data: saved } = await supabase
    .from("mindmap_insights")
    .select("*")
    .eq("user_id", user.id)
    .or(ML_SUMMARY_STUB_FILTER)
    .order("computed_at", { ascending: false })
    .limit(10);

  return (saved ?? []).filter((row) => !isMlSummaryFeedbackStub(row));
}

export async function getLatestInsights() {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return [];

  const { data } = await supabase
    .from("mindmap_insights")
    .select("*")
    .eq("user_id", user.id)
    .or(ML_SUMMARY_STUB_FILTER)
    .order("computed_at", { ascending: false })
    .limit(10);

  return (data ?? []).filter((row) => !isMlSummaryFeedbackStub(row));
}

/**
 * Compute Pearson correlations across recent entries. Returns [] until the
 * user has at least CORRELATION_MIN_DAYS of data, so the section stays hidden
 * (and the UI uncluttered) until it's meaningful.
 */
export async function getCorrelations(): Promise<Correlation[]> {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return [];

  const { data: entries } = await supabase
    .from("mindmap_entries")
    .select(
      "entry_date, sleep_minutes, sleep_quality, mood_valence, anxiety, depression, focus, productivity, migraine_intensity"
    )
    .eq("user_id", user.id)
    .order("entry_date", { ascending: false })
    .limit(90);

  if (!entries || entries.length < CORRELATION_MIN_DAYS) return [];

  // Merge weather (if the user tracks it) by entry_date so weather vs symptom
  // correlations can surface. Best-effort: absent weather just means fewer pairs.
  // Body-map pain is merged the same way (max logged intensity per entry).
  const [{ data: weather }, { data: sensations }] = await Promise.all([
    supabase
      .from("mindmap_weather_daily")
      .select("entry_date, pressure, humidity, temp_max")
      .eq("user_id", user.id)
      .limit(90),
    // RLS-scoped via entry_id; pull the parent entry_date to align with daily rows.
    supabase
      .from("mindmap_body_sensations")
      .select("intensity, mindmap_entries!inner(entry_date)")
      .limit(2000),
  ]);

  type WeatherRow = {
    entry_date: string;
    pressure: number | null;
    humidity: number | null;
    temp_max: number | null;
  };
  const weatherByDate = new Map<string, WeatherRow>(
    (weather as WeatherRow[] | null ?? []).map((w) => [w.entry_date, w]),
  );

  // Max body-pain intensity per entry_date (a day's worst logged sensation).
  type SensationJoin = {
    intensity: number | null;
    mindmap_entries: { entry_date: string } | { entry_date: string }[] | null;
  };
  const bodyPainByDate = new Map<string, number>();
  for (const s of (sensations as SensationJoin[] | null) ?? []) {
    const rel = Array.isArray(s.mindmap_entries) ? s.mindmap_entries[0] : s.mindmap_entries;
    const date = rel?.entry_date;
    if (!date || typeof s.intensity !== "number") continue;
    const prev = bodyPainByDate.get(date);
    if (prev == null || s.intensity > prev) bodyPainByDate.set(date, s.intensity);
  }

  const merged = (entries as Record<string, unknown>[]).map((e) => {
    const date = e.entry_date as string;
    const w = weatherByDate.get(date);
    const bodyPain = bodyPainByDate.get(date);
    return {
      ...e,
      ...(w ? { pressure: w.pressure, humidity: w.humidity, temp_max: w.temp_max } : {}),
      ...(bodyPain != null ? { body_pain: bodyPain } : {}),
    };
  });

  return computeCorrelations(merged);
}

export type InsightHistoryPoint = {
  score: number | null;
  risk_level: string;
  computed_at: string;
  reasons: string[];
};

export async function getInsightHistory(insightType: string): Promise<InsightHistoryPoint[]> {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return [];

  const { data } = await supabase
    .from("mindmap_insights")
    .select("score, risk_level, computed_at, reasons, signals")
    .eq("user_id", user.id)
    .eq("insight_type", insightType)
    .or(ML_SUMMARY_STUB_FILTER)
    .order("computed_at", { ascending: false })
    .limit(30);

  return ((data ?? []) as Array<InsightHistoryPoint & { signals?: unknown }>)
    .filter((row) => !isMlSummaryFeedbackStub(row))
    .map(({ score, risk_level, computed_at, reasons }) => ({
      score,
      risk_level,
      computed_at,
      reasons,
    }));
}

/** Thumbs up/down on a generated insight; re-voting updates the row. */
export async function submitInsightFeedback(
  insightId: string,
  insightType: string,
  helpful: boolean,
): Promise<{ error: string } | { success: true }> {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const { error } = await supabase.from("mindmap_insight_feedback").upsert(
    {
      user_id: user.id,
      insight_id: insightId,
      insight_type: insightType,
      helpful,
      updated_at: new Date().toISOString(),
    },
    { onConflict: "user_id,insight_id" },
  );
  if (error) return { error: error.message };

  await captureServerEvent(user.id, AnalyticsEvent.InsightFeedback, {
    insight_type: insightType,
    helpful,
  });
  return { success: true };
}

/**
 * Thumbs on a clinician-summary personal pattern / shift.
 * Stores only a non-PHI item key in `insight_type` (e.g. `ml_pp:…` / `ml_shift:…`).
 * Reuses `mindmap_insight_feedback` via a `custom` mindmap_insights stub (no migration).
 */
export async function submitSummaryItemFeedback(
  itemKey: string,
  helpful: boolean,
): Promise<{ error: string } | { success: true }> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  // Strict allowlist — never accept free-text / notes as keys.
  if (!/^ml_(pp|shift):[a-z0-9_.:-]+$/i.test(itemKey) || itemKey.length > 120) {
    return { error: "Invalid feedback key" };
  }

  // Find an existing stub for this item key (signals.item_key), else create one.
  const { data: existing } = await supabase
    .from("mindmap_insights")
    .select("id, signals")
    .eq("user_id", user.id)
    .eq("insight_type", "custom")
    .is("entry_id", null)
    .limit(50);

  type StubRow = { id: string; signals: { item_key?: string } | null };
  const match = ((existing as StubRow[] | null) ?? []).find(
    (row) => row.signals?.item_key === itemKey,
  );

  let insightId = match?.id;
  if (!insightId) {
    const { data: created, error: createErr } = await supabase
      .from("mindmap_insights")
      .insert({
        user_id: user.id,
        entry_id: null,
        insight_type: "custom",
        risk_level: "unknown",
        score: null,
        reasons: [],
        signals: { item_key: itemKey, source: "ml_summary" },
        summary: itemKey,
        recommendation: null,
        // Keep stubs from winning home's "latest insight" query (home is out of
        // this PR's scope; retention owns that surface).
        computed_at: "1970-01-01T00:00:00.000Z",
      })
      .select("id")
      .single();
    if (createErr || !created) {
      return { error: createErr?.message ?? "Could not create feedback stub" };
    }
    insightId = created.id as string;
  }

  return submitInsightFeedback(insightId, itemKey, helpful);
}

/**
 * The caller's existing feedback.
 * Keys: insight UUID (rule insights) AND non-PHI `ml_pp:` / `ml_shift:` item keys.
 */
export async function getMyInsightFeedback(): Promise<Record<string, boolean>> {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return {};

  const { data } = await supabase
    .from("mindmap_insight_feedback")
    .select("insight_id, insight_type, helpful")
    .eq("user_id", user.id);

  const map: Record<string, boolean> = {};
  for (const row of data ?? []) {
    map[row.insight_id as string] = row.helpful as boolean;
    const t = row.insight_type as string;
    if (t.startsWith("ml_pp:") || t.startsWith("ml_shift:")) {
      map[t] = row.helpful as boolean;
    }
  }
  return map;
}
