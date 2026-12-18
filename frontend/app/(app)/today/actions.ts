"use server";

import { createClient } from "@/lib/supabase-server";
import { revalidatePath } from "next/cache";
import { calculateMindMapScore } from "@/lib/mindmap-score";
import { syncTodayWeather } from "@/app/(app)/settings/actions";
import {
  AnalyticsEvent,
  activationFirstCheckinProps,
  baselineCompletedProps,
  checkinRetentionProps,
  checkinSavedProps,
  milestoneReachedProps,
} from "@/lib/analytics-events";
import { captureServerEvent } from "@/lib/analytics-server";
import { addCalendarDays, calendarDaysBetween } from "@/lib/local-date";
import { isMilestoneDay } from "@/lib/retention/milestones";
import { userCalendarDate } from "@/lib/user-local-today";
import { BASELINE_DAYS } from "@/lib/guided-plan";

/** Lean fallback when a profile has no selected_checkin_cards yet. */
const DEFAULT_CHECKIN_CARDS = ["sleep", "mood"];

export type EntryPayload = {
  sleep_minutes: number | null;
  sleep_quality: number | null;
  bed_time: string | null;
  wake_time: string | null;
  mood_valence: number | null;
  anxiety: number | null;
  depression: number | null;
  mania: number | null;
  focus: number | null;
  productivity: number | null;
  migraine: boolean;
  migraine_intensity: number | null;
  migraine_aura: boolean | null;
  notes: string | null;
};

export async function upsertTodayEntry(payload: EntryPayload) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return { error: "Not authenticated" };
  }

  const today = await userCalendarDate(supabase, user.id);

  const { data: existing } = await supabase
    .from("mindmap_entries")
    .select("id")
    .eq("user_id", user.id)
    .eq("entry_date", today)
    .maybeSingle();

  if (existing) {
    const { error } = await supabase
      .from("mindmap_entries")
      .update({ ...payload, updated_at: new Date().toISOString() })
      .eq("id", existing.id);

    if (error) return { error: error.message };
  } else {
    const { error } = await supabase.from("mindmap_entries").insert({
      user_id: user.id,
      entry_date: today,
      ...payload,
    });

    if (error) return { error: error.message };
  }

  revalidatePath("/today");
  return { success: true };
}

export async function addBodySensation(
  bodyPart: string,
  sensation: string,
  intensity: number
) {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const today = await userCalendarDate(supabase, user.id);
  let { data: entry } = await supabase
    .from("mindmap_entries")
    .select("id")
    .eq("user_id", user.id)
    .eq("entry_date", today)
    .maybeSingle();

  if (!entry) {
    const { data: newEntry, error: insertError } = await supabase
      .from("mindmap_entries")
      .insert({ user_id: user.id, entry_date: today })
      .select("id")
      .single();
    if (insertError) return { error: insertError.message };
    entry = newEntry;
  }

  const { error } = await supabase.from("mindmap_body_sensations").insert({
    entry_id: entry!.id,
    body_part: bodyPart,
    sensation,
    intensity,
  });

  if (error) return { error: error.message };
  revalidatePath("/today");
  return { success: true };
}

export async function removeBodySensation(id: string) {
  const supabase = await createClient();
  const { error } = await supabase
    .from("mindmap_body_sensations")
    .delete()
    .eq("id", id);

  if (error) return { error: error.message };
  revalidatePath("/today");
  return { success: true };
}

export async function getTodayEntry() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) return null;

  const today = await userCalendarDate(supabase, user.id);

  const { data } = await supabase
    .from("mindmap_entries")
    .select("*")
    .eq("user_id", user.id)
    .eq("entry_date", today)
    .maybeSingle();

  return data;
}

export async function getActiveRoutinesWithStatus() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) return [];

  const today = await userCalendarDate(supabase, user.id);

  const { data: routines } = await supabase
    .from("mindmap_routines")
    .select("id, name")
    .eq("user_id", user.id)
    .eq("is_active", true)
    .order("created_at", { ascending: true });

  if (!routines || routines.length === 0) return [];

  const { data: entry } = await supabase
    .from("mindmap_entries")
    .select("id")
    .eq("user_id", user.id)
    .eq("entry_date", today)
    .maybeSingle();

  if (!entry) {
    return routines.map((r) => ({ ...r, completed: false }));
  }

  const { data: completions } = await supabase
    .from("mindmap_entry_routines")
    .select("routine_id, completed")
    .eq("entry_id", entry.id);

  const completionMap = new Map(
    (completions ?? []).map((c) => [c.routine_id, c.completed])
  );

  return routines.map((r) => ({
    ...r,
    completed: completionMap.get(r.id) ?? false,
  }));
}

export async function toggleRoutineCompletion(
  routineId: string,
  completed: boolean
) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) return { error: "Not authenticated" };

  const today = await userCalendarDate(supabase, user.id);

  let { data: entry } = await supabase
    .from("mindmap_entries")
    .select("id")
    .eq("user_id", user.id)
    .eq("entry_date", today)
    .maybeSingle();

  if (!entry) {
    const { data: newEntry, error: insertError } = await supabase
      .from("mindmap_entries")
      .insert({ user_id: user.id, entry_date: today })
      .select("id")
      .single();

    if (insertError) return { error: insertError.message };
    entry = newEntry;
  }

  const { error } = await supabase.from("mindmap_entry_routines").upsert(
    {
      entry_id: entry!.id,
      routine_id: routineId,
      completed,
    },
    { onConflict: "entry_id,routine_id" }
  );

  if (error) return { error: error.message };

  revalidatePath("/today");
  return { success: true };
}

/**
 * Which guided check-in sections this user enabled during onboarding.
 * Falls back to all cards if the profile row is missing.
 */
export async function getCheckinConfig(): Promise<{
  cards: string[];
  focus: string | null;
}> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return { cards: DEFAULT_CHECKIN_CARDS, focus: null };

  const { data } = await supabase
    .from("profiles")
    .select("selected_checkin_cards, selected_focus")
    .eq("id", user.id)
    .maybeSingle();

  return {
    cards:
      data?.selected_checkin_cards && data.selected_checkin_cards.length > 0
        ? (data.selected_checkin_cards as string[])
        : DEFAULT_CHECKIN_CARDS,
    focus: (data?.selected_focus as string | null) ?? null,
  };
}

/** Distinct check-in days completed (one entry == one day). Drives plan progress. */
export async function getCheckInCount(): Promise<number> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return 0;

  const { count } = await supabase
    .from("mindmap_entries")
    .select("id", { count: "exact", head: true })
    .eq("user_id", user.id);

  return count ?? 0;
}

/** Recent entry dates for the gentle 7-day consistency line (and Day-7 snapshot). */
export async function getRecentEntryDatesForConsistency(): Promise<string[]> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return [];

  const { data } = await supabase
    .from("mindmap_entries")
    .select("entry_date")
    .eq("user_id", user.id)
    .order("entry_date", { ascending: false })
    .limit(30);

  return (data ?? []).map((r) => r.entry_date as string);
}

export async function getWeekSleepSnapshot(): Promise<{
  checkInsThisWeek: number;
  avgSleepHours: number | null;
  avgSleepQuality: number | null;
  sleepHoursSum: number;
  sleepHoursCount: number;
  sleepQualitySum: number;
  sleepQualityCount: number;
}> {
  const empty = {
    checkInsThisWeek: 0,
    avgSleepHours: null,
    avgSleepQuality: null,
    sleepHoursSum: 0,
    sleepHoursCount: 0,
    sleepQualitySum: 0,
    sleepQualityCount: 0,
  };
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return empty;

  const today = await userCalendarDate(supabase, user.id);
  const weekStart = addCalendarDays(today, -6);
  const { data } = await supabase
    .from("mindmap_entries")
    .select("entry_date, sleep_minutes, sleep_quality")
    .eq("user_id", user.id)
    .gte("entry_date", weekStart)
    .lte("entry_date", today);

  const rows = data ?? [];
  const sleepHours = rows
    .map((r) =>
      r.sleep_minutes != null ? (r.sleep_minutes as number) / 60 : null,
    )
    .filter((v): v is number => typeof v === "number");
  const qualities = rows
    .map((r) => r.sleep_quality as number | null)
    .filter((v): v is number => typeof v === "number");

  const sleepHoursSum = sleepHours.reduce((a, b) => a + b, 0);
  const sleepQualitySum = qualities.reduce((a, b) => a + b, 0);
  return {
    checkInsThisWeek: rows.length,
    avgSleepHours:
      sleepHours.length > 0 ? sleepHoursSum / sleepHours.length : null,
    avgSleepQuality:
      qualities.length > 0 ? sleepQualitySum / qualities.length : null,
    sleepHoursSum,
    sleepHoursCount: sleepHours.length,
    sleepQualitySum,
    sleepQualityCount: qualities.length,
  };
}

/**
 * Save the guided daily check-in, then compute and store the MindMap Score.
 * The score rewards tracking consistency only — it never reflects health.
 * Signals from related tables (routines, meds, body sensations) are read
 * server-side so the score is accurate regardless of save order.
 *
 * Optional `entryDate` (YYYY-MM-DD) is used by the offline-queue flush so a
 * check-in recorded offline still lands on the calendar day the user meant.
 */
export async function saveCheckIn(payload: EntryPayload, entryDate?: string) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const today =
    entryDate && /^\d{4}-\d{2}-\d{2}$/.test(entryDate)
      ? entryDate
      : await userCalendarDate(supabase, user.id);

  const { data: existing } = await supabase
    .from("mindmap_entries")
    .select("id")
    .eq("user_id", user.id)
    .eq("entry_date", today)
    .maybeSingle();

  let entryId = existing?.id as string | undefined;
  const created = !existing;

  if (entryId) {
    const { error } = await supabase
      .from("mindmap_entries")
      .update({ ...payload, updated_at: new Date().toISOString() })
      .eq("id", entryId);
    if (error) return { error: error.message };
  } else {
    const { data: inserted, error } = await supabase
      .from("mindmap_entries")
      .insert({ user_id: user.id, entry_date: today, ...payload })
      .select("id")
      .single();
    if (error) return { error: error.message };
    entryId = inserted.id;
  }

  // Gather consistency signals from related tables for this entry.
  const [routinesRes, medsRes, sensationsRes] = await Promise.all([
    supabase
      .from("mindmap_entry_routines")
      .select("id")
      .eq("entry_id", entryId)
      .eq("completed", true)
      .limit(1),
    supabase
      .from("mindmap_medication_adherence")
      .select("id")
      .eq("entry_id", entryId)
      .eq("was_taken", true)
      .limit(1),
    supabase
      .from("mindmap_body_sensations")
      .select("id")
      .eq("entry_id", entryId)
      .limit(1),
  ]);

  const score = calculateMindMapScore(payload, {
    routineLogged: (routinesRes.data?.length ?? 0) > 0,
    medicationLogged: (medsRes.data?.length ?? 0) > 0,
    bodySymptomLogged: (sensationsRes.data?.length ?? 0) > 0,
    journalLogged: Boolean(payload.notes && payload.notes.trim().length > 0),
  });

  await supabase
    .from("mindmap_entries")
    .update({ mindmap_score: score })
    .eq("id", entryId);

  // Best-effort: pull today's weather snapshot if the user opted in.
  try {
    await syncTodayWeather();
  } catch {
    // Weather is strictly optional; never block a check-in on it.
  }

  revalidatePath("/today");
  revalidatePath("/home");

  // Privacy-safe beta funnel (M1.6): counts and calendar offsets only — never
  // notes, scores, med names, or focus areas.
  const [{ count: checkInCount }, firstRes] = await Promise.all([
    supabase
      .from("mindmap_entries")
      .select("id", { count: "exact", head: true })
      .eq("user_id", user.id),
    supabase
      .from("mindmap_entries")
      .select("entry_date")
      .eq("user_id", user.id)
      .order("entry_date", { ascending: true })
      .limit(1)
      .maybeSingle(),
  ]);

  const total = checkInCount ?? 0;
  await captureServerEvent(
    user.id,
    AnalyticsEvent.CheckinSaved,
    checkinSavedProps({ isNew: created, checkInCount: total }),
  );

  if (created && total === 1) {
    await captureServerEvent(
      user.id,
      AnalyticsEvent.ActivationFirstCheckin,
      activationFirstCheckinProps(),
    );
  }
  if (created && total === BASELINE_DAYS) {
    await captureServerEvent(
      user.id,
      AnalyticsEvent.BaselineCompleted,
      baselineCompletedProps(),
    );
  }
  if (created && isMilestoneDay(total)) {
    await captureServerEvent(
      user.id,
      AnalyticsEvent.MilestoneReached,
      milestoneReachedProps(total),
    );
  }

  const firstDate = firstRes.data?.entry_date as string | undefined;
  if (created && firstDate) {
    const daysSinceFirst = calendarDaysBetween(firstDate, today);
    if (daysSinceFirst === 1) {
      await captureServerEvent(
        user.id,
        AnalyticsEvent.CheckinRetainedD1,
        checkinRetentionProps(1),
      );
    } else if (daysSinceFirst === 7) {
      await captureServerEvent(
        user.id,
        AnalyticsEvent.CheckinRetainedD7,
        checkinRetentionProps(7),
      );
    }
  }

  return { success: true, score, created };
}
