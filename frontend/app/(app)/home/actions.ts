"use server";

import { createClient } from "@/lib/supabase-server";
import { addCalendarDays } from "@/lib/local-date";
import { computeConsistency, type ConsistencySummary } from "@/lib/retention/consistency";
import type { Day7Snapshot } from "@/lib/retention/milestones";
import { userCalendarDate } from "@/lib/user-local-today";
import { getEmailNotificationsOptIn } from "@/app/(app)/settings/reminder-actions";

export interface HomeInsight {
  insight_type: string | null;
  risk_level: string | null;
  recommendation: string | null;
  summary: string | null;
}

export interface HomeData {
  todayScore: number | null;
  todayDone: boolean;
  checkInsCompleted: number;
  consistency: ConsistencySummary;
  day7Snapshot: Day7Snapshot;
  emailOptIn: boolean;
  latestInsight: HomeInsight | null;
}

function avg(values: (number | null | undefined)[]): number | null {
  const nums = values.filter((v): v is number => typeof v === "number");
  if (nums.length === 0) return null;
  return nums.reduce((a, b) => a + b, 0) / nums.length;
}

export async function getHomeData(): Promise<HomeData> {
  const emptyConsistency = computeConsistency([], "1970-01-01");
  const emptySnapshot: Day7Snapshot = {
    checkInsThisWeek: 0,
    avgSleepHours: null,
    avgSleepQuality: null,
  };

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return {
      todayScore: null,
      todayDone: false,
      checkInsCompleted: 0,
      consistency: emptyConsistency,
      day7Snapshot: emptySnapshot,
      emailOptIn: false,
      latestInsight: null,
    };
  }

  const today = await userCalendarDate(supabase, user.id);
  const weekStart = addCalendarDays(today, -6);

  const [entriesRes, countRes, insightRes, emailOptIn] = await Promise.all([
    supabase
      .from("mindmap_entries")
      .select("entry_date, mindmap_score, sleep_minutes, sleep_quality")
      .eq("user_id", user.id)
      .order("entry_date", { ascending: false })
      .limit(90),
    supabase
      .from("mindmap_entries")
      .select("id", { count: "exact", head: true })
      .eq("user_id", user.id),
    supabase
      .from("mindmap_insights")
      .select("insight_type, risk_level, recommendation, summary")
      .eq("user_id", user.id)
      .order("computed_at", { ascending: false })
      .limit(1)
      .maybeSingle(),
    getEmailNotificationsOptIn(),
  ]);

  const entries = entriesRes.data ?? [];
  const todayRow = entries.find((e) => e.entry_date === today);
  const dates = entries.map((e) => e.entry_date as string);
  const consistency = computeConsistency(dates, today);

  const weekRows = entries.filter((e) => {
    const d = e.entry_date as string;
    return d >= weekStart && d <= today;
  });
  const sleepHours = weekRows
    .map((r) =>
      r.sleep_minutes != null ? (r.sleep_minutes as number) / 60 : null,
    )
    .filter((v): v is number => typeof v === "number");
  const sleepQualities = weekRows
    .map((r) => r.sleep_quality as number | null)
    .filter((v): v is number => typeof v === "number");
  const day7Snapshot: Day7Snapshot = {
    checkInsThisWeek: weekRows.length,
    avgSleepHours: avg(sleepHours),
    avgSleepQuality: avg(sleepQualities),
    sleepHoursSum: sleepHours.reduce((a, b) => a + b, 0),
    sleepHoursCount: sleepHours.length,
    sleepQualitySum: sleepQualities.reduce((a, b) => a + b, 0),
    sleepQualityCount: sleepQualities.length,
  };

  return {
    todayScore: (todayRow?.mindmap_score as number | null) ?? null,
    todayDone: Boolean(todayRow),
    checkInsCompleted: countRes.count ?? 0,
    consistency,
    day7Snapshot,
    emailOptIn,
    latestInsight: (insightRes.data as HomeInsight | null) ?? null,
  };
}
