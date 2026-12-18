"use server";

import { createClient } from "@/lib/supabase-server";
import { userCalendarDate } from "@/lib/user-local-today";
import {
  buildWeeklyRecap,
  type WeeklyRecapSummary,
} from "@/lib/retention/recap";

export type RecapPageData = WeeklyRecapSummary & {
  today: string;
  authenticated: boolean;
};

export async function getRecapData(): Promise<RecapPageData> {
  const empty = buildWeeklyRecap({
    entryDates: [],
    today: "1970-01-01",
    checkInsCompleted: 0,
  });

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    return { ...empty, today: "1970-01-01", authenticated: false };
  }

  const today = await userCalendarDate(supabase, user.id);

  const [entriesRes, countRes] = await Promise.all([
    supabase
      .from("mindmap_entries")
      .select("entry_date")
      .eq("user_id", user.id)
      .order("entry_date", { ascending: false })
      .limit(90),
    supabase
      .from("mindmap_entries")
      .select("id", { count: "exact", head: true })
      .eq("user_id", user.id),
  ]);

  const entryDates = (entriesRes.data ?? []).map(
    (e) => e.entry_date as string,
  );
  const summary = buildWeeklyRecap({
    entryDates,
    today,
    checkInsCompleted: countRes.count ?? 0,
  });

  return { ...summary, today, authenticated: true };
}
