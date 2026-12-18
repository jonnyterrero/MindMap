"use server";

import { createClient } from "@/lib/supabase-server";
import { userTimeZone } from "@/lib/user-local-today";
import {
  checkInReminderNeedsCustomization,
  suggestSmartReminderTime,
  type SmartReminderSuggestion,
} from "@/lib/retention/smart-reminder";
import { getReminders } from "./reminder-actions";

export type SmartReminderHomePayload = {
  suggestion: SmartReminderSuggestion | null;
  /** Show on Home only when Check-in reminder is still default / missing. */
  showOnHome: boolean;
};

/**
 * Load a smart reminder suggestion from check-in timestamps + timezone.
 * No journal / PHI fields are selected.
 */
export async function getSmartReminderSuggestion(): Promise<SmartReminderSuggestion | null> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return null;

  const [tz, entriesRes] = await Promise.all([
    userTimeZone(supabase, user.id),
    supabase
      .from("mindmap_entries")
      .select("created_at")
      .eq("user_id", user.id)
      .order("created_at", { ascending: false })
      .limit(90),
  ]);

  const timestamps = (entriesRes.data ?? [])
    .map((row) => row.created_at as string | null)
    .filter((v): v is string => typeof v === "string" && v.length > 0);

  return suggestSmartReminderTime(timestamps, tz);
}

/** Settings + optional Home banner payload. */
export async function getSmartReminderHomePayload(): Promise<SmartReminderHomePayload> {
  const [suggestion, reminders] = await Promise.all([
    getSmartReminderSuggestion(),
    getReminders(),
  ]);

  if (!suggestion) {
    return { suggestion: null, showOnHome: false };
  }

  // Hide if already set to the suggested time.
  const checkIns = reminders.filter((r) => r.reminder_type === "Check-in");
  const alreadySet = checkIns.some(
    (r) => r.is_active && r.reminder_time.slice(0, 5) === suggestion.reminderTime,
  );
  if (alreadySet) {
    return { suggestion: null, showOnHome: false };
  }

  const showOnHome = checkInReminderNeedsCustomization(checkIns);
  return { suggestion, showOnHome };
}
