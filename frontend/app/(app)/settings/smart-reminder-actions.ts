"use server";

import { revalidatePath } from "next/cache";
import { createClient } from "@/lib/supabase-server";
import { RetentionWave2Event } from "@/lib/retention/events";
import { trackRetentionServerEvent } from "@/lib/retention/track-server";
import {
  createReminder,
  getReminders,
  updateReminder,
} from "./reminder-actions";

/**
 * One-tap accept for the smart reminder suggestion.
 * Updates an existing Check-in reminder or creates one at the suggested time.
 */
export async function acceptSmartReminderTime(
  reminderTime: string,
): Promise<{ error: string } | { success: true }> {
  if (!/^\d{2}:\d{2}$/.test(reminderTime)) {
    return { error: "Pick a time." };
  }

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const reminders = await getReminders();
  const checkIn = reminders.find((r) => r.reminder_type === "Check-in");

  if (checkIn) {
    const result = await updateReminder({
      id: checkIn.id,
      title: checkIn.title?.trim() || "Daily check-in",
      reminderType: "Check-in",
      reminderTime,
      daysOfWeek: checkIn.days_of_week,
    });
    if ("error" in result) return { error: result.error };
  } else {
    const result = await createReminder({
      title: "Daily check-in",
      reminderType: "Check-in",
      reminderTime,
      daysOfWeek: null,
    });
    if ("error" in result) return { error: result.error };
  }

  await trackRetentionServerEvent(
    user.id,
    RetentionWave2Event.SmartReminderAccepted,
  );

  revalidatePath("/settings");
  revalidatePath("/home");
  return { success: true };
}
