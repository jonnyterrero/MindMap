"use server";

import { revalidatePath } from "next/cache";
import { createClient } from "@/lib/supabase-server";
import type { ReminderRow } from "@/lib/notifications";
import { RetentionWave2Event } from "@/lib/retention/events";
import { pickCheckInReminderForAccept } from "@/lib/retention/smart-reminder";
import { trackRetentionServerEvent } from "@/lib/retention/track-server";
import {
  createReminder,
  getReminders,
  setReminderActive,
  updateReminder,
} from "./reminder-actions";

/**
 * One-tap accept for the smart reminder suggestion.
 * Updates an existing Check-in reminder (and re-enables it if it was off)
 * or creates one at the suggested time. Returns the updated list so the
 * client can refresh UI and device schedules.
 */
export async function acceptSmartReminderTime(
  reminderTime: string,
): Promise<{ error: string } | { reminders: ReminderRow[] }> {
  if (!/^\d{2}:\d{2}$/.test(reminderTime)) {
    return { error: "Pick a time." };
  }

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const reminders = await getReminders();
  const checkIn = pickCheckInReminderForAccept(reminders);

  if (checkIn) {
    const result = await updateReminder({
      id: checkIn.id,
      title: checkIn.title?.trim() || "Daily check-in",
      reminderType: "Check-in",
      reminderTime,
      daysOfWeek: checkIn.days_of_week,
    });
    if ("error" in result) return { error: result.error };

    if (!checkIn.is_active) {
      const activated = await setReminderActive(checkIn.id, true);
      if ("error" in activated) return { error: activated.error };
      await trackRetentionServerEvent(
        user.id,
        RetentionWave2Event.SmartReminderAccepted,
      );
      revalidatePath("/settings");
      revalidatePath("/home");
      return { reminders: activated.reminders };
    }

    await trackRetentionServerEvent(
      user.id,
      RetentionWave2Event.SmartReminderAccepted,
    );
    revalidatePath("/settings");
    revalidatePath("/home");
    return { reminders: result.reminders };
  }

  const result = await createReminder({
    title: "Daily check-in",
    reminderType: "Check-in",
    reminderTime,
    daysOfWeek: null,
  });
  if ("error" in result) return { error: result.error };

  await trackRetentionServerEvent(
    user.id,
    RetentionWave2Event.SmartReminderAccepted,
  );

  revalidatePath("/settings");
  revalidatePath("/home");
  return { reminders: result.reminders };
}
