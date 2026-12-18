"use server";

import { createClient } from "@/lib/supabase-server";
import {
  retentionDayEventName,
  retentionDayForOffset,
} from "@/lib/retention/events";
import { trackRetentionServerEvent } from "@/lib/retention/track-server";

/**
 * Fire D3 / D14 / D30 when Home confirms a same-day check-in at that offset.
 * Empty props only — never PHI.
 */
export async function trackRetentionDayIfDue(
  daysSinceFirst: number,
): Promise<void> {
  const day = retentionDayForOffset(daysSinceFirst);
  if (day == null) return;

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return;

  await trackRetentionServerEvent(user.id, retentionDayEventName(day));
}
