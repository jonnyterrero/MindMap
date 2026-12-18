"use server";

import { cookies } from "next/headers";
import { createClient } from "@/lib/supabase-server";
import {
  retentionDayDedupeCookie,
  retentionDayEventName,
  retentionDayForOffset,
} from "@/lib/retention/events";
import { trackRetentionServerEvent } from "@/lib/retention/track-server";

const DEDUPE_MAX_AGE_SEC = 60 * 60 * 24 * 400;

/**
 * Fire D3 / D14 / D30 when Home confirms a same-day check-in at that offset.
 * Cookie-gated so remounts and revisits do not inflate the event.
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

  const cookieStore = await cookies();
  const cookieName = retentionDayDedupeCookie(day);
  if (cookieStore.get(cookieName)?.value === "1") return;

  await trackRetentionServerEvent(user.id, retentionDayEventName(day));

  cookieStore.set(cookieName, "1", {
    httpOnly: true,
    sameSite: "lax",
    path: "/",
    maxAge: DEDUPE_MAX_AGE_SEC,
  });
}
