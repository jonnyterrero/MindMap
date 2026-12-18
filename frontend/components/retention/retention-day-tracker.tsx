"use client";

import { useEffect } from "react";
import { trackRetentionDayIfDue } from "@/app/(app)/home/retention-track-actions";
import {
  retentionDayClientDedupeKey,
  retentionDayForOffset,
} from "@/lib/retention/events";

type Props = {
  /** True when today's check-in already exists. */
  todayDone: boolean;
  /** Calendar days from first check-in to today (null if unknown). */
  daysSinceFirst: number | null;
};

/**
 * Fires privacy-safe D3 / D14 / D30 retention events once per user milestone
 * when Home loads after a same-day check-in (avoids editing today/actions).
 */
export function RetentionDayTracker({ todayDone, daysSinceFirst }: Props) {
  useEffect(() => {
    if (!todayDone || daysSinceFirst == null) return;
    const day = retentionDayForOffset(daysSinceFirst);
    if (day == null) return;

    const key = retentionDayClientDedupeKey(day);
    try {
      if (window.localStorage.getItem(key) === "1") return;
      window.localStorage.setItem(key, "1");
    } catch {
      // Private mode: fall through; the server cookie still dedupes.
    }

    void trackRetentionDayIfDue(daysSinceFirst);
  }, [todayDone, daysSinceFirst]);

  return null;
}
