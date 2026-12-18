"use client";

import { useEffect, useRef } from "react";
import { trackRetentionDayIfDue } from "@/app/(app)/home/retention-track-actions";

type Props = {
  /** True when today's check-in already exists. */
  todayDone: boolean;
  /** Calendar days from first check-in to today (null if unknown). */
  daysSinceFirst: number | null;
};

/**
 * Fires privacy-safe D3 / D14 / D30 retention events once per offset
 * when Home loads after a same-day check-in (avoids editing today/actions).
 */
export function RetentionDayTracker({ todayDone, daysSinceFirst }: Props) {
  const fired = useRef(false);

  useEffect(() => {
    if (fired.current) return;
    if (!todayDone || daysSinceFirst == null) return;
    fired.current = true;
    void trackRetentionDayIfDue(daysSinceFirst);
  }, [todayDone, daysSinceFirst]);

  return null;
}
