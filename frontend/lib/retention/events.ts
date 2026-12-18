/**
 * Privacy-safe retention analytics for wave 2 (D3 / D14 / D30 + recap / smart reminder).
 *
 * Lives here — not in analytics-events.ts — to avoid merge conflicts with Growth PR #2.
 * Payloads are always empty / non-PHI. Event name strings match the product catalog.
 */

import type { AnalyticsEventName, AnalyticsProps } from "@/lib/analytics-events";

/** Wave-2 retention event names (string literals until Growth merges them into the catalog). */
export const RetentionWave2Event = {
  CheckinRetainedD3: "checkin_retained_d3",
  CheckinRetainedD14: "checkin_retained_d14",
  CheckinRetainedD30: "checkin_retained_d30",
  RecapViewed: "recap_viewed",
  SmartReminderAccepted: "smart_reminder_accepted",
} as const;

export type RetentionWave2EventName =
  (typeof RetentionWave2Event)[keyof typeof RetentionWave2Event];

export const RETENTION_DAY_OFFSETS = [3, 14, 30] as const;
export type RetentionDayOffset = (typeof RETENTION_DAY_OFFSETS)[number];

/** Empty props — day offset lives in the event name; never attach PHI. */
export function retentionWave2Props(): AnalyticsProps {
  return {};
}

export function retentionDayEventName(
  day: RetentionDayOffset,
): RetentionWave2EventName {
  switch (day) {
    case 3:
      return RetentionWave2Event.CheckinRetainedD3;
    case 14:
      return RetentionWave2Event.CheckinRetainedD14;
    case 30:
      return RetentionWave2Event.CheckinRetainedD30;
  }
}

/** Map calendar days-since-first to a wave-2 retention day event, if any. */
export function retentionDayForOffset(
  daysSinceFirst: number | null | undefined,
): RetentionDayOffset | null {
  if (daysSinceFirst == null || !Number.isFinite(daysSinceFirst)) return null;
  const day = Math.floor(daysSinceFirst);
  if ((RETENTION_DAY_OFFSETS as readonly number[]).includes(day)) {
    return day as RetentionDayOffset;
  }
  return null;
}

/**
 * Cast to the closed AnalyticsEventName union until Growth PR lands these names
 * in analytics-events.ts. Safe: PostHog accepts arbitrary event strings.
 */
export function asAnalyticsEventName(
  event: RetentionWave2EventName,
): AnalyticsEventName {
  return event as AnalyticsEventName;
}

/** Client localStorage key so D3/D14/D30 fire once per user browser, not per Home mount. */
export function retentionDayClientDedupeKey(day: RetentionDayOffset): string {
  return `mindmap.retention-day.d${day}`;
}

/** HttpOnly cookie used by the server action as a second dedupe gate. */
export function retentionDayDedupeCookie(day: RetentionDayOffset): string {
  return `mm_ret_d${day}`;
}
