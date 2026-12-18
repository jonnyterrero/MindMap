/**
 * Pure eligibility helpers for retention emails (lapse nudge + weekly recap).
 * Kept free of I/O so unit tests can cover send-once windows without a DB.
 */

import { addCalendarDays, calendarDaysBetween } from "../local-date";
import type { RetentionEmailKind } from "./email-copy";

/** Lapse nudge: last check-in was 3–13 days ago (stop at 14+ inactive). */
export const LAPSE_MIN_DAYS = 3;
export const LAPSE_MAX_DAYS = 13;

export interface LapseEligibility {
  eligible: boolean;
  kind: "lapse_nudge";
  /** Last check-in date — send-once key for this lapse. */
  lapseAnchorDate: string | null;
  daysSinceLastCheckIn: number | null;
  reason: string;
}

export interface WeeklyRecapEligibility {
  eligible: boolean;
  kind: "weekly_recap";
  /** Monday (YYYY-MM-DD) of the week being recapped — send-once key. */
  periodStart: string | null;
  checkInsInPast7: number;
  reason: string;
}

/**
 * Monday on or before `today` in calendar space (YYYY-MM-DD).
 * Weekday: 0=Sun … 6=Sat via UTC date parts (same as consistency helpers).
 */
export function mondayOnOrBefore(today: string): string {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(today);
  if (!match) return today;
  const utc = new Date(
    Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])),
  );
  const day = utc.getUTCDay(); // 0=Sun
  const offsetToMonday = day === 0 ? -6 : 1 - day;
  return addCalendarDays(today, offsetToMonday);
}

export function isCalendarMonday(today: string): boolean {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(today);
  if (!match) return false;
  const utc = new Date(
    Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])),
  );
  return utc.getUTCDay() === 1;
}

export function evaluateLapseNudge(input: {
  emailOptIn: boolean;
  lastCheckInDate: string | null;
  today: string;
  /** True when a log row already exists for this (user, lapse_anchor_date). */
  alreadySentForAnchor: boolean;
}): LapseEligibility {
  const kind = "lapse_nudge" as const;
  if (!input.emailOptIn) {
    return {
      eligible: false,
      kind,
      lapseAnchorDate: null,
      daysSinceLastCheckIn: null,
      reason: "not_opted_in",
    };
  }
  if (!input.lastCheckInDate) {
    return {
      eligible: false,
      kind,
      lapseAnchorDate: null,
      daysSinceLastCheckIn: null,
      reason: "no_check_ins",
    };
  }
  const days = calendarDaysBetween(input.lastCheckInDate, input.today);
  if (days == null) {
    return {
      eligible: false,
      kind,
      lapseAnchorDate: null,
      daysSinceLastCheckIn: null,
      reason: "invalid_dates",
    };
  }
  if (days < LAPSE_MIN_DAYS) {
    return {
      eligible: false,
      kind,
      lapseAnchorDate: input.lastCheckInDate,
      daysSinceLastCheckIn: days,
      reason: "too_recent",
    };
  }
  if (days > LAPSE_MAX_DAYS) {
    return {
      eligible: false,
      kind,
      lapseAnchorDate: input.lastCheckInDate,
      daysSinceLastCheckIn: days,
      reason: "inactive_past_window",
    };
  }
  if (input.alreadySentForAnchor) {
    return {
      eligible: false,
      kind,
      lapseAnchorDate: input.lastCheckInDate,
      daysSinceLastCheckIn: days,
      reason: "already_sent",
    };
  }
  return {
    eligible: true,
    kind,
    lapseAnchorDate: input.lastCheckInDate,
    daysSinceLastCheckIn: days,
    reason: "eligible",
  };
}

export function evaluateWeeklyRecap(input: {
  emailOptIn: boolean;
  today: string;
  /** Entry dates (YYYY-MM-DD) to count in the past 7 days. */
  entryDates: string[];
  alreadySentForPeriod: boolean;
}): WeeklyRecapEligibility {
  const kind = "weekly_recap" as const;
  const periodStart = mondayOnOrBefore(input.today);

  if (!input.emailOptIn) {
    return {
      eligible: false,
      kind,
      periodStart,
      checkInsInPast7: 0,
      reason: "not_opted_in",
    };
  }
  if (!isCalendarMonday(input.today)) {
    return {
      eligible: false,
      kind,
      periodStart,
      checkInsInPast7: 0,
      reason: "not_monday",
    };
  }

  const windowStart = addCalendarDays(input.today, -6);
  const set = new Set(input.entryDates);
  let checkInsInPast7 = 0;
  for (let i = 0; i < 7; i++) {
    if (set.has(addCalendarDays(input.today, -i))) checkInsInPast7 += 1;
  }
  // windowStart kept for clarity / future filters
  void windowStart;

  if (checkInsInPast7 < 1) {
    return {
      eligible: false,
      kind,
      periodStart,
      checkInsInPast7,
      reason: "no_check_ins_this_week",
    };
  }
  if (input.alreadySentForPeriod) {
    return {
      eligible: false,
      kind,
      periodStart,
      checkInsInPast7,
      reason: "already_sent",
    };
  }
  return {
    eligible: true,
    kind,
    periodStart,
    checkInsInPast7,
    reason: "eligible",
  };
}

export type RetentionClaim =
  | { kind: "lapse_nudge"; lapseAnchorDate: string }
  | { kind: "weekly_recap"; periodStart: string };

export function claimKey(claim: RetentionClaim): string {
  if (claim.kind === "lapse_nudge") {
    return `${claim.kind}:${claim.lapseAnchorDate}`;
  }
  return `${claim.kind}:${claim.periodStart}`;
}

export type { RetentionEmailKind };
