/**
 * Smart reminder timing from check-in timestamps only.
 *
 * Uses created_at wall-clock time in the user's timezone — never journal text,
 * scores, or other PHI. Requires ≥5 check-ins before suggesting.
 */

import { safeTimeZone } from "../local-date";

export const SMART_REMINDER_MIN_CHECKINS = 5;

/** Default Check-in reminder time shipped in Settings quick-add. */
export const DEFAULT_CHECKIN_REMINDER_TIME = "20:00";

export interface SmartReminderSuggestion {
  /** Local wall-clock "HH:MM" for mindmap_reminders.reminder_time. */
  reminderTime: string;
  /** Median local hour 0–23 (before minute rounding display). */
  medianHour: number;
  /** Calm one-line suggestion for Settings / Home. */
  promptLine: string;
  /** Display time like "8:30 PM". */
  displayTime: string;
}

/**
 * Local minutes-since-midnight for an ISO timestamptz in `timeZone`.
 * Returns null when the instant cannot be parsed.
 */
export function localMinutesSinceMidnight(
  isoTimestamp: string,
  timeZone: string | null | undefined,
): number | null {
  const date = new Date(isoTimestamp);
  if (Number.isNaN(date.getTime())) return null;

  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: safeTimeZone(timeZone),
    hour: "numeric",
    minute: "numeric",
    hourCycle: "h23",
  }).formatToParts(date);

  const hourRaw = parts.find((p) => p.type === "hour")?.value;
  const minuteRaw = parts.find((p) => p.type === "minute")?.value;
  if (hourRaw == null || minuteRaw == null) return null;

  let hour = Number(hourRaw);
  const minute = Number(minuteRaw);
  if (!Number.isFinite(hour) || !Number.isFinite(minute)) return null;
  // Some engines emit "24" for midnight under h23 — normalize.
  if (hour === 24) hour = 0;
  if (hour < 0 || hour > 23 || minute < 0 || minute > 59) return null;
  return hour * 60 + minute;
}

/** Median of a numeric list. Returns null for an empty list. */
export function medianNumber(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid]!;
  return (sorted[mid - 1]! + sorted[mid]!) / 2;
}

/** Round minutes-since-midnight to the nearest 15 minutes (0–1439). */
export function roundToQuarterHour(minutes: number): number {
  const rounded = Math.round(minutes / 15) * 15;
  if (rounded >= 24 * 60) return 0;
  if (rounded < 0) return 0;
  return rounded;
}

export function minutesToReminderTime(minutes: number): string {
  const clamped = ((Math.floor(minutes) % (24 * 60)) + 24 * 60) % (24 * 60);
  const h = Math.floor(clamped / 60);
  const m = clamped % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}

export function formatDisplayTime(reminderTime: string): string {
  const match = /^(\d{2}):(\d{2})$/.exec(reminderTime);
  if (!match) return reminderTime;
  let h = Number(match[1]);
  const m = Number(match[2]);
  const suffix = h >= 12 ? "PM" : "AM";
  h = h % 12;
  if (h === 0) h = 12;
  return m === 0 ? `${h}:00 ${suffix}` : `${h}:${String(m).padStart(2, "0")} ${suffix}`;
}

/**
 * Compute a calm reminder suggestion from check-in `created_at` values only.
 * Returns null when fewer than {@link SMART_REMINDER_MIN_CHECKINS} usable timestamps.
 */
export function suggestSmartReminderTime(
  createdAtTimestamps: string[],
  timeZone: string | null | undefined,
): SmartReminderSuggestion | null {
  const minutes = createdAtTimestamps
    .map((ts) => localMinutesSinceMidnight(ts, timeZone))
    .filter((v): v is number => v != null);

  if (minutes.length < SMART_REMINDER_MIN_CHECKINS) return null;

  const median = medianNumber(minutes);
  if (median == null) return null;

  const rounded = roundToQuarterHour(median);
  const reminderTime = minutesToReminderTime(rounded);
  const displayTime = formatDisplayTime(reminderTime);
  const medianHour = Math.floor(rounded / 60);

  return {
    reminderTime,
    medianHour,
    displayTime,
    promptLine: `You usually check in around ${displayTime} — want your gentle reminder then?`,
  };
}

/**
 * True when the user has not customized a Check-in reminder yet
 * (none, or still on the product default 20:00).
 */
export function checkInReminderNeedsCustomization(
  checkInReminders: Array<{ reminder_time: string; is_active: boolean }>,
): boolean {
  const active = checkInReminders.filter((r) => r.is_active);
  if (active.length === 0) return true;
  return active.every((r) => r.reminder_time.slice(0, 5) === DEFAULT_CHECKIN_REMINDER_TIME);
}

/** Prefer an active Check-in reminder; otherwise reuse a disabled one. */
export function pickCheckInReminderForAccept<
  T extends { reminder_type: string; is_active: boolean },
>(reminders: T[]): T | null {
  const checkIns = reminders.filter((r) => r.reminder_type === "Check-in");
  return checkIns.find((r) => r.is_active) ?? checkIns[0] ?? null;
}
