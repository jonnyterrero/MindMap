/**
 * Timezone- and DST-correct reminder occurrence math.
 *
 * Weekday convention matches Capacitor / mindmap_reminders.days_of_week:
 * 1 = Sunday … 7 = Saturday. null / empty days = every day.
 *
 * Mirrors public.generate_reminder_occurrences() in migration 034.
 */
import { addCalendarDays, calendarDate, safeTimeZone } from "../local-date";

export type ReminderSchedule = {
  reminderTime: string; // "HH:MM" or "HH:MM:SS"
  daysOfWeek: number[] | null;
  timeZone: string | null | undefined;
};

export type OccurrenceInstant = {
  /** Absolute UTC instant */
  scheduledFor: Date;
  /** Local calendar YYYY-MM-DD in the reminder timezone */
  localDate: string;
  /** 1=Sun … 7=Sat */
  weekday: number;
};

/** Parse "HH:MM" / "HH:MM:SS" → { hour, minute, second }. */
export function parseReminderTime(reminderTime: string): {
  hour: number;
  minute: number;
  second: number;
} {
  const parts = reminderTime.trim().split(":");
  const hour = Number(parts[0]);
  const minute = Number(parts[1] ?? 0);
  const second = Number((parts[2] ?? "0").split(".")[0]);
  if (
    !Number.isInteger(hour) ||
    !Number.isInteger(minute) ||
    !Number.isInteger(second) ||
    hour < 0 ||
    hour > 23 ||
    minute < 0 ||
    minute > 59 ||
    second < 0 ||
    second > 59
  ) {
    throw new Error(`Invalid reminder_time: ${reminderTime}`);
  }
  return { hour, minute, second };
}

/** Offset of `timeZone` at `date`, in milliseconds (positive east of UTC). */
export function getTimeZoneOffsetMs(date: Date, timeZone: string): number {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hourCycle: "h23",
  }).formatToParts(date);
  const map = Object.fromEntries(
    parts.filter((p) => p.type !== "literal").map((p) => [p.type, p.value]),
  );
  const asUtc = Date.UTC(
    Number(map.year),
    Number(map.month) - 1,
    Number(map.day),
    Number(map.hour),
    Number(map.minute),
    Number(map.second),
  );
  return asUtc - date.getTime();
}

/**
 * Convert a wall-clock local time in `timeZone` to a UTC Date.
 * On DST spring-forward gaps, lands on the post-transition offset.
 * On fall-back overlaps, prefers the later (standard-time) interpretation
 * when the first adjustment disagrees — matching AT TIME ZONE behavior
 * for unambiguous resolution after one correction pass.
 */
export function zonedLocalToUtc(
  localDate: string, // YYYY-MM-DD
  hour: number,
  minute: number,
  second: number,
  timeZone: string,
): Date {
  const [y, m, d] = localDate.split("-").map(Number);
  const utcGuess = Date.UTC(y, m - 1, d, hour, minute, second);
  const tz = safeTimeZone(timeZone);
  const offset1 = getTimeZoneOffsetMs(new Date(utcGuess), tz);
  let instant = utcGuess - offset1;
  const offset2 = getTimeZoneOffsetMs(new Date(instant), tz);
  if (offset2 !== offset1) {
    instant = utcGuess - offset2;
  }
  return new Date(instant);
}

/** Weekday 1=Sunday … 7=Saturday for a local calendar date in `timeZone`. */
export function localWeekday(localDate: string, timeZone: string): number {
  // Noon UTC on that Y-M-D is always the same civil day in every zone
  // within ±14h — use zoned conversion at 12:00 local for safety.
  const noon = zonedLocalToUtc(localDate, 12, 0, 0, timeZone);
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: safeTimeZone(timeZone),
    weekday: "short",
  }).formatToParts(noon);
  const wd = parts.find((p) => p.type === "weekday")?.value;
  const map: Record<string, number> = {
    Sun: 1,
    Mon: 2,
    Tue: 3,
    Wed: 4,
    Thu: 5,
    Fri: 6,
    Sat: 7,
  };
  return map[wd ?? ""] ?? 1;
}

function dayMatches(weekday: number, daysOfWeek: number[] | null): boolean {
  if (!daysOfWeek || daysOfWeek.length === 0) return true;
  return daysOfWeek.includes(weekday);
}

/**
 * List occurrence instants for a reminder in [now - grace, now + horizon].
 * Idempotent when used with UNIQUE(reminder_id, scheduled_for).
 */
export function listOccurrences(
  schedule: ReminderSchedule,
  opts: {
    now?: Date;
    horizonHours?: number;
    pastGraceMinutes?: number;
  } = {},
): OccurrenceInstant[] {
  const now = opts.now ?? new Date();
  const horizonHours = opts.horizonHours ?? 48;
  const pastGraceMs = (opts.pastGraceMinutes ?? 15) * 60_000;
  const tz = safeTimeZone(schedule.timeZone);
  const { hour, minute, second } = parseReminderTime(schedule.reminderTime);

  const today = calendarDate(tz, now);
  const dayCount = Math.ceil(horizonHours / 24) + 3;
  const out: OccurrenceInstant[] = [];
  const horizonEnd = now.getTime() + horizonHours * 3_600_000;
  const windowStart = now.getTime() - pastGraceMs;

  for (let i = -1; i <= dayCount; i++) {
    const localDate = addCalendarDays(today, i);
    const weekday = localWeekday(localDate, tz);
    if (!dayMatches(weekday, schedule.daysOfWeek)) continue;

    const scheduledFor = zonedLocalToUtc(localDate, hour, minute, second, tz);
    const t = scheduledFor.getTime();
    if (t < windowStart || t > horizonEnd) continue;

    out.push({ scheduledFor, localDate, weekday });
  }

  out.sort((a, b) => a.scheduledFor.getTime() - b.scheduledFor.getTime());
  return out;
}

/** Soonest occurrence at or after `now` (looks up to 14 local days ahead). */
export function nextTriggerAt(
  schedule: ReminderSchedule,
  now = new Date(),
): Date | null {
  const tz = safeTimeZone(schedule.timeZone);
  const { hour, minute, second } = parseReminderTime(schedule.reminderTime);
  const today = calendarDate(tz, now);

  for (let i = 0; i <= 14; i++) {
    const localDate = addCalendarDays(today, i);
    const weekday = localWeekday(localDate, tz);
    if (!dayMatches(weekday, schedule.daysOfWeek)) continue;
    const scheduledFor = zonedLocalToUtc(localDate, hour, minute, second, tz);
    if (scheduledFor.getTime() >= now.getTime()) return scheduledFor;
  }
  return null;
}
