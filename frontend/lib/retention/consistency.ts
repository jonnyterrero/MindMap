/**
 * Gentle consistency tracker.
 *
 * Replaces streak language with a rolling 7-day check-in count and a calm
 * status line. One weekday miss per rolling window is a grace day; weekend
 * gaps never consume grace and never end the gentle run. A second weekday
 * miss ends the run silently — UI only shows the 7-day count (no reset copy).
 */

import { addCalendarDays } from "../local-date";

const ISO_DATE = /^(\d{4})-(\d{2})-(\d{2})$/;

export interface ConsistencySummary {
  /** Distinct check-in days in the rolling window ending today (0–7). */
  checkedInLast7: number;
  /** Primary user-facing line, e.g. "Checked in 5 of the last 7 days". */
  countLine: string;
  /** Supportive secondary line — never guilt or streak language. */
  statusLine: string;
  /** True while weekday misses in the window are ≤ 1 (grace included). */
  gentleRunActive: boolean;
  /** True when exactly one weekday miss has used the grace day. */
  graceUsed: boolean;
}

/** UTC weekday for a YYYY-MM-DD (0=Sun … 6=Sat). */
export function calendarWeekday(isoDate: string): number {
  const match = ISO_DATE.exec(isoDate);
  if (!match) return -1;
  return new Date(
    Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])),
  ).getUTCDay();
}

export function isWeekendDate(isoDate: string): boolean {
  const day = calendarWeekday(isoDate);
  return day === 0 || day === 6;
}

function statusFor(input: {
  checkedInLast7: number;
  gentleRunActive: boolean;
  graceUsed: boolean;
}): string {
  if (input.checkedInLast7 === 0) {
    return "Whenever you're ready — a short check-in is waiting.";
  }
  if (input.gentleRunActive && !input.graceUsed) {
    return "A calm rhythm this week.";
  }
  if (input.gentleRunActive && input.graceUsed) {
    return "One flexible day this week — still showing up.";
  }
  // Run ended silently: never announce a reset.
  return "Every check-in counts. Keep going at your pace.";
}

/**
 * Summarize the rolling 7-day window ending on `today` (YYYY-MM-DD).
 *
 * Today without a check-in does not consume grace yet (the day is still open).
 * Weekend gaps never consume grace and never end the gentle run.
 */
export function computeConsistency(
  entryDates: string[],
  today: string,
): ConsistencySummary {
  const set = new Set(entryDates);
  let checkedInLast7 = 0;
  let weekdayMisses = 0;

  for (let i = 0; i < 7; i++) {
    const day = addCalendarDays(today, -i);
    const checked = set.has(day);
    if (checked) {
      checkedInLast7 += 1;
      continue;
    }
    // Open today: do not treat as a miss until the calendar day closes.
    if (i === 0) continue;
    if (isWeekendDate(day)) continue;
    weekdayMisses += 1;
  }

  const gentleRunActive = weekdayMisses <= 1;
  const graceUsed = weekdayMisses === 1;
  const countLine = `Checked in ${checkedInLast7} of the last 7 days`;

  return {
    checkedInLast7,
    countLine,
    statusLine: statusFor({ checkedInLast7, gentleRunActive, graceUsed }),
    gentleRunActive,
    graceUsed,
  };
}
