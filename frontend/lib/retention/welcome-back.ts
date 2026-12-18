/**
 * Gentle welcome-back after a lapse (≥3 calendar days since prior check-in).
 *
 * Calm, non-guilt copy only — never "broken", "failed", "missed streak", or "lost".
 */

import { calendarDaysBetween } from "../local-date";

export const WELCOME_BACK_MIN_LAPSE_DAYS = 3;

export const WELCOME_BACK_HEADLINE = "Good to see you";
export const WELCOME_BACK_BODY =
  "Picking right back up — your gentle rhythm is still yours.";

export interface WelcomeBackState {
  /** True when the gap since the prior check-in day is ≥ 3. */
  show: boolean;
  /** Whole calendar days since the most recent prior check-in (excluding today). */
  daysSincePrior: number | null;
  headline: string;
  body: string;
}

/**
 * Detect a calm welcome-back moment.
 *
 * `entryDates` are YYYY-MM-DD check-in days. When today already has a check-in,
 * the prior day is the next-most-recent date; otherwise the most recent date
 * overall is the prior check-in.
 */
export function computeWelcomeBack(
  entryDates: string[],
  today: string,
): WelcomeBackState {
  const unique = [...new Set(entryDates.filter(Boolean))].sort();
  if (unique.length === 0) {
    return {
      show: false,
      daysSincePrior: null,
      headline: WELCOME_BACK_HEADLINE,
      body: WELCOME_BACK_BODY,
    };
  }

  const hasToday = unique.includes(today);
  const prior = hasToday
    ? unique.filter((d) => d < today).at(-1)
    : unique.at(-1);

  if (!prior) {
    return {
      show: false,
      daysSincePrior: null,
      headline: WELCOME_BACK_HEADLINE,
      body: WELCOME_BACK_BODY,
    };
  }

  const days = calendarDaysBetween(prior, today);
  if (days == null || days < WELCOME_BACK_MIN_LAPSE_DAYS) {
    return {
      show: false,
      daysSincePrior: days,
      headline: WELCOME_BACK_HEADLINE,
      body: WELCOME_BACK_BODY,
    };
  }

  return {
    show: true,
    daysSincePrior: days,
    headline: WELCOME_BACK_HEADLINE,
    body: WELCOME_BACK_BODY,
  };
}
