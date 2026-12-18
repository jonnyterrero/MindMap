// Plain (non-"use server") module: shared constants/types for onboarding.
// A "use server" file may only export async functions, so these live here.

export const FOCUS_OPTIONS = [
  "migraine",
  "anxiety",
  "adhd",
  "mood",
  "sleep",
  "medication",
] as const;

export const CHECKIN_CARDS = [
  "sleep",
  "mood",
  "focus",
  "migraine",
  "medication",
  "routines",
  "journal",
] as const;

export type FocusOption = (typeof FOCUS_OPTIONS)[number];
export type CheckinCard = (typeof CHECKIN_CARDS)[number];

/** Always-on lean core so a brand-new check-in stays under ~90 seconds. */
export const CORE_CHECKIN_CARDS: readonly CheckinCard[] = ["sleep", "mood"];

/**
 * Default daily-check-in cards for a chosen focus.
 * Keeps the first day fast: sleep + mood + at most one focus-specific card.
 * Journal / routines stay off unless the user opts in (Settings or this step).
 */
export function defaultCardsForFocus(focus: FocusOption | null): CheckinCard[] {
  const selected = new Set<CheckinCard>(CORE_CHECKIN_CARDS);
  switch (focus) {
    case "migraine":
      selected.add("migraine");
      break;
    case "adhd":
      selected.add("focus");
      break;
    case "medication":
      selected.add("medication");
      break;
    case "anxiety":
    case "mood":
    case "sleep":
    case null:
      break;
  }
  return CHECKIN_CARDS.filter((c) => selected.has(c));
}
