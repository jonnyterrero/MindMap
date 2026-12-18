/**
 * Weekly in-app rhythm recap helpers (Days 10–30 habit loop).
 *
 * Privacy-safe: check-in day counts and plan phase only — never scores or notes.
 */

import { getPlanProgress, type PlanProgress } from "../guided-plan";
import {
  computeConsistency,
  type ConsistencySummary,
} from "./consistency";

/** Phase milestones called out on the weekly recap (guided-plan boundaries). */
export const RECAP_PHASE_MILESTONES = [14, 21, 30] as const;
export type RecapPhaseMilestone = (typeof RECAP_PHASE_MILESTONES)[number];

export interface RecapPhaseProgress {
  milestones: Array<{
    day: RecapPhaseMilestone;
    label: string;
    reached: boolean;
    current: boolean;
  }>;
  /** Short calm line about where the user is in the 14 / 21 / 30 arc. */
  progressLine: string;
}

export interface WeeklyRecapSummary {
  consistency: ConsistencySummary;
  plan: PlanProgress;
  phase: RecapPhaseProgress;
  /** Optional next-week intention — never required. */
  intentionPrompt: string;
}

export function computeRecapPhaseProgress(
  checkInsCompleted: number,
): RecapPhaseProgress {
  const completed = Math.max(0, Math.floor(checkInsCompleted));
  const next =
    RECAP_PHASE_MILESTONES.find((d) => d > completed) ?? null;

  const milestones = RECAP_PHASE_MILESTONES.map((day) => {
    const reached = completed >= day;
    return {
      day,
      label: `Day ${day}`,
      reached,
      current: !reached && next === day,
    };
  });

  let progressLine: string;
  if (completed >= 30) {
    progressLine = "You've reached the Day 30 guided-plan stretch — keep going at your pace.";
  } else if (next != null) {
    const remaining = next - completed;
    progressLine =
      remaining === 1
        ? `One more check-in toward Day ${next}.`
        : `${remaining} check-ins toward Day ${next}.`;
  } else {
    progressLine = "Keep checking in at your own pace.";
  }

  return { milestones, progressLine };
}

export function buildWeeklyRecap(input: {
  entryDates: string[];
  today: string;
  checkInsCompleted: number;
}): WeeklyRecapSummary {
  const consistency = computeConsistency(input.entryDates, input.today);
  const plan = getPlanProgress(input.checkInsCompleted);
  const phase = computeRecapPhaseProgress(input.checkInsCompleted);

  return {
    consistency,
    plan,
    phase,
    intentionPrompt:
      "Optional: one gentle intention for next week — only if it feels useful.",
  };
}
