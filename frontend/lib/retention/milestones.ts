/**
 * Baseline Milestone Path (Days 1 · 3 · 7 · 10) plus post-baseline markers
 * (14 · 20 · 30). Progress is by check-in count, not calendar days.
 *
 * Clinical safety: Day 3/7 copy only reflects what the user logged and must
 * never claim patterns, diagnoses, or medical conclusions.
 */

export const BASELINE_MILESTONE_DAYS = [1, 3, 7, 10] as const;
export const POST_BASELINE_MARKER_DAYS = [14, 20, 30] as const;
export const ALL_MILESTONE_DAYS = [
  ...BASELINE_MILESTONE_DAYS,
  ...POST_BASELINE_MARKER_DAYS,
] as const;

export type BaselineMilestoneDay = (typeof BASELINE_MILESTONE_DAYS)[number];
export type PostBaselineMarkerDay = (typeof POST_BASELINE_MARKER_DAYS)[number];
export type MilestoneDay = (typeof ALL_MILESTONE_DAYS)[number];

export interface Day7Snapshot {
  /** Check-ins in the rolling past 7 calendar days (including today). */
  checkInsThisWeek: number;
  avgSleepHours: number | null;
  avgSleepQuality: number | null;
}

export interface MilestoneContent {
  day: MilestoneDay;
  /** Short path label, e.g. "Day 3". */
  pathLabel: string;
  /** Headline shown when this milestone is current / just reached. */
  title: string;
  /** Body copy — calm, non-clinical, no guilt language. */
  body: string;
  kind: "baseline" | "post_baseline";
}

export interface MilestonePathState {
  checkInsCompleted: number;
  /** Next unfinished milestone (baseline or post-baseline), if any. */
  nextMilestone: MilestoneDay | null;
  nextMilestoneLabel: string;
  /** True once check-in count ≥ 10. */
  baselineUnlocked: boolean;
  /** Milestone equal to current count, if any (for payoff screens). */
  justReached: MilestoneDay | null;
  steps: Array<{
    day: MilestoneDay;
    pathLabel: string;
    reached: boolean;
    current: boolean;
    kind: "baseline" | "post_baseline";
  }>;
}

const SNAPSHOT_DISCLAIMER =
  "a snapshot of what you logged, not a pattern or medical conclusion";

export function isMilestoneDay(n: number): n is MilestoneDay {
  return (ALL_MILESTONE_DAYS as readonly number[]).includes(n);
}

export function formatSleepHours(hours: number | null): string {
  if (hours == null || !Number.isFinite(hours)) return "—";
  return `${hours.toFixed(1)}h`;
}

export function formatSleepQuality(quality: number | null): string {
  if (quality == null || !Number.isFinite(quality)) return "—";
  return `${quality.toFixed(1)}/5`;
}

/** Build Day-7 body from the user's own logged sleep (no clinical claims). */
export function day7SnapshotBody(snapshot: Day7Snapshot): string {
  const hours = formatSleepHours(snapshot.avgSleepHours);
  const quality = formatSleepQuality(snapshot.avgSleepQuality);
  return (
    `This week you logged ${snapshot.checkInsThisWeek} check-in` +
    `${snapshot.checkInsThisWeek === 1 ? "" : "s"}. ` +
    `Average sleep: ${hours}, quality ${quality}. ` +
    `This is ${SNAPSHOT_DISCLAIMER}.`
  );
}

export function milestoneContent(
  day: MilestoneDay,
  snapshot?: Day7Snapshot | null,
): MilestoneContent {
  const pathLabel = `Day ${day}`;
  switch (day) {
    case 1:
      return {
        day,
        pathLabel,
        title: "Your baseline has started",
        body: "Day 1 is complete. Small, steady check-ins build your baseline.",
        kind: "baseline",
      };
    case 3:
      return {
        day,
        pathLabel,
        title: "You've checked in 3 days.",
        body: "A brief rhythm note — just what you've logged so far, nothing more.",
        kind: "baseline",
      };
    case 7:
      return {
        day,
        pathLabel,
        title: "A weekly look at your logs",
        body: snapshot
          ? day7SnapshotBody(snapshot)
          : `You've checked in 7 days. This is ${SNAPSHOT_DISCLAIMER}.`,
        kind: "baseline",
      };
    case 10:
      return {
        day,
        pathLabel,
        title: "Your Baseline Report is ready",
        body: "Ten check-ins complete — open your Baseline Report anytime.",
        kind: "baseline",
      };
    case 14:
      return {
        day,
        pathLabel,
        title: "Day 14",
        body: "You're past baseline — keep checking in at your own pace.",
        kind: "post_baseline",
      };
    case 20:
      return {
        day,
        pathLabel,
        title: "Day 20",
        body: "Twenty check-ins logged. Your reports stay ready when you are.",
        kind: "post_baseline",
      };
    case 30:
      return {
        day,
        pathLabel,
        title: "Day 30",
        body: "Thirty check-ins — a full guided-plan stretch. Well done showing up.",
        kind: "post_baseline",
      };
  }
}

/**
 * Path state for Home / locked Baseline / post-check-in payoff.
 * `checkInsCompleted` is distinct check-in days completed so far.
 */
export function getMilestonePathState(
  checkInsCompleted: number,
): MilestonePathState {
  const completed = Math.max(0, Math.floor(checkInsCompleted));
  const justReached = isMilestoneDay(completed) ? completed : null;

  const nextMilestone =
    ALL_MILESTONE_DAYS.find((d) => d > completed) ?? null;

  const steps = ALL_MILESTONE_DAYS.map((day) => {
    const reached = completed >= day;
    return {
      day,
      pathLabel: `Day ${day}`,
      reached,
      current:
        justReached === day || (!reached && nextMilestone === day),
      kind:
        (BASELINE_MILESTONE_DAYS as readonly number[]).includes(day)
          ? ("baseline" as const)
          : ("post_baseline" as const),
    };
  });

  return {
    checkInsCompleted: completed,
    nextMilestone,
    nextMilestoneLabel: nextMilestone
      ? `Next: Day ${nextMilestone}`
      : "All milestones reached",
    baselineUnlocked: completed >= 10,
    justReached,
    steps,
  };
}

/** Human label for a check-in card id (names only — never values). */
export function checkInCardLabel(cardId: string): string {
  switch (cardId) {
    case "sleep":
      return "Sleep";
    case "mood":
      return "Mood";
    case "focus":
      return "Focus";
    case "migraine":
      return "Migraine / symptoms";
    case "medication":
      return "Medication";
    case "routines":
      return "Routines";
    case "journal":
      return "Reflection";
    default:
      return cardId;
  }
}

export { SNAPSHOT_DISCLAIMER };
