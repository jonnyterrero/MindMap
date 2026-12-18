import { BASELINE_DAYS } from "./guided-plan";

type EntryRow = Record<string, unknown>;

export type InsightResult = {
  insight_type: string;
  risk_level: string;
  score: number;
  reasons: string[];
  signals: Record<string, unknown>;
  recommendation: string | null;
};

/**
 * Guardrail: require a full 10-day baseline before an insight shows a scored
 * rating. One noisy day must not produce a "high risk" banner in a wellness
 * app — below the threshold the insight stays "unknown" with encouraging,
 * non-medical progress copy.
 */
export const INSIGHT_MIN_ENTRIES = {
  migraine_risk: BASELINE_DAYS,
  mood_trend: BASELINE_DAYS,
} as const;

/** How many distinct evidence factors are required before moderate / high fire. */
export const INSIGHT_EVIDENCE_GATES = {
  migraine_moderate_min_factors: 2,
  migraine_high_min_factors: 3,
  mood_moderate_min_factors: 2,
  mood_concerning_min_factors: 2,
} as const;

export type InsightFeedbackSignal = {
  insight_type: string;
  helpful: boolean;
};

/**
 * If the latest feedback for this insight type is "not helpful", suppress a
 * scored rating on the next generate pass (keeps unknown + honest copy).
 * Helpful votes (or no feedback) leave generation unchanged.
 */
export function isInsightTypeSuppressedByFeedback(
  insightType: string,
  feedback: InsightFeedbackSignal[],
): boolean {
  const relevant = feedback.filter((f) => f.insight_type === insightType);
  if (relevant.length === 0) return false;
  // Caller should pass newest-first; take the most recent signal for this type.
  return relevant[0]?.helpful === false;
}

export function applyInsightFeedbackGate(
  insight: InsightResult,
  feedback: InsightFeedbackSignal[],
): InsightResult {
  if (!isInsightTypeSuppressedByFeedback(insight.insight_type, feedback)) {
    return insight;
  }
  if (insight.risk_level === "unknown") return insight;

  return {
    ...insight,
    risk_level: "unknown",
    score: 0,
    reasons: [
      "You marked a similar insight as not helpful, so we’re holding scored patterns for now.",
    ],
    signals: {
      ...insight.signals,
      suppressed_by_feedback: true,
      prior_risk_level: insight.risk_level,
      prior_score: insight.score,
    },
    recommendation:
      "Keep checking in as usual. When you’re ready, refresh insights — feedback helps us stay cautious, not clinical.",
  };
}

function notEnoughData(
  insight_type: keyof typeof INSIGHT_MIN_ENTRIES,
  entryCount: number,
): InsightResult {
  const needed = INSIGHT_MIN_ENTRIES[insight_type];
  const remaining = Math.max(0, needed - entryCount);
  const dayLabel =
    entryCount <= 0
      ? `Day 0 of ${needed}`
      : `Day ${Math.min(entryCount, needed)} of ${needed}`;

  return {
    insight_type,
    risk_level: "unknown",
    score: 0,
    reasons: [
      entryCount <= 0
        ? `Not enough check-ins yet — ${dayLabel}. A short daily check-in builds your private baseline.`
        : `${dayLabel} baseline — patterns unlock after ${needed} check-in days.`,
    ],
    signals: {
      entry_count: entryCount,
      min_entries: needed,
      baseline_days: BASELINE_DAYS,
      remaining_days: remaining,
    },
    recommendation:
      remaining > 0
        ? `You’re building a ${needed}-day baseline. ${remaining} more check-in${remaining === 1 ? "" : "s"} unlocks this pattern view — never a diagnosis.`
        : `Keep logging steady check-ins. MindMap only surfaces patterns from your own data, never medical advice.`,
  };
}

type MigraineFactor = {
  points: number;
  reason: string;
  signalKey: string;
  signalValue: unknown;
};

function collectMigraineFactors(entries: EntryRow[]): MigraineFactor[] {
  const factors: MigraineFactor[] = [];
  const latest = entries[0];
  const sleepMinutes = (latest.sleep_minutes as number) ?? 480;
  const sleepHrs = sleepMinutes / 60;
  const anxiety = (latest.anxiety as number) ?? 0;
  const depression = (latest.depression as number) ?? 0;

  if (sleepHrs < 6) {
    factors.push({
      points: 30,
      reason: `Sleep was only ${sleepHrs.toFixed(1)}h (< 6h)`,
      signalKey: "sleep_hours",
      signalValue: sleepHrs,
    });
  } else if (sleepHrs < 7) {
    factors.push({
      points: 15,
      reason: `Sleep was ${sleepHrs.toFixed(1)}h (< 7h)`,
      signalKey: "sleep_hours",
      signalValue: sleepHrs,
    });
  }

  if (anxiety >= 7) {
    factors.push({
      points: 25,
      reason: `Anxiety is high (${anxiety}/10)`,
      signalKey: "anxiety",
      signalValue: anxiety,
    });
  } else if (anxiety >= 5) {
    factors.push({
      points: 10,
      reason: `Anxiety is moderate (${anxiety}/10)`,
      signalKey: "anxiety",
      signalValue: anxiety,
    });
  }

  if (depression >= 7) {
    factors.push({
      points: 15,
      reason: `Depression is elevated (${depression}/10)`,
      signalKey: "depression",
      signalValue: depression,
    });
  }

  const recentMigraines = entries
    .slice(0, 7)
    .filter((e) => e.migraine === true).length;
  if (recentMigraines >= 3) {
    factors.push({
      points: 30,
      reason: `${recentMigraines} migraine days in the last 7 check-ins`,
      signalKey: "recent_migraines",
      signalValue: recentMigraines,
    });
  } else if (recentMigraines >= 2) {
    // Require at least 2 recent migraine days — a single day is too noisy alone.
    factors.push({
      points: 10,
      reason: `${recentMigraines} migraine days in the last 7 check-ins`,
      signalKey: "recent_migraines",
      signalValue: recentMigraines,
    });
  }

  const sleepWindow = entries
    .slice(0, 7)
    .map((e) => (e.sleep_minutes as number) ?? null)
    .filter((s): s is number => s !== null);
  if (sleepWindow.length >= 5) {
    const sleepVariance = computeSleepVariance(
      sleepWindow.map((m) => ({ sleep_minutes: m })),
    );
    if (sleepVariance > 90) {
      factors.push({
        points: 15,
        reason: "Sleep schedule looks irregular across recent check-ins",
        signalKey: "sleep_variance_minutes",
        signalValue: Math.round(sleepVariance),
      });
    }
  }

  return factors;
}

export function computeMigraineRisk(entries: EntryRow[]): InsightResult {
  if (entries.length < INSIGHT_MIN_ENTRIES.migraine_risk) {
    return notEnoughData("migraine_risk", entries.length);
  }

  const factors = collectMigraineFactors(entries);
  const reasons = factors.map((f) => f.reason);
  const signals: Record<string, unknown> = {
    evidence_factor_count: factors.length,
    entry_count: entries.length,
  };
  for (const f of factors) signals[f.signalKey] = f.signalValue;

  let score = Math.min(
    factors.reduce((sum, f) => sum + f.points, 0),
    100,
  );

  // Evidence gate: weak / single-factor patterns stay low even if points are high.
  const factorCount = factors.length;
  let risk_level: string;
  let recommendation: string;

  if (
    score >= 60 &&
    factorCount >= INSIGHT_EVIDENCE_GATES.migraine_high_min_factors
  ) {
    risk_level = "high";
    recommendation =
      "Several of your own recent check-ins line up. Consider rest, hydration, and noting early signs — this is a personal pattern view, not a diagnosis.";
  } else if (
    score >= 30 &&
    factorCount >= INSIGHT_EVIDENCE_GATES.migraine_moderate_min_factors
  ) {
    risk_level = "moderate";
    recommendation =
      "A few signals from your check-ins stand out together. Keep logging; prioritize steady sleep if you can. Not medical advice.";
  } else {
    // Cap score when evidence is too thin for a louder rating.
    if (factorCount < INSIGHT_EVIDENCE_GATES.migraine_moderate_min_factors) {
      score = Math.min(score, 29);
    } else if (factorCount < INSIGHT_EVIDENCE_GATES.migraine_high_min_factors) {
      score = Math.min(score, 59);
    }
    risk_level = "low";
    recommendation =
      "No strong multi-signal pattern from your baseline yet. Keep your steady check-in habit.";
  }

  if (reasons.length === 0) {
    reasons.push("No strong risk factors from your recent check-ins");
  }

  return {
    insight_type: "migraine_risk",
    risk_level,
    score,
    reasons,
    signals,
    recommendation,
  };
}

type MoodFactor = {
  points: number;
  reason: string;
  signalKey: string;
  signalValue: unknown;
};

function collectMoodFactors(recent: EntryRow[]): MoodFactor[] {
  const factors: MoodFactor[] = [];
  const avgAnxiety = avg(recent.map((e) => (e.anxiety as number) ?? 0));
  const avgDepression = avg(recent.map((e) => (e.depression as number) ?? 0));
  const avgFocus = avg(recent.map((e) => (e.focus as number) ?? 5));
  const avgProductivity = avg(recent.map((e) => (e.productivity as number) ?? 5));

  if (avgAnxiety >= 6) {
    factors.push({
      points: 30,
      reason: `Average anxiety is ${avgAnxiety.toFixed(1)}/10 across recent check-ins`,
      signalKey: "avgAnxiety",
      signalValue: avgAnxiety,
    });
  }
  if (avgDepression >= 6) {
    factors.push({
      points: 30,
      reason: `Average depression is ${avgDepression.toFixed(1)}/10 across recent check-ins`,
      signalKey: "avgDepression",
      signalValue: avgDepression,
    });
  }
  if (avgFocus <= 3) {
    factors.push({
      points: 15,
      reason: `Average focus is low (${avgFocus.toFixed(1)}/10)`,
      signalKey: "avgFocus",
      signalValue: avgFocus,
    });
  }
  if (avgProductivity <= 3) {
    factors.push({
      points: 15,
      reason: `Average productivity is low (${avgProductivity.toFixed(1)}/10)`,
      signalKey: "avgProductivity",
      signalValue: avgProductivity,
    });
  }

  return factors;
}

export function computeMoodTrend(entries: EntryRow[]): InsightResult {
  if (entries.length < INSIGHT_MIN_ENTRIES.mood_trend) {
    return notEnoughData("mood_trend", entries.length);
  }

  const recent = entries.slice(0, 7);
  const factors = collectMoodFactors(recent);
  const reasons = factors.map((f) => f.reason);
  const signals: Record<string, unknown> = {
    evidence_factor_count: factors.length,
    entry_count: entries.length,
  };
  for (const f of factors) signals[f.signalKey] = f.signalValue;

  // Always expose averages for transparency even when no factor fired.
  if (signals.avgAnxiety == null) {
    signals.avgAnxiety = avg(recent.map((e) => (e.anxiety as number) ?? 0));
  }
  if (signals.avgDepression == null) {
    signals.avgDepression = avg(recent.map((e) => (e.depression as number) ?? 0));
  }
  if (signals.avgFocus == null) {
    signals.avgFocus = avg(recent.map((e) => (e.focus as number) ?? 5));
  }
  if (signals.avgProductivity == null) {
    signals.avgProductivity = avg(
      recent.map((e) => (e.productivity as number) ?? 5),
    );
  }

  let score = Math.min(
    factors.reduce((sum, f) => sum + f.points, 0),
    100,
  );
  const factorCount = factors.length;

  let risk_level: string;
  let recommendation: string;

  if (
    score >= 50 &&
    factorCount >= INSIGHT_EVIDENCE_GATES.mood_concerning_min_factors
  ) {
    risk_level = "concerning";
    recommendation =
      "More than one mood signal from your check-ins is elevated together. If this keeps showing up, consider sharing your own notes with a trusted care professional — MindMap is not a diagnosis or medical advice.";
  } else if (
    score >= 20 &&
    factorCount >= INSIGHT_EVIDENCE_GATES.mood_moderate_min_factors
  ) {
    risk_level = "moderate";
    recommendation =
      "Some fluctuation appears across your recent check-ins. Gentle self-care and steady logging help — this is a pattern hint, not a clinical finding.";
  } else {
    if (factorCount < INSIGHT_EVIDENCE_GATES.mood_moderate_min_factors) {
      score = Math.min(score, 19);
    } else if (factorCount < INSIGHT_EVIDENCE_GATES.mood_concerning_min_factors) {
      score = Math.min(score, 49);
    }
    risk_level = "stable";
    recommendation =
      "Your recent check-ins look steady. Keep the habit — consistency is what makes patterns trustworthy.";
  }

  if (reasons.length === 0) {
    reasons.push("Mood metrics from your check-ins look steady");
  }

  return {
    insight_type: "mood_trend",
    risk_level,
    score,
    reasons,
    signals,
    recommendation,
  };
}

function avg(nums: number[]): number {
  return nums.length === 0 ? 0 : nums.reduce((a, b) => a + b, 0) / nums.length;
}

function computeSleepVariance(entries: EntryRow[]): number {
  const sleeps = entries
    .map((e) => (e.sleep_minutes as number) ?? null)
    .filter((s): s is number => s !== null);
  if (sleeps.length < 2) return 0;
  const mean = avg(sleeps);
  const variance = sleeps.reduce((sum, v) => sum + (v - mean) ** 2, 0) / sleeps.length;
  return Math.sqrt(variance);
}
