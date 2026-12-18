/**
 * Tier-0 clinician-summary payload types (shared by the server reader and UI).
 * Kept free of `"use server"` so unit/fixture tests can import them safely.
 */

export type SummaryTrajectory = {
  metric: string;
  label: string;
  direction: string;
  mean: number;
  statement: string;
};

export type SummaryPattern = { statement: string; citations: string[] };

/** Optional Tier-0 personal association (calendar-aligned Spearman). */
export type SummaryPersonalPattern = {
  statement: string;
  kind: string;
  input: string;
  outcome: string;
  lag: number;
  rho: number;
  n: number;
  evidence_citations: string[];
};

/** Optional post-baseline robust shift. */
export type SummaryShift = {
  statement: string;
  metric: string;
  direction: string;
  magnitude_sd: number;
  recent_median: number;
  baseline_median: number;
};

/** Optional Days 10–30 weekly descriptive comparison (data-only; UI optional). */
export type SummaryWeeklyTrendDimension = {
  metric: string;
  label: string;
  recent_mean: number;
  prior_mean: number;
  direction: string;
  delta: number;
};

export type SummaryWeeklyTrend = {
  window_days: number;
  recent_start: string;
  recent_end: string;
  prior_start: string;
  prior_end: string;
  dimensions: SummaryWeeklyTrendDimension[];
  statement: string;
};

export type SummaryWatchItem = {
  outcome: string;
  horizon: number;
  probability: number;
  method: string;
  statement: string;
};

export type SummaryInstrument = { total: number; severity: string; disclaimer: string };

export type SummaryCrisis = {
  severity: string;
  title: string;
  body: string;
  resources: { label: string; detail: string; href?: string }[];
};

export type ClinicianSummaryPayload = {
  date_range: string[];
  abstained: boolean;
  completeness: {
    logged_days: number;
    span_days: number;
    adherence: number;
    current_streak: number;
    longest_streak: number;
  };
  readiness: {
    logged_days: number;
    recommended_min_days: number;
    ready: boolean;
    days_remaining: number;
  };
  trajectories: SummaryTrajectory[];
  detected_patterns: SummaryPattern[];
  /** Present on newer payloads; older rows omit these keys. */
  personal_patterns?: SummaryPersonalPattern[];
  shifts?: SummaryShift[];
  /** Optional weekly descriptive trend; older rows omit this key. */
  weekly_trend?: SummaryWeeklyTrend | null;
  watch_items: SummaryWatchItem[];
  instruments: { phq9?: SummaryInstrument; gad7?: SummaryInstrument };
  safety_flags: string[];
  crisis: SummaryCrisis | null;
  disclaimers: string[];
};

export type ClinicianSummaryRow = {
  id: string;
  period_start: string | null;
  period_end: string;
  abstained: boolean;
  payload: ClinicianSummaryPayload;
  model_version: string;
  created_at: string;
};

/** True for feedback-only `mindmap_insights` stubs (never show in insight streams). */
export function isMlSummaryFeedbackStub(row: {
  insight_type?: unknown;
  signals?: unknown;
}): boolean {
  const signals = row.signals as { source?: unknown; item_key?: unknown } | null;
  if (signals && signals.source === "ml_summary") return true;
  const key = typeof signals?.item_key === "string" ? signals.item_key : "";
  return key.startsWith("ml_pp:") || key.startsWith("ml_shift:");
}

/** Exclude feedback stubs from a mindmap_insights query (PostgREST JSON filter). */
export const ML_SUMMARY_STUB_FILTER =
  "signals->>source.is.null,signals->>source.neq.ml_summary";

/** Non-PHI feedback key for a personal pattern (no notes / free text). */
export function personalPatternItemKey(p: SummaryPersonalPattern): string {
  return `ml_pp:${p.input}:${p.outcome}:${p.lag}`;
}

/** Non-PHI feedback key for a shift. */
export function shiftItemKey(s: SummaryShift): string {
  return `ml_shift:${s.metric}:${s.direction}`;
}
