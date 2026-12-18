/**
 * Pure view-model for the clinician summary UI.
 * Shared by the React view and the synthetic fixture render test (node --test
 * cannot load .tsx without a transform pipeline).
 */

import {
  personalPatternItemKey,
  shiftItemKey,
  type ClinicianSummaryPayload,
  type ClinicianSummaryRow,
  type SummaryPersonalPattern,
  type SummaryShift,
} from "./summary-types";

export type SummaryViewModel = {
  empty: boolean;
  crisis: boolean;
  crisisTitle: string | null;
  ready: boolean;
  showCountdown: boolean;
  showThinAbstain: boolean;
  loggedDays: number;
  recommended: number;
  daysRemaining: number;
  patterns: SummaryPersonalPattern[];
  shifts: SummaryShift[];
  patternKeys: string[];
  shiftKeys: string[];
  trajectories: ClinicianSummaryPayload["trajectories"];
  detectedPatterns: ClinicianSummaryPayload["detected_patterns"];
  watchItems: ClinicianSummaryPayload["watch_items"];
  dateRangeLabel: string;
  adherencePct: number;
  longestStreak: number;
};

export function buildSummaryViewModel(
  summary: ClinicianSummaryRow | null,
): SummaryViewModel {
  if (!summary) {
    return {
      empty: true,
      crisis: false,
      crisisTitle: null,
      ready: false,
      showCountdown: false,
      showThinAbstain: false,
      loggedDays: 0,
      recommended: 10,
      daysRemaining: 10,
      patterns: [],
      shifts: [],
      patternKeys: [],
      shiftKeys: [],
      trajectories: [],
      detectedPatterns: [],
      watchItems: [],
      dateRangeLabel: "",
      adherencePct: 0,
      longestStreak: 0,
    };
  }

  const p = summary.payload;
  const patterns = p.personal_patterns ?? [];
  const shifts = p.shifts ?? [];
  const crisis = Boolean(p.crisis);
  const ready = Boolean(p.readiness?.ready);
  const loggedDays = p.completeness?.logged_days ?? p.readiness?.logged_days ?? 0;
  const recommended = p.readiness?.recommended_min_days ?? 10;
  const daysRemaining =
    p.readiness?.days_remaining ?? Math.max(0, recommended - loggedDays);
  const showCountdown = !crisis && !ready && loggedDays < recommended;
  const showThinAbstain = Boolean(p.abstained && loggedDays < 7);

  return {
    empty: false,
    crisis,
    crisisTitle: p.crisis?.title ?? null,
    ready,
    showCountdown,
    showThinAbstain,
    loggedDays,
    recommended,
    daysRemaining,
    patterns: patterns.slice(0, 3),
    shifts: shifts.slice(0, 2),
    patternKeys: patterns.slice(0, 3).map(personalPatternItemKey),
    shiftKeys: shifts.slice(0, 2).map(shiftItemKey),
    trajectories: p.trajectories ?? [],
    detectedPatterns: p.detected_patterns ?? [],
    watchItems: p.watch_items ?? [],
    dateRangeLabel:
      p.date_range?.length === 2 ? `Covering ${p.date_range[0]} – ${p.date_range[1]}. ` : "",
    adherencePct: Math.round((p.completeness?.adherence ?? 0) * 100),
    longestStreak: p.completeness?.longest_streak ?? 0,
  };
}

/**
 * Deterministic HTML contract mirroring ClinicianSummaryView branching.
 * Used by the synthetic fixture test to prove payloads render cleanly.
 */
export function renderClinicianSummaryHtml(
  summary: ClinicianSummaryRow | null,
  initialFeedback: Record<string, boolean> = {},
): string {
  const vm = buildSummaryViewModel(summary);
  if (vm.empty) {
    return (
      `<div data-testid="clinician-summary">` +
      `<h2>Patterns &amp; Clinician Summary</h2>` +
      `<p>Your summary will appear here once the daily analysis has run on a few days of check-ins.</p>` +
      `</div>`
    );
  }

  const parts: string[] = [`<div data-testid="clinician-summary">`];
  parts.push(`<h2>Patterns &amp; Clinician Summary</h2>`);
  if (vm.dateRangeLabel) parts.push(`<p>${escapeHtml(vm.dateRangeLabel)}</p>`);
  if (vm.crisis && vm.crisisTitle) {
    parts.push(`<div data-testid="crisis-banner">${escapeHtml(vm.crisisTitle)}</div>`);
  }
  parts.push(
    `<p>${vm.loggedDays} days logged · ${vm.adherencePct}% adherence · longest streak ${vm.longestStreak}</p>`,
  );

  if (vm.showThinAbstain) {
    parts.push(
      `<p>Not enough data yet to surface reliable patterns.</p>` +
        `<p>Keep logging — about ${vm.daysRemaining} more day` +
        `${vm.daysRemaining === 1 ? "" : "s"} (target ${vm.recommended}).</p>`,
    );
  } else {
    if (vm.showCountdown) {
      parts.push(
        `<div data-testid="baseline-countdown">` +
          `<p>Day ${Math.min(vm.loggedDays, vm.recommended)} of ${vm.recommended} — building your baseline</p>` +
          `</div>`,
      );
    }

    if (vm.trajectories.length > 0) {
      parts.push(`<section><h3>Trajectories</h3><ul>`);
      for (const t of vm.trajectories) {
        parts.push(`<li>${escapeHtml(t.statement)}</li>`);
      }
      parts.push(`</ul></section>`);
    }

    // Personal patterns
    parts.push(`<section data-testid="personal-patterns-section"><h3>Personal patterns</h3>`);
    if (vm.crisis) {
      parts.push(
        `<p>Pattern details are paused while support resources are shown above.</p>`,
      );
    } else if (!vm.showCountdown) {
      if (!vm.ready || vm.patterns.length === 0) {
        parts.push(
          `<p>No personal associations to show right now. When enough paired days line up, ` +
            `up to three neutral patterns from your own check-ins can appear here.</p>`,
        );
      } else {
        parts.push(`<ul>`);
        for (const d of vm.patterns) {
          const key = personalPatternItemKey(d);
          const thanks = initialFeedback[key] != null;
          parts.push(
            `<li data-testid="personal-pattern-item">` +
              `<p>${escapeHtml(d.statement)}</p>` +
              `<p>Evidence across ${d.n} paired day${d.n === 1 ? "" : "s"}` +
              `${d.lag > 0 ? ` · lag ${d.lag} day${d.lag === 1 ? "" : "s"}` : ""}</p>` +
              `<div>${thanks ? "Thanks for the feedback" : "Was this useful?"}</div>` +
              `</li>`,
          );
        }
        parts.push(`</ul>`);
      }
    }
    parts.push(`</section>`);

    // Shifts
    parts.push(`<section data-testid="shifts-section"><h3>Recent shifts</h3>`);
    if (vm.crisis) {
      parts.push(
        `<p>Shift notes are paused while support resources are shown above.</p>`,
      );
    } else if (!vm.showCountdown) {
      if (!vm.ready || vm.shifts.length === 0) {
        parts.push(
          `<p>No calm shift notes right now. After your baseline, up to two gentle comparisons ` +
            `of recent days versus earlier ones can appear here — never an alarm.</p>`,
        );
      } else {
        parts.push(`<ul>`);
        for (const s of vm.shifts) {
          const key = shiftItemKey(s);
          const thanks = initialFeedback[key] != null;
          parts.push(
            `<li data-testid="shift-item">` +
              `<p>${escapeHtml(s.statement)}</p>` +
              `<div>${thanks ? "Thanks for the feedback" : "Was this useful?"}</div>` +
              `</li>`,
          );
        }
        parts.push(`</ul>`);
      }
    }
    parts.push(`</section>`);
  }

  parts.push(`</div>`);
  return parts.join("");
}

function escapeHtml(s: string): string {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
