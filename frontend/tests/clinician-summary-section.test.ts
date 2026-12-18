import { test } from "node:test";
import assert from "node:assert/strict";
import type {
  ClinicianSummaryPayload,
  ClinicianSummaryRow,
  SummaryPersonalPattern,
  SummaryShift,
} from "../app/(app)/insights/summary-types";
import {
  isMlSummaryFeedbackStub,
  personalPatternItemKey,
  shiftItemKey,
} from "../app/(app)/insights/summary-types";

/**
 * Parser/compat helpers mirroring how ClinicianSummarySection reads optional
 * `personal_patterns` / `shifts` without requiring them on legacy payloads.
 */
function personalPatterns(payload: ClinicianSummaryPayload): SummaryPersonalPattern[] {
  return payload.personal_patterns ?? [];
}

function shifts(payload: ClinicianSummaryPayload): SummaryShift[] {
  return payload.shifts ?? [];
}

function basePayload(overrides: Partial<ClinicianSummaryPayload> = {}): ClinicianSummaryPayload {
  return {
    date_range: ["2025-01-01", "2025-01-20"],
    abstained: false,
    completeness: {
      logged_days: 20,
      span_days: 20,
      adherence: 1,
      current_streak: 20,
      longest_streak: 20,
    },
    readiness: {
      logged_days: 20,
      recommended_min_days: 10,
      ready: true,
      days_remaining: 0,
    },
    trajectories: [],
    detected_patterns: [],
    watch_items: [],
    instruments: {},
    safety_flags: [],
    crisis: null,
    disclaimers: ["Not a diagnosis."],
    ...overrides,
  };
}

function asRow(payload: ClinicianSummaryPayload): ClinicianSummaryRow {
  return {
    id: "row-1",
    period_start: "2025-01-01",
    period_end: "2025-01-20",
    abstained: payload.abstained,
    payload,
    model_version: "tier0_descriptive_v1",
    created_at: "2025-01-20T00:00:00Z",
  };
}

test("legacy payload without personal_patterns/shifts renders as empty lists", () => {
  const row = asRow(basePayload());
  // Simulate older JSON that omitted the new keys entirely.
  const raw = JSON.parse(JSON.stringify(row.payload)) as ClinicianSummaryPayload;
  delete (raw as { personal_patterns?: unknown }).personal_patterns;
  delete (raw as { shifts?: unknown }).shifts;
  delete (raw as { weekly_trend?: unknown }).weekly_trend;
  assert.deepEqual(personalPatterns(raw), []);
  assert.deepEqual(shifts(raw), []);
  assert.equal(raw.detected_patterns.length, 0);
  assert.equal(raw.weekly_trend, undefined);
});

test("payload with personal_patterns and shifts is readable", () => {
  const pattern: SummaryPersonalPattern = {
    statement:
      "On days after shorter sleep, your anxiety tended to be higher — a possible pattern across 40 paired days. This is an association, not a cause.",
    kind: "association",
    input: "sleep_minutes",
    outcome: "anxiety",
    lag: 1,
    rho: -0.42,
    n: 40,
    evidence_citations: ["MindMap seed summary — Sleep & symptoms"],
  };
  const shift: SummaryShift = {
    statement:
      "Your recent mood tended to be lower than your earlier baseline (recent median -1.0 vs baseline 1.0) — a possible shift worth noticing. This is a pattern in your own data, not a diagnosis.",
    metric: "mood_valence",
    direction: "down",
    magnitude_sd: 2.1,
    recent_median: -1,
    baseline_median: 1,
  };
  const payload = basePayload({
    personal_patterns: [pattern],
    shifts: [shift],
    weekly_trend: {
      window_days: 7,
      recent_start: "2025-01-14",
      recent_end: "2025-01-20",
      prior_start: "2025-01-07",
      prior_end: "2025-01-13",
      dimensions: [
        {
          metric: "anxiety",
          label: "anxiety",
          recent_mean: 6,
          prior_mean: 4,
          direction: "higher",
          delta: 2,
        },
      ],
      statement:
        "Over the latest 7 days, your anxiety tended to be higher (6.0 vs 4.0) compared with the prior 7 days. This is a descriptive pattern in your own check-ins, not a diagnosis.",
    },
  });
  assert.equal(personalPatterns(payload).length, 1);
  assert.equal(shifts(payload).length, 1);
  assert.equal(personalPatterns(payload)[0].kind, "association");
  assert.equal(shifts(payload)[0].metric, "mood_valence");
  assert.ok(payload.weekly_trend?.statement.includes("not a diagnosis"));
  assert.equal(personalPatternItemKey(pattern), "ml_pp:sleep_minutes:anxiety:1");
  assert.equal(shiftItemKey(shift), "ml_shift:mood_valence:down");
});

test("feedback stubs are identifiable and must not appear as user-facing insights", () => {
  assert.equal(
    isMlSummaryFeedbackStub({
      insight_type: "custom",
      signals: { source: "ml_summary", item_key: "ml_pp:sleep_minutes:anxiety:1" },
    }),
    true,
  );
  assert.equal(
    isMlSummaryFeedbackStub({
      insight_type: "migraine_risk",
      signals: { sleep_minutes: 300 },
    }),
    false,
  );
});

test("crisis-era payload may include empty personal_patterns and shifts arrays", () => {
  const payload = basePayload({
    crisis: {
      severity: "critical",
      title: "Crisis support",
      body: "Please reach out.",
      resources: [],
    },
    personal_patterns: [],
    shifts: [],
    weekly_trend: null,
  });
  assert.deepEqual(personalPatterns(payload), []);
  assert.deepEqual(shifts(payload), []);
  assert.ok(payload.crisis);
});
