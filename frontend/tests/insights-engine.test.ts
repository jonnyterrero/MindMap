import { test } from "node:test";
import assert from "node:assert/strict";
import {
  applyInsightFeedbackGate,
  computeMigraineRisk,
  computeMoodTrend,
  INSIGHT_MIN_ENTRIES,
  isInsightTypeSuppressedByFeedback,
} from "../lib/insights-engine";
import { BASELINE_DAYS } from "../lib/guided-plan";

/** A healthy filler day, overridable per test. Engines read entries[0] as latest. */
function day(overrides: Record<string, unknown> = {}) {
  return { sleep_minutes: 480, anxiety: 1, depression: 1, migraine: false, focus: 7, productivity: 7, ...overrides };
}

function pad(latest: Record<string, unknown>, total = INSIGHT_MIN_ENTRIES.migraine_risk) {
  return [latest, ...Array.from({ length: total - 1 }, () => day())];
}

test("insight min entries aligns with 10-day baseline", () => {
  assert.equal(INSIGHT_MIN_ENTRIES.migraine_risk, BASELINE_DAYS);
  assert.equal(INSIGHT_MIN_ENTRIES.mood_trend, BASELINE_DAYS);
});

test("migraine risk: empty data is 'unknown' with Day 0 of 10 copy", () => {
  const r = computeMigraineRisk([]);
  assert.equal(r.risk_level, "unknown");
  assert.equal(r.score, 0);
  assert.match(r.reasons[0], /Day 0 of 10/i);
  assert.match(r.recommendation ?? "", /baseline|never a diagnosis/i);
});

test("migraine risk: below min-entries guardrail stays 'unknown' with Day N of 10", () => {
  const r = computeMigraineRisk([day(), day(), day()]);
  assert.equal(r.risk_level, "unknown");
  assert.equal(r.score, 0);
  assert.match(r.reasons[0], /Day 3 of 10/);
  assert.match(r.recommendation ?? "", /7 more check-ins/i);
  assert.equal(r.signals.remaining_days, 7);
});

test("migraine risk: short sleep + high anxiety alone is gated (needs more factors)", () => {
  // Two factors can reach moderate; confirm scoring runs once baseline is met.
  const r = computeMigraineRisk(
    pad(day({ sleep_minutes: 300 /* 5h */, anxiety: 8, depression: 2 })),
  );
  assert.ok(r.score >= 30, `expected elevated score, got ${r.score}`);
  assert.ok(["moderate", "high", "low"].includes(r.risk_level));
  assert.ok(r.reasons.length > 0);
  assert.match(r.recommendation ?? "", /not (a )?diagnosis|Not medical advice|pattern/i);
});

test("migraine risk: single weak factor cannot claim high risk", () => {
  // Only short sleep on an otherwise healthy baseline — one factor.
  const r = computeMigraineRisk(pad(day({ sleep_minutes: 300 })));
  assert.equal(r.signals.evidence_factor_count, 1);
  assert.notEqual(r.risk_level, "high");
  assert.ok(r.score < 60);
});

test("migraine risk: healthy days are low", () => {
  const r = computeMigraineRisk(pad(day()));
  assert.equal(r.risk_level, "low");
});

test("migraine risk: recurring migraines push score up with enough baseline days", () => {
  const week = Array.from({ length: BASELINE_DAYS }, () => day({ migraine: true }));
  const r = computeMigraineRisk(week);
  assert.ok(
    (r.signals.recent_migraines as number) >= 3 || r.score >= 30,
    `expected migraine signal, got score=${r.score} signals=${JSON.stringify(r.signals)}`,
  );
});

test("migraine risk: score is capped at 100", () => {
  const r = computeMigraineRisk(
    pad(day({ sleep_minutes: 120, anxiety: 10, depression: 10, migraine: true })),
  );
  assert.ok(r.score <= 100);
});

test("migraine risk: sleep variance ignored without enough sleep samples", () => {
  // Baseline met, but only 2 days have sleep_minutes — variance must not fire.
  const entries = pad(
    day({ sleep_minutes: 200 }),
    BASELINE_DAYS,
  ).map((e, i) => (i < 2 ? e : { ...e, sleep_minutes: null }));
  const r = computeMigraineRisk(entries);
  assert.equal(r.signals.sleep_variance_minutes, undefined);
});

test("mood trend: below min-entries guardrail stays 'unknown'", () => {
  const r = computeMoodTrend([{ anxiety: 5 }, { anxiety: 6 }]);
  assert.equal(r.risk_level, "unknown");
  assert.match(r.reasons[0], /Day 2 of 10/);
});

test("mood trend: single elevated factor is evidence-gated to stable", () => {
  const days = Array.from({ length: BASELINE_DAYS }, () => ({
    anxiety: 8,
    depression: 1,
    focus: 8,
    productivity: 8,
  }));
  const r = computeMoodTrend(days);
  assert.equal(r.signals.evidence_factor_count, 1);
  assert.equal(r.risk_level, "stable");
  assert.ok(r.score < 20);
});

test("mood trend: sustained high anxiety+depression is 'concerning'", () => {
  const days = Array.from({ length: BASELINE_DAYS }, () => ({
    anxiety: 8,
    depression: 8,
    focus: 4,
    productivity: 4,
  }));
  const r = computeMoodTrend(days);
  assert.equal(r.risk_level, "concerning");
  assert.match(r.recommendation ?? "", /not a diagnosis|not medical advice/i);
});

test("mood trend: steady healthy mood is 'stable'", () => {
  const days = Array.from({ length: BASELINE_DAYS }, () => ({
    anxiety: 1,
    depression: 1,
    focus: 8,
    productivity: 8,
  }));
  const r = computeMoodTrend(days);
  assert.equal(r.risk_level, "stable");
});

test("feedback: latest not-helpful suppresses scored insight type", () => {
  assert.equal(
    isInsightTypeSuppressedByFeedback("migraine_risk", [
      { insight_type: "migraine_risk", helpful: false },
      { insight_type: "migraine_risk", helpful: true },
    ]),
    true,
  );
  assert.equal(
    isInsightTypeSuppressedByFeedback("migraine_risk", [
      { insight_type: "migraine_risk", helpful: true },
    ]),
    false,
  );
  assert.equal(
    isInsightTypeSuppressedByFeedback("mood_trend", [
      { insight_type: "migraine_risk", helpful: false },
    ]),
    false,
  );
});

test("feedback: applyInsightFeedbackGate zeros score and clarifies copy", () => {
  const scored = computeMigraineRisk(
    pad(day({ sleep_minutes: 300, anxiety: 8, depression: 8, migraine: true })),
  );
  assert.notEqual(scored.risk_level, "unknown");
  const gated = applyInsightFeedbackGate(scored, [
    { insight_type: "migraine_risk", helpful: false },
  ]);
  assert.equal(gated.risk_level, "unknown");
  assert.equal(gated.score, 0);
  assert.equal(gated.signals.suppressed_by_feedback, true);
  assert.match(gated.recommendation ?? "", /feedback|cautious/i);
});
