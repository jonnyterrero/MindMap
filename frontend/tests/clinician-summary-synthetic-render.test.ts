/**
 * End-to-end fixture test: a real `summary_batch --synthetic` JSON payload
 * must render cleanly through the shared clinician-summary view-model / HTML
 * contract used by ClinicianSummaryView (graceful empty states for baseline
 * countdown, crisis suppression, and legacy omit-keys).
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  buildSummaryViewModel,
  renderClinicianSummaryHtml,
} from "../app/(app)/insights/clinician-summary-model";
import {
  personalPatternItemKey,
  shiftItemKey,
  type ClinicianSummaryRow,
} from "../app/(app)/insights/summary-types";

const fixturePath = join(
  dirname(fileURLToPath(import.meta.url)),
  "fixtures/summary-batch-synthetic.json",
);

type FixtureFile = {
  source: string;
  synthetic_ready: ClinicianSummaryRow;
  baseline_countdown: ClinicianSummaryRow;
  crisis_suppressed: ClinicianSummaryRow;
  legacy_omit_keys: ClinicianSummaryRow;
};

const fixture = JSON.parse(readFileSync(fixturePath, "utf8")) as FixtureFile;

test("fixture comes from summary_batch --synthetic", () => {
  assert.match(fixture.source, /summary_batch --synthetic/);
  const p = fixture.synthetic_ready.payload;
  assert.ok((p.personal_patterns?.length ?? 0) >= 1);
  assert.ok((p.shifts?.length ?? 0) >= 1);
  assert.ok(p.weekly_trend?.statement);
  assert.equal(p.readiness.ready, true);
});

test("synthetic ready payload renders personal patterns and shifts with feedback UI", () => {
  const row = fixture.synthetic_ready;
  const pattern = row.payload.personal_patterns![0];
  const shift = row.payload.shifts![0];
  const vm = buildSummaryViewModel(row);
  assert.equal(vm.ready, true);
  assert.equal(vm.showCountdown, false);
  assert.ok(vm.patterns.length >= 1);
  assert.ok(vm.shifts.length >= 1);

  const html = renderClinicianSummaryHtml(row, {
    [personalPatternItemKey(pattern)]: true,
  });
  assert.match(html, /data-testid="clinician-summary"/);
  assert.match(html, /Personal patterns/);
  assert.match(html, /Recent shifts/);
  assert.match(html, /data-testid="personal-pattern-item"/);
  assert.match(html, /data-testid="shift-item"/);
  assert.match(html, /Was this useful\?|Thanks for the feedback/);
  assert.ok(html.includes(pattern.statement.slice(0, 40)));
  assert.ok(html.includes(shift.statement.slice(0, 40)));
  assert.match(html, /Evidence across/);
});

test("Days 0–9 baseline countdown renders without pattern/shift lists", () => {
  const vm = buildSummaryViewModel(fixture.baseline_countdown);
  assert.equal(vm.showCountdown, true);
  assert.equal(vm.ready, false);
  const html = renderClinicianSummaryHtml(fixture.baseline_countdown);
  assert.match(html, /data-testid="baseline-countdown"/);
  assert.match(html, /Day 8 of 10/);
  assert.doesNotMatch(html, /data-testid="personal-pattern-item"/);
  assert.doesNotMatch(html, /data-testid="shift-item"/);
});

test("crisis payload suppresses pattern/shift items with calm empty copy", () => {
  const row = fixture.crisis_suppressed;
  assert.ok(row.payload.crisis);
  assert.deepEqual(row.payload.personal_patterns ?? [], []);
  assert.deepEqual(row.payload.shifts ?? [], []);
  const vm = buildSummaryViewModel(row);
  assert.equal(vm.crisis, true);
  assert.equal(vm.patterns.length, 0);
  assert.equal(vm.shifts.length, 0);
  const html = renderClinicianSummaryHtml(row);
  assert.match(html, /paused while support resources/i);
  assert.doesNotMatch(html, /data-testid="personal-pattern-item"/);
  assert.doesNotMatch(html, /data-testid="shift-item"/);
});

test("legacy payload missing new keys renders without throwing", () => {
  const raw = fixture.legacy_omit_keys.payload as Record<string, unknown>;
  assert.equal("personal_patterns" in raw, false);
  assert.equal("shifts" in raw, false);
  assert.equal("weekly_trend" in raw, false);
  const vm = buildSummaryViewModel(fixture.legacy_omit_keys);
  assert.deepEqual(vm.patterns, []);
  assert.deepEqual(vm.shifts, []);
  const html = renderClinicianSummaryHtml(fixture.legacy_omit_keys);
  assert.match(html, /data-testid="clinician-summary"/);
  assert.match(html, /Personal patterns|No personal associations|Trajectories/);
});

test("item keys are non-PHI structural ids", () => {
  const p = fixture.synthetic_ready.payload.personal_patterns![0];
  const s = fixture.synthetic_ready.payload.shifts![0];
  const pk = personalPatternItemKey(p);
  const sk = shiftItemKey(s);
  assert.match(pk, /^ml_pp:/);
  assert.match(sk, /^ml_shift:/);
  assert.doesNotMatch(pk, / |@/);
  assert.doesNotMatch(sk, / |@/);
});
