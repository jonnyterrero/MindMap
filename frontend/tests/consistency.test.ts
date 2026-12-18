import { test } from "node:test";
import assert from "node:assert/strict";
import { addCalendarDays } from "../lib/local-date";
import {
  computeConsistency,
  isWeekendDate,
} from "../lib/retention/consistency";

test("isWeekendDate treats Saturday and Sunday as weekend", () => {
  // 2026-10-10 = Saturday, 2026-10-11 = Sunday, 2026-10-12 = Monday
  assert.equal(isWeekendDate("2026-10-10"), true);
  assert.equal(isWeekendDate("2026-10-11"), true);
  assert.equal(isWeekendDate("2026-10-12"), false);
});

test("countLine reports checked-in days in the rolling 7-day window", () => {
  const today = "2026-10-14"; // Wednesday
  const dates = ["2026-10-14", "2026-10-13", "2026-10-12"];
  const summary = computeConsistency(dates, today);
  assert.equal(summary.checkedInLast7, 3);
  assert.equal(summary.countLine, "Checked in 3 of the last 7 days");
});

test("open today without a check-in does not consume grace", () => {
  const today = "2026-10-14"; // Wednesday
  // All prior weekdays in the window present; Wed (today) still open.
  const dates = [
    "2026-10-13", // Tue
    "2026-10-12", // Mon
    "2026-10-09", // Fri
    "2026-10-08", // Thu
  ];
  const summary = computeConsistency(dates, today);
  assert.equal(summary.gentleRunActive, true);
  assert.equal(summary.graceUsed, false);
});

test("one weekday miss uses grace and keeps the gentle run", () => {
  const today = "2026-10-14"; // Wednesday — checked in today
  // Gap on Tuesday only; other weekdays present; weekend gaps ignored.
  const dates = [
    "2026-10-14", // Wed
    "2026-10-12", // Mon
    "2026-10-09", // Fri
    "2026-10-08", // Thu
  ];
  const summary = computeConsistency(dates, today);
  assert.equal(summary.gentleRunActive, true);
  assert.equal(summary.graceUsed, true);
  assert.match(summary.statusLine, /flexible/i);
});

test("weekend gaps never consume grace and never end the run", () => {
  const today = "2026-10-14"; // Wednesday
  // No Sat/Sun check-ins; every weekday in the window is present.
  const dates = [
    "2026-10-14", // Wed
    "2026-10-13", // Tue
    "2026-10-12", // Mon
    "2026-10-09", // Fri
    "2026-10-08", // Thu
  ];
  const summary = computeConsistency(dates, today);
  assert.equal(summary.gentleRunActive, true);
  assert.equal(summary.graceUsed, false);
  assert.ok(!isWeekendDate("2026-10-12"));
});

test("second weekday miss ends the run silently (count only)", () => {
  const today = "2026-10-14";
  // Missing Tue and Mon (two weekdays); Thu/Fri present; weekend irrelevant.
  const dates = [
    "2026-10-14", // Wed
    "2026-10-09", // Fri
    "2026-10-08", // Thu
  ];
  const summary = computeConsistency(dates, today);
  assert.equal(summary.gentleRunActive, false);
  assert.equal(summary.graceUsed, false);
  assert.equal(summary.countLine, `Checked in ${summary.checkedInLast7} of the last 7 days`);
  // Never announces a reset.
  assert.doesNotMatch(summary.statusLine, /reset|streak|lost|broke|missed|failed/i);
});

test("status and count lines avoid guilt language", () => {
  for (let i = 0; i < 7; i++) {
    const today = "2026-10-14";
    const dates = Array.from({ length: i }, (_, k) =>
      addCalendarDays(today, -k),
    );
    const summary = computeConsistency(dates, today);
    const blob = `${summary.countLine} ${summary.statusLine}`.toLowerCase();
    for (const banned of ["streak", "lost", "broke", "missed", "failed"]) {
      assert.equal(blob.includes(banned), false, `unexpected "${banned}" in ${blob}`);
    }
  }
});
