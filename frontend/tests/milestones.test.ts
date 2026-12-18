import { test } from "node:test";
import assert from "node:assert/strict";
import {
  day7SnapshotBody,
  foldTodayIntoDay7Snapshot,
  getMilestonePathState,
  isMilestoneDay,
  milestoneContent,
  upcomingMilestoneContent,
  SNAPSHOT_DISCLAIMER,
} from "../lib/retention/milestones";

test("isMilestoneDay covers baseline and post-baseline markers", () => {
  assert.equal(isMilestoneDay(1), true);
  assert.equal(isMilestoneDay(3), true);
  assert.equal(isMilestoneDay(7), true);
  assert.equal(isMilestoneDay(10), true);
  assert.equal(isMilestoneDay(14), true);
  assert.equal(isMilestoneDay(20), true);
  assert.equal(isMilestoneDay(30), true);
  assert.equal(isMilestoneDay(2), false);
  assert.equal(isMilestoneDay(11), false);
});

test("Day 1 copy starts the baseline without clinical claims", () => {
  const c = milestoneContent(1);
  assert.match(c.title, /baseline has started/i);
  assert.equal(c.kind, "baseline");
  assert.doesNotMatch(c.body, /diagnos|pattern|medical conclusion/i);
});

test("Day 3 is a brief rhythm note of logged days only", () => {
  const c = milestoneContent(3);
  assert.equal(c.title, "You've checked in 3 days.");
  assert.doesNotMatch(c.body, /diagnos|medical|condition|disorder/i);
});

test("Day 7 snapshot is explicitly labeled as not a pattern or medical conclusion", () => {
  const body = day7SnapshotBody({
    checkInsThisWeek: 5,
    avgSleepHours: 7.2,
    avgSleepQuality: 3.5,
  });
  assert.match(body, /5 check-ins/);
  assert.match(body, /7\.2h/);
  assert.match(body, /3\.5\/5/);
  assert.match(body, new RegExp(SNAPSHOT_DISCLAIMER));
  assert.doesNotMatch(body, /diagnos|disorder|treatment|prescribe/i);
});

test("Day 10 unlocks the Baseline Report", () => {
  const c = milestoneContent(10);
  assert.match(c.title, /Baseline Report is ready/i);
  const state = getMilestonePathState(10);
  assert.equal(state.baselineUnlocked, true);
  assert.equal(state.justReached, 10);
  assert.equal(state.nextMilestone, 14);
});

test("path names next milestone and marks post-baseline markers", () => {
  const early = getMilestonePathState(2);
  assert.equal(early.nextMilestone, 3);
  assert.equal(early.nextMilestoneLabel, "Next: Day 3");
  assert.equal(early.steps.find((s) => s.day === 1)?.reached, true);
  assert.equal(early.steps.find((s) => s.day === 3)?.current, true);

  const mid = getMilestonePathState(12);
  assert.equal(mid.baselineUnlocked, true);
  assert.equal(mid.nextMilestone, 14);
  assert.ok(mid.steps.some((s) => s.day === 14 && s.kind === "post_baseline"));
});

test("upcoming copy never claims a milestone is already complete", () => {
  const upcoming = upcomingMilestoneContent(1);
  assert.match(upcoming.title, /Ready for Day 1/i);
  assert.doesNotMatch(`${upcoming.title} ${upcoming.body}`, /has started|Day 1 is complete/i);
  assert.doesNotMatch(
    `${upcomingMilestoneContent(10).title} ${upcomingMilestoneContent(10).body}`,
    /Baseline Report is ready/i,
  );
  assert.doesNotMatch(
    upcomingMilestoneContent(3).title,
    /You've checked in 3 days/,
  );
});

test("foldTodayIntoDay7Snapshot averages today's sleep with prior days", () => {
  const prior = {
    checkInsThisWeek: 6,
    avgSleepHours: 8,
    avgSleepQuality: 4,
    sleepHoursSum: 48,
    sleepHoursCount: 6,
    sleepQualitySum: 24,
    sleepQualityCount: 6,
  };
  const folded = foldTodayIntoDay7Snapshot(prior, {
    alreadyIncluded: false,
    sleepHours: 4,
    sleepQuality: 2,
  });
  assert.equal(folded.checkInsThisWeek, 7);
  assert.ok(folded.avgSleepHours != null);
  assert.ok(Math.abs(folded.avgSleepHours - 52 / 7) < 1e-9);
  assert.ok(folded.avgSleepQuality != null);
  assert.ok(Math.abs(folded.avgSleepQuality - 26 / 7) < 1e-9);
});
