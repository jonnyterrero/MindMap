import { test } from "node:test";
import assert from "node:assert/strict";
import {
  RECAP_PHASE_MILESTONES,
  buildWeeklyRecap,
  computeRecapPhaseProgress,
} from "../lib/retention/recap";

test("recap phase milestones are Day 14 / 21 / 30", () => {
  assert.deepEqual([...RECAP_PHASE_MILESTONES], [14, 21, 30]);
});

test("computeRecapPhaseProgress tracks next phase milestone", () => {
  const early = computeRecapPhaseProgress(10);
  assert.equal(early.milestones.find((m) => m.day === 14)?.current, true);
  assert.match(early.progressLine, /Day 14/);

  const mid = computeRecapPhaseProgress(21);
  assert.equal(mid.milestones.find((m) => m.day === 21)?.reached, true);
  assert.equal(mid.milestones.find((m) => m.day === 30)?.current, true);

  const done = computeRecapPhaseProgress(30);
  assert.ok(done.milestones.every((m) => m.reached));
});

test("buildWeeklyRecap keeps intention optional and guilt-free", () => {
  const recap = buildWeeklyRecap({
    entryDates: ["2026-10-14", "2026-10-13", "2026-10-12"],
    today: "2026-10-14",
    checkInsCompleted: 12,
  });
  assert.equal(recap.consistency.checkedInLast7, 3);
  assert.match(recap.intentionPrompt, /optional/i);
  const blob = `${recap.consistency.countLine} ${recap.consistency.statusLine} ${recap.phase.progressLine} ${recap.intentionPrompt}`;
  assert.doesNotMatch(blob, /streak|failed|missed|lost|broke/i);
});
