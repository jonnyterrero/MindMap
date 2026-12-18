import { test } from "node:test";
import assert from "node:assert/strict";
import { defaultCardsForFocus } from "../app/onboarding/constants";

test("defaultCardsForFocus stays lean for a sub-90s Day 1", () => {
  assert.deepEqual(defaultCardsForFocus(null), ["sleep", "mood"]);
  assert.deepEqual(defaultCardsForFocus("migraine"), ["sleep", "mood", "migraine"]);
  assert.deepEqual(defaultCardsForFocus("adhd"), ["sleep", "mood", "focus"]);
  assert.deepEqual(defaultCardsForFocus("medication"), ["sleep", "mood", "medication"]);
  assert.ok(!defaultCardsForFocus("sleep").includes("journal"));
  assert.ok(!defaultCardsForFocus("anxiety").includes("routines"));
});
