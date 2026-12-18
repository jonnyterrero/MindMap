import { test } from "node:test";
import assert from "node:assert/strict";
import {
  WELCOME_BACK_BODY,
  WELCOME_BACK_HEADLINE,
  computeWelcomeBack,
} from "../lib/retention/welcome-back";

const GUILT = ["streak", "lost", "broke", "missed", "failed", "broken"] as const;

test("welcome-back shows after ≥3 calendar days since prior check-in", () => {
  const hidden = computeWelcomeBack(
    ["2026-10-12", "2026-10-11"],
    "2026-10-13",
  );
  assert.equal(hidden.show, false);

  const shown = computeWelcomeBack(["2026-10-10"], "2026-10-13");
  assert.equal(shown.show, true);
  assert.equal(shown.daysSincePrior, 3);
  assert.equal(shown.headline, WELCOME_BACK_HEADLINE);
  assert.equal(shown.body, WELCOME_BACK_BODY);
});

test("welcome-back uses prior day when today is already checked in", () => {
  const state = computeWelcomeBack(
    ["2026-10-13", "2026-10-09"],
    "2026-10-13",
  );
  assert.equal(state.show, true);
  assert.equal(state.daysSincePrior, 4);
});

test("welcome-back copy stays free of guilt language", () => {
  const blob = `${WELCOME_BACK_HEADLINE} ${WELCOME_BACK_BODY}`.toLowerCase();
  for (const word of GUILT) {
    assert.equal(blob.includes(word), false, `banned "${word}"`);
  }
});
