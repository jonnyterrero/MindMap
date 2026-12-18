import { test } from "node:test";
import assert from "node:assert/strict";
import {
  BODY_SENSATIONS,
  DEMO_BODY_PART,
  DEMO_CONSENT_TYPES,
  DEMO_MED_FREQUENCY,
  DEMO_SENSATION,
  MED_FREQUENCIES,
  normalizePgTime,
  takenAtIso,
  takenAtSqlLiteral,
} from "../scripts/seed-demo-helpers";

test("demo medication frequency matches DB CHECK casing", () => {
  assert.equal(DEMO_MED_FREQUENCY, "Daily");
  assert.ok((MED_FREQUENCIES as readonly string[]).includes(DEMO_MED_FREQUENCY));
});

test("demo body sensation matches migration 007 CHECK casing", () => {
  assert.equal(DEMO_SENSATION, "Throbbing");
  assert.equal(DEMO_BODY_PART, "Head");
  assert.ok((BODY_SENSATIONS as readonly string[]).includes(DEMO_SENSATION));
});

test("demo consent types are in the consent_records CHECK set", () => {
  assert.deepEqual([...DEMO_CONSENT_TYPES], [
    "terms_of_service",
    "privacy_policy",
    "data_sharing",
  ]);
  assert.ok(!DEMO_CONSENT_TYPES.includes("medical_disclaimer" as never));
});

test("normalizePgTime accepts HH:MM and HH:MM:SS", () => {
  assert.equal(normalizePgTime("08:00"), "08:00:00");
  assert.equal(normalizePgTime("08:00:00"), "08:00:00");
  assert.equal(normalizePgTime("21:00"), "21:00:00");
  assert.equal(normalizePgTime("9:05"), "09:05:00");
});

test("normalizePgTime rejects malformed or out-of-range times", () => {
  assert.throws(() => normalizePgTime(""), /Invalid/);
  assert.throws(() => normalizePgTime("8"), /Invalid/);
  assert.throws(() => normalizePgTime("25:00"), /Out-of-range/);
  assert.throws(() => normalizePgTime("08:00:00:00"), /Invalid/);
});

test("takenAtIso builds a valid ISO from HH:MM and HH:MM:SS", () => {
  assert.equal(takenAtIso("2026-12-16", "08:00"), "2026-12-16T08:00:00.000Z");
  assert.equal(takenAtIso("2026-12-16", "08:00:00"), "2026-12-16T08:00:00.000Z");
  assert.equal(takenAtIso("2026-12-16", "21:00:00"), "2026-12-16T21:00:00.000Z");
});

test("takenAtSqlLiteral matches ISO shape without a double seconds suffix", () => {
  assert.equal(takenAtSqlLiteral("2026-12-16", "08:00", true), "'2026-12-16T08:00:00Z'");
  assert.equal(takenAtSqlLiteral("2026-12-16", "08:00:00", true), "'2026-12-16T08:00:00Z'");
  assert.equal(takenAtSqlLiteral("2026-12-16", "08:00", false), "null");
});
