import { test } from "node:test";
import assert from "node:assert/strict";
import {
  listOccurrences,
  localWeekday,
  nextTriggerAt,
  parseReminderTime,
  zonedLocalToUtc,
} from "../lib/reminders/occurrence";

test("parseReminderTime accepts HH:MM and HH:MM:SS", () => {
  assert.deepEqual(parseReminderTime("20:00"), { hour: 20, minute: 0, second: 0 });
  assert.deepEqual(parseReminderTime("08:30:15"), { hour: 8, minute: 30, second: 15 });
});

test("parseReminderTime rejects invalid values", () => {
  assert.throws(() => parseReminderTime("25:00"));
  assert.throws(() => parseReminderTime("12:99"));
});

test("zonedLocalToUtc maps Eastern standard time correctly", () => {
  // 2026-01-15 20:00 America/New_York = EST (UTC-5) → 01:00 UTC next day
  const utc = zonedLocalToUtc("2026-01-15", 20, 0, 0, "America/New_York");
  assert.equal(utc.toISOString(), "2026-01-16T01:00:00.000Z");
});

test("zonedLocalToUtc maps Eastern daylight time correctly", () => {
  // 2026-07-15 20:00 America/New_York = EDT (UTC-4) → 00:00 UTC next day
  const utc = zonedLocalToUtc("2026-07-15", 20, 0, 0, "America/New_York");
  assert.equal(utc.toISOString(), "2026-07-16T00:00:00.000Z");
});

test("DST spring-forward: 2026-03-08 02:30 ET does not exist; resolves via offset correction", () => {
  // Clocks jump 02:00 → 03:00. A 02:30 wall time is in the gap.
  const utc = zonedLocalToUtc("2026-03-08", 2, 30, 0, "America/New_York");
  // After correction, local wall time in ET should not be 02:xx.
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).formatToParts(utc);
  const hour = Number(parts.find((p) => p.type === "hour")?.value);
  assert.notEqual(hour, 2);
});

test("DST fall-back: 2026-11-01 01:30 ET is ambiguous but yields a stable instant", () => {
  const utc = zonedLocalToUtc("2026-11-01", 1, 30, 0, "America/New_York");
  assert.ok(utc instanceof Date);
  assert.ok(!Number.isNaN(utc.getTime()));
  // Must land on Nov 1 local somewhere in the 01:30 hour (either offset).
  const dateParts = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).formatToParts(utc);
  const map = Object.fromEntries(dateParts.filter((p) => p.type !== "literal").map((p) => [p.type, p.value]));
  assert.equal(`${map.year}-${map.month}-${map.day}`, "2026-11-01");
  assert.equal(map.hour, "01");
  assert.equal(map.minute, "30");
});

test("localWeekday uses 1=Sunday convention", () => {
  // 2026-03-15 is a Sunday
  assert.equal(localWeekday("2026-03-15", "UTC"), 1);
  // 2026-03-16 is a Monday
  assert.equal(localWeekday("2026-03-16", "America/New_York"), 2);
});

test("listOccurrences respects weekdays and timezone", () => {
  // Wednesday 2026-06-17 15:00 UTC = 11:00 EDT
  const now = new Date("2026-06-17T15:00:00.000Z");
  const occ = listOccurrences(
    {
      reminderTime: "20:00",
      daysOfWeek: [4], // Wednesday only (1=Sun → 4=Wed)
      timeZone: "America/New_York",
    },
    { now, horizonHours: 48, pastGraceMinutes: 0 },
  );
  assert.equal(occ.length, 1);
  assert.equal(occ[0].localDate, "2026-06-17");
  assert.equal(occ[0].scheduledFor.toISOString(), "2026-06-18T00:00:00.000Z");
});

test("listOccurrences with null days includes every local day in the horizon", () => {
  const now = new Date("2026-01-05T12:00:00.000Z"); // Monday
  const occ = listOccurrences(
    {
      reminderTime: "09:00",
      daysOfWeek: null,
      timeZone: "UTC",
    },
    { now, horizonHours: 24, pastGraceMinutes: 0 },
  );
  // From now through +24h: today 09:00 already passed → tomorrow 09:00 only
  // (and possibly today if within window — 09:00 UTC on Jan 5 is before 12:00, so skipped)
  assert.ok(occ.length >= 1);
  assert.ok(occ.every((o) => o.scheduledFor.getTime() >= now.getTime()));
});

test("nextTriggerAt skips non-matching weekdays", () => {
  const now = new Date("2026-06-17T15:00:00.000Z"); // Wed
  const next = nextTriggerAt(
    {
      reminderTime: "08:00",
      daysOfWeek: [2], // Monday only
      timeZone: "UTC",
    },
    now,
  );
  assert.ok(next);
  // Next Monday is 2026-06-22
  assert.equal(next!.toISOString(), "2026-06-22T08:00:00.000Z");
});

test("nextTriggerAt returns later today when still upcoming", () => {
  const now = new Date("2026-06-17T12:00:00.000Z");
  const next = nextTriggerAt(
    {
      reminderTime: "18:00",
      daysOfWeek: null,
      timeZone: "UTC",
    },
    now,
  );
  assert.equal(next!.toISOString(), "2026-06-17T18:00:00.000Z");
});
