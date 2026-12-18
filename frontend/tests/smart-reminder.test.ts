import { test } from "node:test";
import assert from "node:assert/strict";
import {
  SMART_REMINDER_MIN_CHECKINS,
  checkInReminderNeedsCustomization,
  formatDisplayTime,
  localMinutesSinceMidnight,
  medianNumber,
  minutesToReminderTime,
  pickCheckInReminderForAccept,
  roundToQuarterHour,
  suggestSmartReminderTime,
} from "../lib/retention/smart-reminder";

test("medianNumber handles odd and even lists", () => {
  assert.equal(medianNumber([]), null);
  assert.equal(medianNumber([3]), 3);
  assert.equal(medianNumber([1, 3, 5]), 3);
  assert.equal(medianNumber([1, 2, 3, 4]), 2.5);
});

test("roundToQuarterHour and minutesToReminderTime", () => {
  assert.equal(roundToQuarterHour(20 * 60 + 7), 20 * 60);
  assert.equal(roundToQuarterHour(20 * 60 + 8), 20 * 60 + 15);
  assert.equal(minutesToReminderTime(20 * 60 + 30), "20:30");
  assert.equal(formatDisplayTime("20:30"), "8:30 PM");
  assert.equal(formatDisplayTime("09:00"), "9:00 AM");
});

test("localMinutesSinceMidnight uses timezone wall clock", () => {
  // 2026-06-15 00:30 UTC → 20:30 previous evening in America/New_York (EDT).
  const minutes = localMinutesSinceMidnight(
    "2026-06-15T00:30:00.000Z",
    "America/New_York",
  );
  assert.equal(minutes, 20 * 60 + 30);
});

test("suggestSmartReminderTime requires ≥5 timestamps and returns calm copy", () => {
  const stamps = [
    "2026-06-15T00:30:00.000Z", // 20:30 ET
    "2026-06-16T00:35:00.000Z",
    "2026-06-17T00:25:00.000Z",
    "2026-06-18T00:40:00.000Z",
  ];
  assert.equal(
    suggestSmartReminderTime(stamps, "America/New_York"),
    null,
    "needs ≥5",
  );

  stamps.push("2026-06-19T00:30:00.000Z");
  assert.equal(stamps.length, SMART_REMINDER_MIN_CHECKINS);

  const suggestion = suggestSmartReminderTime(stamps, "America/New_York");
  assert.ok(suggestion);
  assert.equal(suggestion!.reminderTime, "20:30");
  assert.match(suggestion!.promptLine, /8:30 PM/);
  assert.match(suggestion!.promptLine, /gentle reminder/i);
  assert.doesNotMatch(suggestion!.promptLine, /streak|failed|missed|lost/i);
});

test("pickCheckInReminderForAccept prefers an active Check-in row", () => {
  const picked = pickCheckInReminderForAccept([
    { reminder_type: "Check-in", is_active: false, id: "off" },
    { reminder_type: "Medication", is_active: true, id: "med" },
    { reminder_type: "Check-in", is_active: true, id: "on" },
  ]);
  assert.equal(picked?.id, "on");

  const onlyDisabled = pickCheckInReminderForAccept([
    { reminder_type: "Check-in", is_active: false, id: "off" },
  ]);
  assert.equal(onlyDisabled?.id, "off");
  assert.equal(onlyDisabled?.is_active, false);
});

test("checkInReminderNeedsCustomization detects default / missing Check-in", () => {
  assert.equal(checkInReminderNeedsCustomization([]), true);
  assert.equal(
    checkInReminderNeedsCustomization([
      { reminder_time: "20:00:00", is_active: true },
    ]),
    true,
  );
  assert.equal(
    checkInReminderNeedsCustomization([
      { reminder_time: "20:30:00", is_active: true },
    ]),
    false,
  );
});
