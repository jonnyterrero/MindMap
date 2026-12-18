import { test } from "node:test";
import assert from "node:assert/strict";
import { addCalendarDays } from "../lib/local-date";
import {
  evaluateLapseNudge,
  evaluateWeeklyRecap,
  isCalendarMonday,
  mondayOnOrBefore,
} from "../lib/retention/email-eligibility";
import {
  signUnsubscribeToken,
  verifyUnsubscribeToken,
} from "../lib/retention/unsubscribe";

test("mondayOnOrBefore lands on Monday", () => {
  assert.equal(mondayOnOrBefore("2026-10-14"), "2026-10-12"); // Wed → Mon
  assert.equal(mondayOnOrBefore("2026-10-12"), "2026-10-12"); // Mon
  assert.equal(mondayOnOrBefore("2026-10-11"), "2026-10-05"); // Sun → prior Mon
  assert.equal(isCalendarMonday("2026-10-12"), true);
  assert.equal(isCalendarMonday("2026-10-13"), false);
});

test("lapse nudge eligible only for opted-in users 3–13 days inactive", () => {
  const today = "2026-10-20";
  const last = addCalendarDays(today, -5);
  const ok = evaluateLapseNudge({
    emailOptIn: true,
    lastCheckInDate: last,
    today,
    alreadySentForAnchor: false,
  });
  assert.equal(ok.eligible, true);
  assert.equal(ok.lapseAnchorDate, last);

  assert.equal(
    evaluateLapseNudge({
      emailOptIn: false,
      lastCheckInDate: last,
      today,
      alreadySentForAnchor: false,
    }).eligible,
    false,
  );

  assert.equal(
    evaluateLapseNudge({
      emailOptIn: true,
      lastCheckInDate: addCalendarDays(today, -2),
      today,
      alreadySentForAnchor: false,
    }).reason,
    "too_recent",
  );

  assert.equal(
    evaluateLapseNudge({
      emailOptIn: true,
      lastCheckInDate: addCalendarDays(today, -14),
      today,
      alreadySentForAnchor: false,
    }).reason,
    "inactive_past_window",
  );

  assert.equal(
    evaluateLapseNudge({
      emailOptIn: true,
      lastCheckInDate: last,
      today,
      alreadySentForAnchor: true,
    }).reason,
    "already_sent",
  );
});

test("weekly recap only on Mondays with ≥1 check-in in past 7 days", () => {
  const monday = "2026-10-12";
  const entries = [monday, addCalendarDays(monday, -2)];
  const ok = evaluateWeeklyRecap({
    emailOptIn: true,
    today: monday,
    entryDates: entries,
    alreadySentForPeriod: false,
  });
  assert.equal(ok.eligible, true);
  assert.equal(ok.periodStart, monday);
  assert.ok(ok.checkInsInPast7 >= 1);

  assert.equal(
    evaluateWeeklyRecap({
      emailOptIn: true,
      today: "2026-10-13",
      entryDates: entries,
      alreadySentForPeriod: false,
    }).reason,
    "not_monday",
  );

  assert.equal(
    evaluateWeeklyRecap({
      emailOptIn: true,
      today: monday,
      entryDates: [],
      alreadySentForPeriod: false,
    }).reason,
    "no_check_ins_this_week",
  );

  assert.equal(
    evaluateWeeklyRecap({
      emailOptIn: true,
      today: monday,
      entryDates: entries,
      alreadySentForPeriod: true,
    }).reason,
    "already_sent",
  );
});

test("unsubscribe tokens round-trip and reject tampering", () => {
  const secret = "test-unsub-secret";
  const userId = "11111111-2222-3333-4444-555555555555";
  const token = signUnsubscribeToken(userId, secret);
  assert.equal(verifyUnsubscribeToken(token, secret), userId);
  assert.equal(verifyUnsubscribeToken(token + "x", secret), null);
  assert.equal(verifyUnsubscribeToken(token, "other-secret"), null);
});
