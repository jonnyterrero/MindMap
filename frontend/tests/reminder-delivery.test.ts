import { test } from "node:test";
import assert from "node:assert/strict";
import {
  classifyProviderError,
  decideDelivery,
  finalizeOccurrenceStatus,
  GENERIC_REMINDER_BODY,
  GENERIC_REMINDER_TITLE,
  isRateLimited,
  MAX_SENDS_PER_USER_PER_HOUR,
  reminderNotificationCopy,
  shouldDeactivateToken,
  shouldScheduleLocalNotifications,
} from "../lib/reminders/delivery";

test("reminderNotificationCopy is always generic (no health content)", () => {
  const copy = reminderNotificationCopy("Medication");
  assert.equal(copy.title, GENERIC_REMINDER_TITLE);
  assert.equal(copy.body, GENERIC_REMINDER_BODY);
  assert.ok(!/mood|journal|diagnos|medication|anxiety/i.test(copy.title + copy.body));
});

test("decideDelivery sends push when opted in with tokens", () => {
  const d = decideDelivery({
    optIn: { pushOptIn: true, emailOptIn: false },
    activeTokenCount: 2,
    rateLimit: { sendsInLastHour: 0 },
    attemptCount: 1,
  });
  assert.equal(d.action, "send_push");
});

test("decideDelivery falls back to email when push has no devices", () => {
  const d = decideDelivery({
    optIn: { pushOptIn: true, emailOptIn: true },
    activeTokenCount: 0,
    rateLimit: { sendsInLastHour: 0 },
    attemptCount: 1,
  });
  assert.equal(d.action, "send_email_only");
});

test("decideDelivery skips when both channels opted out", () => {
  const d = decideDelivery({
    optIn: { pushOptIn: false, emailOptIn: false },
    activeTokenCount: 1,
    rateLimit: { sendsInLastHour: 0 },
    attemptCount: 1,
  });
  assert.equal(d.action, "skip");
});

test("decideDelivery retries later when rate limited", () => {
  const d = decideDelivery({
    optIn: { pushOptIn: true, emailOptIn: true },
    activeTokenCount: 1,
    rateLimit: { sendsInLastHour: MAX_SENDS_PER_USER_PER_HOUR },
    attemptCount: 1,
  });
  assert.equal(d.action, "retry_later");
  assert.equal(isRateLimited({ sendsInLastHour: MAX_SENDS_PER_USER_PER_HOUR }), true);
});

test("classifyProviderError marks dead tokens and transient outages", () => {
  assert.equal(classifyProviderError("fcm", 404, "UNREGISTERED"), "invalid_token");
  assert.equal(classifyProviderError("apns", 410, "Unregistered"), "invalid_token");
  assert.equal(classifyProviderError("fcm", 503, "unavailable"), "transient_failure");
  assert.equal(classifyProviderError("expo", 400, "bad request"), "permanent_failure");
  assert.equal(classifyProviderError("web_push", 200, "ok"), "permanent_failure");
});

test("finalizeOccurrenceStatus retries transient failures", () => {
  assert.equal(
    finalizeOccurrenceStatus({
      anySent: false,
      anyTransient: true,
      attemptCount: 2,
      skipped: false,
    }),
    "pending",
  );
  assert.equal(
    finalizeOccurrenceStatus({
      anySent: true,
      anyTransient: true,
      attemptCount: 1,
      skipped: false,
    }),
    "triggered",
  );
  assert.equal(
    finalizeOccurrenceStatus({
      anySent: false,
      anyTransient: false,
      attemptCount: 1,
      skipped: true,
    }),
    "missed",
  );
});

test("shouldDeactivateToken only for invalid_token", () => {
  assert.equal(shouldDeactivateToken("invalid_token"), true);
  assert.equal(shouldDeactivateToken("transient_failure"), false);
  assert.equal(shouldDeactivateToken("sent"), false);
});

test("shouldScheduleLocalNotifications dedupes against server push", () => {
  assert.equal(
    shouldScheduleLocalNotifications({
      isNative: true,
      pushOptIn: true,
      hasActivePushToken: true,
    }),
    false,
  );
  assert.equal(
    shouldScheduleLocalNotifications({
      isNative: true,
      pushOptIn: true,
      hasActivePushToken: false,
    }),
    true,
  );
  assert.equal(
    shouldScheduleLocalNotifications({
      isNative: false,
      pushOptIn: true,
      hasActivePushToken: true,
    }),
    false,
  );
});
