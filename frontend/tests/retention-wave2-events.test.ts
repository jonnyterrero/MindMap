import { test } from "node:test";
import assert from "node:assert/strict";
import {
  RetentionWave2Event,
  retentionDayClientDedupeKey,
  retentionDayDedupeCookie,
  retentionDayEventName,
  retentionDayForOffset,
  retentionWave2Props,
} from "../lib/retention/events";

test("wave-2 retention event names are stable PHI-free strings", () => {
  assert.equal(RetentionWave2Event.CheckinRetainedD3, "checkin_retained_d3");
  assert.equal(RetentionWave2Event.CheckinRetainedD14, "checkin_retained_d14");
  assert.equal(RetentionWave2Event.CheckinRetainedD30, "checkin_retained_d30");
  assert.equal(RetentionWave2Event.RecapViewed, "recap_viewed");
  assert.equal(
    RetentionWave2Event.SmartReminderAccepted,
    "smart_reminder_accepted",
  );
});

test("retention day helpers map offsets and keep empty props", () => {
  assert.equal(retentionDayForOffset(3), 3);
  assert.equal(retentionDayForOffset(14), 14);
  assert.equal(retentionDayForOffset(30), 30);
  assert.equal(retentionDayForOffset(7), null);
  assert.equal(retentionDayEventName(3), "checkin_retained_d3");
  assert.deepEqual(retentionWave2Props(), {});
  assert.equal(retentionDayClientDedupeKey(14), "mindmap.retention-day.d14");
  assert.equal(retentionDayDedupeCookie(30), "mm_ret_d30");
});
