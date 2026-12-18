import { test } from "node:test";
import assert from "node:assert/strict";
import {
  AnalyticsEvent,
  activationFirstCheckinProps,
  baselineCompletedProps,
  checkinRetentionProps,
  checkinSavedProps,
  emailOptInChangedProps,
  milestoneReachedProps,
  retentionEmailSentProps,
} from "../lib/analytics-events";

test("beta funnel event names are stable and PHI-free strings", () => {
  assert.equal(AnalyticsEvent.OnboardingCompleted, "onboarding_completed");
  assert.equal(AnalyticsEvent.ActivationFirstCheckin, "activation_first_checkin");
  assert.equal(AnalyticsEvent.CheckinRetainedD1, "checkin_retained_d1");
  assert.equal(AnalyticsEvent.CheckinRetainedD7, "checkin_retained_d7");
  assert.equal(AnalyticsEvent.BaselineCompleted, "baseline_completed");
  assert.equal(AnalyticsEvent.MilestoneReached, "milestone_reached");
  assert.equal(AnalyticsEvent.EmailOptInChanged, "email_opt_in_changed");
  assert.equal(AnalyticsEvent.RetentionEmailSent, "retention_email_sent");
  assert.equal(AnalyticsEvent.LandingCtaClicked, "landing_cta_clicked");
  assert.equal(AnalyticsEvent.SignupStarted, "signup_started");
  assert.equal(AnalyticsEvent.SignupCompleted, "signup_completed");
  assert.equal(AnalyticsEvent.ReferralLinkCopied, "referral_link_copied");
});

test("activation / retention / baseline helpers attach no free-text props", () => {
  assert.deepEqual(activationFirstCheckinProps(), {});
  assert.deepEqual(checkinRetentionProps(1), {});
  assert.deepEqual(checkinRetentionProps(7), {});
  assert.deepEqual(baselineCompletedProps(), {});
  assert.deepEqual(milestoneReachedProps(7), { day: 7 });
  assert.deepEqual(emailOptInChangedProps(true), { enabled: true });
  assert.deepEqual(retentionEmailSentProps("lapse_nudge"), {
    kind: "lapse_nudge",
  });
});

test("checkinSavedProps only allows safe booleans and capped counts", () => {
  assert.deepEqual(checkinSavedProps({ isNew: true }), { is_new: true });
  assert.deepEqual(checkinSavedProps({ isNew: false, checkInCount: 3 }), {
    is_new: false,
    check_in_count: 3,
  });
  assert.equal(
    checkinSavedProps({ isNew: true, checkInCount: 50_000 }).check_in_count,
    10_000,
  );
});
