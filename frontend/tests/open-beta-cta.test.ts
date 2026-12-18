import { test } from "node:test";
import assert from "node:assert/strict";
import {
  getClosingCtaCopy,
  getPrimarySignupCta,
  getSecondaryInviteCta,
  getWaitlistPageCopy,
} from "../lib/open-beta-cta";
import { isInviteGateEnabled } from "../lib/invite-gate-flag";

test("open beta: primary CTA is Start free beta → /signup", () => {
  assert.equal(isInviteGateEnabled({ INVITE_GATE_ENABLED: "false" }), false);
  assert.deepEqual(getPrimarySignupCta(false), {
    href: "/signup",
    label: "Start free beta",
  });
  assert.equal(getSecondaryInviteCta(false), null);
});

test("invite gate on: primary CTA is Join waitlist + Have an invite?", () => {
  assert.equal(isInviteGateEnabled({ INVITE_GATE_ENABLED: "true" }), true);
  assert.deepEqual(getPrimarySignupCta(true), {
    href: "/waitlist",
    label: "Join waitlist",
  });
  assert.deepEqual(getSecondaryInviteCta(true), {
    href: "/signup",
    label: "Have an invite?",
  });
});

test("closing copy does not claim invite-only when open beta", () => {
  const open = getClosingCtaCopy(false);
  assert.match(open, /free beta/i);
  assert.doesNotMatch(open, /waitlist|invite/i);

  const gated = getClosingCtaCopy(true);
  assert.match(gated, /waitlist/i);
  assert.match(gated, /invite/i);
});

test("waitlist page copy when open beta points visitors to signup", () => {
  const open = getWaitlistPageCopy(false);
  assert.match(open.title, /open beta/i);
  assert.match(open.description, /no invite/i);
  assert.equal(open.showSignupLink, true);

  const gated = getWaitlistPageCopy(true);
  assert.match(gated.title, /private beta/i);
  assert.match(gated.description, /invite-only/i);
});

test("default env (unset INVITE_GATE_ENABLED) is open beta", () => {
  assert.equal(isInviteGateEnabled({}), false);
  assert.equal(getPrimarySignupCta(isInviteGateEnabled({})).label, "Start free beta");
});
