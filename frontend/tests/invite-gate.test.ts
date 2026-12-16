import { test } from "node:test";
import assert from "node:assert/strict";
import {
  assertSignupAllowed,
  consumeInviteAfterSignup,
  joinWaitlistWithRpc,
  type InviteRpcClient,
} from "../lib/invite-gate";
import { isInviteGateEnabled } from "../lib/invite-gate-flag";

function stubRpc(
  handlers: Record<
    string,
    (args?: Record<string, unknown>) => {
      data: unknown;
      error: { message: string } | null;
    }
  >,
): InviteRpcClient {
  return {
    async rpc(fn, args) {
      const handler = handlers[fn];
      if (!handler) return { data: null, error: { message: `unexpected rpc ${fn}` } };
      return handler(args);
    },
  };
}

test("isInviteGateEnabled accepts common truthy strings", () => {
  assert.equal(isInviteGateEnabled({ INVITE_GATE_ENABLED: "true" }), true);
  assert.equal(isInviteGateEnabled({ INVITE_GATE_ENABLED: "1" }), true);
  assert.equal(isInviteGateEnabled({ INVITE_GATE_ENABLED: "ON" }), true);
  assert.equal(isInviteGateEnabled({ INVITE_GATE_ENABLED: "false" }), false);
  assert.equal(isInviteGateEnabled({}), false);
});

test("assertSignupAllowed allows everyone when gate is off", async () => {
  const rpc = stubRpc({});
  const result = await assertSignupAllowed({
    email: "a@example.com",
    inviteCode: "",
    env: { INVITE_GATE_ENABLED: "false" },
    rpc,
  });
  assert.deepEqual(result, { allowed: true, via: "gate_off" });
});

test("assertSignupAllowed rejects missing invite when gate on", async () => {
  const rpc = stubRpc({
    rpc_waitlist_email_approved: () => ({ data: false, error: null }),
  });
  const result = await assertSignupAllowed({
    email: "a@example.com",
    inviteCode: "",
    env: { INVITE_GATE_ENABLED: "true" },
    rpc,
  });
  assert.equal(result.allowed, false);
  if (!result.allowed) {
    assert.match(result.error, /invite-only|waitlist/i);
  }
});

test("assertSignupAllowed validates invite without consuming", async () => {
  let consumed = false;
  const rpc = stubRpc({
    rpc_validate_invite_code: () => ({
      data: [{ ok: true, message: "Invite code looks good." }],
      error: null,
    }),
    rpc_consume_invite_code: () => {
      consumed = true;
      return {
        data: [{ ok: true, message: "Invite accepted.", invite_id: "x" }],
        error: null,
      };
    },
  });
  const result = await assertSignupAllowed({
    email: "a@example.com",
    inviteCode: "ABCD2345",
    env: { INVITE_GATE_ENABLED: "true" },
    rpc,
  });
  assert.deepEqual(result, {
    allowed: true,
    via: "invite",
    inviteCode: "ABCD2345",
  });
  assert.equal(consumed, false);
});

test("consumeInviteAfterSignup increments use after Auth success", async () => {
  const rpc = stubRpc({
    rpc_consume_invite_code: () => ({
      data: [{ ok: true, message: "Invite accepted.", invite_id: "inv-1" }],
      error: null,
    }),
  });
  const result = await consumeInviteAfterSignup({
    email: "a@example.com",
    inviteCode: "ABCD2345",
    rpc,
  });
  assert.deepEqual(result, { ok: true, inviteId: "inv-1" });
});

test("assertSignupAllowed accepts approved waitlist email without code", async () => {
  const rpc = stubRpc({
    rpc_waitlist_email_approved: () => ({ data: true, error: null }),
  });
  const result = await assertSignupAllowed({
    email: "approved@example.com",
    inviteCode: "",
    env: { INVITE_GATE_ENABLED: "yes" },
    rpc,
  });
  assert.deepEqual(result, { allowed: true, via: "waitlist_approved" });
});

test("assertSignupAllowed surfaces invalid invite message", async () => {
  const rpc = stubRpc({
    rpc_validate_invite_code: () => ({
      data: [{ ok: false, message: "That invite code is not valid." }],
      error: null,
    }),
  });
  const result = await assertSignupAllowed({
    email: "a@example.com",
    inviteCode: "NOPE",
    env: { INVITE_GATE_ENABLED: "true" },
    rpc,
  });
  assert.equal(result.allowed, false);
  if (!result.allowed) {
    assert.match(result.error, /not valid/i);
  }
});

test("joinWaitlistWithRpc requires consent path from SQL row", async () => {
  const rpc = stubRpc({
    rpc_join_waitlist: (args) => {
      assert.equal(args?.p_consent_contact, true);
      return {
        data: [{ ok: true, message: "Thanks — you are on the waitlist." }],
        error: null,
      };
    },
  });
  const result = await joinWaitlistWithRpc(rpc, {
    email: "b@example.com",
    consentContact: true,
    conditionInterest: "migraines",
  });
  assert.equal(result.ok, true);
  assert.match(result.message, /waitlist/i);
});
