import { test } from "node:test";
import assert from "node:assert/strict";
import type { SupabaseClient } from "@supabase/supabase-js";
import {
  AI_DAILY_LIMITS,
  aiQuotaDenial,
  consumeAiQuota,
  quotaExceededMessage,
  quotaUnavailableMessage,
  withAiQuota,
} from "../lib/ai-rate-limit";

type RpcResult = { data: unknown; error: { message: string } | null };

function mockSupabase(rpcImpl: () => RpcResult | Promise<RpcResult>): SupabaseClient {
  return {
    rpc: async () => rpcImpl(),
  } as unknown as SupabaseClient;
}

test("consumeAiQuota allows when RPC reports allowed", async () => {
  const supabase = mockSupabase(() => ({
    data: [{ allowed: true, used: 3, quota: AI_DAILY_LIMITS.chat }],
    error: null,
  }));
  const result = await consumeAiQuota(supabase, "chat");
  assert.deepEqual(result, {
    allowed: true,
    used: 3,
    quota: AI_DAILY_LIMITS.chat,
  });
  assert.equal(aiQuotaDenial(result, "chat"), null);
});

test("consumeAiQuota denies with 429 when quota exceeded", async () => {
  const supabase = mockSupabase(() => ({
    data: [{ allowed: false, used: AI_DAILY_LIMITS.chat, quota: AI_DAILY_LIMITS.chat }],
    error: null,
  }));
  const result = await consumeAiQuota(supabase, "chat");
  assert.equal(result.allowed, false);
  assert.equal(result.unavailable, undefined);
  const denial = aiQuotaDenial(result, "chat");
  assert.ok(denial);
  assert.equal(denial?.status, 429);
  assert.equal(denial?.message, quotaExceededMessage("chat"));
});

test("consumeAiQuota fails closed on RPC error (503, unavailable)", async () => {
  const supabase = mockSupabase(() => ({
    data: null,
    error: { message: "connection refused" },
  }));
  const result = await consumeAiQuota(supabase, "chat");
  assert.equal(result.allowed, false);
  assert.equal(result.unavailable, true);
  const denial = aiQuotaDenial(result, "chat");
  assert.ok(denial);
  assert.equal(denial?.status, 503);
  assert.equal(denial?.message, quotaUnavailableMessage("chat"));
});

test("consumeAiQuota fails closed on empty RPC payload", async () => {
  const supabase = mockSupabase(() => ({ data: null, error: null }));
  const result = await consumeAiQuota(supabase, "report");
  assert.equal(result.allowed, false);
  assert.equal(result.unavailable, true);
  assert.equal(aiQuotaDenial(result, "report")?.status, 503);
});

test("withAiQuota does not call Anthropic work when RPC errors (fail closed)", async () => {
  let anthropicCalled = false;
  const supabase = mockSupabase(() => ({
    data: null,
    error: { message: "db timeout" },
  }));

  const outcome = await withAiQuota(supabase, "chat", async () => {
    anthropicCalled = true;
    return "should-not-run";
  });

  assert.equal(anthropicCalled, false);
  assert.equal(outcome.ok, false);
  if (!outcome.ok) {
    assert.equal(outcome.status, 503);
    assert.match(outcome.message, /temporarily unavailable|try again/i);
  }
});

test("withAiQuota runs AI work when quota allows", async () => {
  let anthropicCalled = false;
  const supabase = mockSupabase(() => ({
    data: [{ allowed: true, used: 1, quota: AI_DAILY_LIMITS.journal_reflection }],
    error: null,
  }));

  const outcome = await withAiQuota(supabase, "journal_reflection", async () => {
    anthropicCalled = true;
    return { summary: "ok" };
  });

  assert.equal(anthropicCalled, true);
  assert.equal(outcome.ok, true);
  if (outcome.ok) {
    assert.deepEqual(outcome.value, { summary: "ok" });
  }
});

test("withAiQuota skips AI work on exceeded quota (429)", async () => {
  let anthropicCalled = false;
  const supabase = mockSupabase(() => ({
    data: [{ allowed: false, used: 25, quota: 25 }],
    error: null,
  }));

  const outcome = await withAiQuota(supabase, "journal_reflection", async () => {
    anthropicCalled = true;
    return "nope";
  });

  assert.equal(anthropicCalled, false);
  assert.equal(outcome.ok, false);
  if (!outcome.ok) {
    assert.equal(outcome.status, 429);
  }
});
