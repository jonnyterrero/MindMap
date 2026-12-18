import type { SupabaseClient } from "@supabase/supabase-js";

/**
 * Per-user daily quotas for the four user-initiated AI endpoints.
 * The cron report job is exempt (server-initiated, capped separately).
 * Values are deliberately generous for real use but stop runaway loops
 * and scripted abuse from burning Anthropic spend.
 */
export const AI_DAILY_LIMITS = {
  chat: 150,
  journal_reflection: 25,
  voice_sentiment: 40,
  report: 6,
} as const;

export type AiEndpoint = keyof typeof AI_DAILY_LIMITS;

export type QuotaResult = {
  allowed: boolean;
  used: number;
  quota: number;
  /**
   * True when the quota RPC/DB check itself failed. Callers must fail closed
   * (do not call Anthropic) and surface a calm 503/retry message — never
   * treat this as a soft allow.
   */
  unavailable?: boolean;
};

export type AiQuotaDenial = {
  status: 429 | 503;
  message: string;
};

/**
 * Atomically consume one unit of the caller's daily quota for an endpoint.
 *
 * Fails closed on RPC errors: an unbounded Anthropic bill is worse than a
 * brief "try again" while the DB is unhealthy. Endpoints are already
 * auth-gated; this only protects cost.
 */
export async function consumeAiQuota(
  supabase: SupabaseClient,
  endpoint: AiEndpoint,
): Promise<QuotaResult> {
  const quota = AI_DAILY_LIMITS[endpoint];
  const { data, error } = await supabase.rpc("rpc_consume_ai_quota", {
    p_endpoint: endpoint,
    p_limit: quota,
  });

  if (error) {
    console.error(`[ai-rate-limit] rpc_consume_ai_quota failed for ${endpoint}:`, error.message);
    return { allowed: false, used: 0, quota, unavailable: true };
  }

  const row = Array.isArray(data) ? data[0] : data;
  if (!row) {
    console.error(`[ai-rate-limit] rpc_consume_ai_quota returned empty for ${endpoint}`);
    return { allowed: false, used: 0, quota, unavailable: true };
  }
  return { allowed: Boolean(row.allowed), used: Number(row.used), quota: Number(row.quota) };
}

/** Friendly copy for limit-reached states, shared by the call sites. */
export function quotaExceededMessage(endpoint: AiEndpoint): string {
  switch (endpoint) {
    case "chat":
      return "You've reached today's companion chat limit. It resets at midnight UTC — see you tomorrow.";
    case "journal_reflection":
      return "You've reached today's AI reflection limit. It resets at midnight UTC.";
    case "voice_sentiment":
      return "Daily voice analysis limit reached — your note was still saved.";
    case "report":
      return "You've reached today's report generation limit. It resets at midnight UTC.";
  }
}

/** Calm retry copy when the quota service itself is unavailable. */
export function quotaUnavailableMessage(_endpoint?: AiEndpoint): string {
  return "AI is temporarily unavailable. Please try again in a moment.";
}

/**
 * Map a quota result to an HTTP denial (429 exceeded / 503 unavailable),
 * or null when the request may proceed to Anthropic.
 */
export function aiQuotaDenial(
  result: QuotaResult,
  endpoint: AiEndpoint,
): AiQuotaDenial | null {
  if (result.allowed) return null;
  if (result.unavailable) {
    return { status: 503, message: quotaUnavailableMessage(endpoint) };
  }
  return { status: 429, message: quotaExceededMessage(endpoint) };
}

/**
 * Enforce daily AI quota before running paid model work.
 * When denied, `run` is never invoked (Anthropic must not be called).
 */
export async function withAiQuota<T>(
  supabase: SupabaseClient,
  endpoint: AiEndpoint,
  run: () => Promise<T>,
): Promise<{ ok: true; value: T } | { ok: false; status: 429 | 503; message: string }> {
  const result = await consumeAiQuota(supabase, endpoint);
  const denial = aiQuotaDenial(result, endpoint);
  if (denial) {
    return { ok: false, status: denial.status, message: denial.message };
  }
  return { ok: true, value: await run() };
}
