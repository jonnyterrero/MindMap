/**
 * Private-beta invite / waitlist gate (M1.1).
 *
 * When INVITE_GATE_ENABLED is truthy, signup requires either:
 *   - a valid invite code (validated, then consumed only after Auth succeeds), or
 *   - an approved waitlist email (rpc_waitlist_email_approved).
 *
 * When the flag is off, signup stays open (friends/dogfood).
 */
import { isInviteGateEnabled } from "./invite-gate-flag";

export { isInviteGateEnabled };

export type GateResult =
  | {
      allowed: true;
      via: "gate_off" | "invite" | "waitlist_approved";
      inviteCode?: string;
    }
  | { allowed: false; error: string };

/** Minimal RPC surface so unit tests can stub without Supabase.
 * Supabase-js returns a thenable builder from `.rpc()` — accept any thenable
 * that resolves to `{ data, error }`.
 */
export type InviteRpcResult = {
  data: unknown;
  error: { message: string } | null;
};

export type InviteRpcClient = {
  rpc(
    fn: string,
    args?: Record<string, unknown>,
  ): InviteRpcResult | PromiseLike<InviteRpcResult>;
};

function normalizeEmail(email: string): string {
  return email.trim().toLowerCase();
}

function firstRow(data: unknown): Record<string, unknown> | null {
  if (Array.isArray(data)) {
    const row = data[0];
    return row && typeof row === "object"
      ? (row as Record<string, unknown>)
      : null;
  }
  if (data && typeof data === "object") return data as Record<string, unknown>;
  return null;
}

/**
 * Check whether signup may proceed. Does NOT consume invite codes — call
 * `consumeInviteAfterSignup` only after Auth account creation succeeds so a
 * rejected password / Auth failure does not burn a one-shot invite.
 */
export async function assertSignupAllowed(options: {
  email: string;
  inviteCode?: string | null;
  env?: Partial<NodeJS.ProcessEnv>;
  rpc: InviteRpcClient;
}): Promise<GateResult> {
  const env = options.env ?? process.env;
  if (!isInviteGateEnabled(env)) {
    return { allowed: true, via: "gate_off" };
  }

  const email = normalizeEmail(options.email);
  const code = (options.inviteCode ?? "").trim();

  if (!email || !email.includes("@")) {
    return { allowed: false, error: "Enter a valid email address." };
  }

  if (code) {
    const { data, error } = await options.rpc.rpc("rpc_validate_invite_code", {
      p_code: code,
      p_email: email,
    });
    if (error) {
      console.error("[invite-gate] rpc_validate_invite_code failed:", error.message);
      return {
        allowed: false,
        error: "Could not verify invite code. Try again in a moment.",
      };
    }
    const row = firstRow(data);
    if (row?.ok) {
      return { allowed: true, via: "invite", inviteCode: code };
    }
    return {
      allowed: false,
      error:
        (typeof row?.message === "string" && row.message) ||
        "That invite code is not valid.",
    };
  }

  const { data: approved, error: approvedErr } = await options.rpc.rpc(
    "rpc_waitlist_email_approved",
    { p_email: email },
  );
  if (approvedErr) {
    console.error(
      "[invite-gate] rpc_waitlist_email_approved failed:",
      approvedErr.message,
    );
    return {
      allowed: false,
      error: "Could not verify waitlist status. Try again in a moment.",
    };
  }
  if (approved === true) {
    return { allowed: true, via: "waitlist_approved" };
  }

  return {
    allowed: false,
    error:
      "Private beta is invite-only. Join the waitlist or enter a valid invite code.",
  };
}

/**
 * Consume an invite after Auth signup succeeded. Returns invite_id when
 * available. Failures are logged but should not undo the new account — the
 * caller still records admission.
 */
export async function consumeInviteAfterSignup(options: {
  email: string;
  inviteCode: string;
  rpc: InviteRpcClient;
}): Promise<{ ok: boolean; inviteId: string | null; message?: string }> {
  const email = normalizeEmail(options.email);
  const code = options.inviteCode.trim();
  if (!code) return { ok: false, inviteId: null, message: "missing code" };

  const { data, error } = await options.rpc.rpc("rpc_consume_invite_code", {
    p_code: code,
    p_email: email,
  });
  if (error) {
    console.error("[invite-gate] post-signup consume failed:", error.message);
    return { ok: false, inviteId: null, message: error.message };
  }
  const row = firstRow(data);
  if (row?.ok) {
    const inviteId =
      typeof row.invite_id === "string" ? row.invite_id : null;
    return { ok: true, inviteId };
  }
  console.warn(
    "[invite-gate] post-signup consume rejected:",
    typeof row?.message === "string" ? row.message : "unknown",
  );
  return {
    ok: false,
    inviteId: null,
    message: typeof row?.message === "string" ? row.message : "consume failed",
  };
}

/** Join the public waitlist (rate-limited in SQL). */
export async function joinWaitlistWithRpc(
  rpc: InviteRpcClient,
  options: {
    email: string;
    conditionInterest?: string | null;
    consentContact: boolean;
    clientFingerprint?: string | null;
  },
): Promise<{ ok: boolean; message: string }> {
  const { data, error } = await rpc.rpc("rpc_join_waitlist", {
    p_email: options.email,
    p_condition_interest: options.conditionInterest ?? null,
    p_consent_contact: options.consentContact,
    p_client_fingerprint: options.clientFingerprint ?? null,
  });
  if (error) {
    console.error("[invite-gate] rpc_join_waitlist failed:", error.message);
    return { ok: false, message: "Could not join the waitlist. Try again later." };
  }
  const row = firstRow(data);
  return {
    ok: Boolean(row?.ok),
    message:
      (typeof row?.message === "string" && row.message) ||
      (row?.ok ? "Joined." : "Could not join."),
  };
}
