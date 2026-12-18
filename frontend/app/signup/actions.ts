"use server";

import { revalidatePath } from "next/cache";
import { headers } from "next/headers";
import { redirect } from "next/navigation";
import { resendConfirmation } from "@/app/login/actions";
import { AnalyticsEvent } from "@/lib/analytics-events";
import { captureServerEvent } from "@/lib/analytics-server";
import { getAppOrigin } from "@/lib/app-origin";
import {
  attributionFromFormData,
  hasAttributionSignal,
} from "@/lib/attribution";
import {
  assertSignupAllowed,
  consumeInviteAfterSignup,
} from "@/lib/invite-gate";
import { rejectIfPwnedPassword } from "@/lib/pwned-passwords";
import {
  checkAndRecordSignupAttempt,
  clientIpFingerprint,
} from "@/lib/signup-rate-limit";
import { createClient, createServiceClient } from "@/lib/supabase-server";

export { resendConfirmation };

async function asRpc(supabase: Awaited<ReturnType<typeof createClient>>) {
  return {
    rpc: (fn: string, args?: Record<string, unknown>) =>
      supabase.rpc(fn, args),
  };
}

async function recordBetaAdmission(
  userId: string,
  via: "invite" | "waitlist_approved" | "gate_off",
  inviteCodeId: string | null,
) {
  if (!process.env.SUPABASE_SERVICE_ROLE_KEY) {
    console.warn(
      "[invite-gate] SUPABASE_SERVICE_ROLE_KEY missing; cannot record beta admission.",
    );
    return;
  }
  try {
    const admin = await createServiceClient();
    const { error } = await admin.rpc("admin_record_beta_admission", {
      p_user_id: userId,
      p_via: via,
      p_invite_code_id: inviteCodeId,
    });
    if (error) {
      console.error("[invite-gate] admin_record_beta_admission:", error.message);
    }
  } catch (e) {
    console.error(
      "[invite-gate] admin_record_beta_admission failed:",
      e instanceof Error ? e.message : e,
    );
  }
}

/**
 * Stash first-touch attribution after abuse checks and before Auth creates
 * the user, so the profile trigger can promote the pending row.
 * Never stores journal/health data. Best-effort — never blocks signup.
 */
async function stashAttributionFromForm(formData: FormData): Promise<void> {
  const email = (formData.get("email") as string | null)?.trim() ?? "";
  if (!email) return;

  const snap = attributionFromFormData(formData);
  if (!hasAttributionSignal(snap)) return;

  if (!process.env.SUPABASE_SERVICE_ROLE_KEY) {
    console.warn(
      "[attribution] SUPABASE_SERVICE_ROLE_KEY missing; cannot stash signup attribution.",
    );
    return;
  }

  try {
    const admin = await createServiceClient();
    const { error } = await admin.rpc("admin_stash_pending_signup_attribution", {
      p_email: email,
      p_utm_source: snap.utm_source,
      p_utm_medium: snap.utm_medium,
      p_utm_campaign: snap.utm_campaign,
      p_ref_code: snap.ref,
      p_referrer_host: snap.referrer_host,
      p_captured_at: snap.captured_at,
    });
    if (error) {
      console.error(
        "[attribution] admin_stash_pending_signup_attribution:",
        error.message,
      );
    }
  } catch (e) {
    console.error(
      "[attribution] stash failed:",
      e instanceof Error ? e.message : e,
    );
  }
}

/**
 * Open-beta signup with attribution. Mirrors login/actions signUp so we can
 * persist UTM/ref only after rate-limit, password, and invite-gate checks —
 * without editing login/actions (parallel PR isolation).
 */
export async function signUp(formData: FormData) {
  const supabase = await createClient();
  const rpc = await asRpc(supabase);

  const email = formData.get("email") as string;
  const password = formData.get("password") as string;
  const inviteCode = (formData.get("inviteCode") as string | null) ?? "";

  let fingerprint: string | null = null;
  try {
    const h = await headers();
    fingerprint = clientIpFingerprint(
      h.get("x-forwarded-for"),
      h.get("x-real-ip"),
    );
  } catch {
    fingerprint = null;
  }
  const rate = checkAndRecordSignupAttempt({
    email,
    clientFingerprint: fingerprint,
  });
  if (!rate.allowed) {
    return { error: rate.error };
  }

  const pwnedError = await rejectIfPwnedPassword(password);
  if (pwnedError) return { error: pwnedError };

  const gate = await assertSignupAllowed({
    email,
    inviteCode,
    rpc,
  });
  if (!gate.allowed) {
    return { error: gate.error };
  }

  const origin = await getAppOrigin();
  if (!origin) {
    return {
      error:
        "App URL is not configured. Set NEXT_PUBLIC_APP_URL and try again.",
    };
  }

  // Persist attribution only after the request passed signup abuse checks,
  // and still before Auth so the profile trigger can promote it.
  await stashAttributionFromForm(formData);

  const { data, error } = await supabase.auth.signUp({
    email,
    password,
    options: {
      emailRedirectTo: `${origin}/auth/confirm`,
    },
  });

  if (error) {
    return { error: error.message };
  }

  let inviteCodeId: string | null = null;
  if (gate.via === "invite" && gate.inviteCode) {
    const consumed = await consumeInviteAfterSignup({
      email,
      inviteCode: gate.inviteCode,
      rpc,
    });
    inviteCodeId = consumed.inviteId;
  }

  if (!data.session) {
    if (data.user) {
      await recordBetaAdmission(data.user.id, gate.via, inviteCodeId);
      await captureServerEvent(data.user.id, AnalyticsEvent.SignedUp);
    }
    return { confirmEmail: true, email };
  }

  if (data.user) {
    await recordBetaAdmission(data.user.id, gate.via, inviteCodeId);
    await captureServerEvent(data.user.id, AnalyticsEvent.SignedUp);
  }
  revalidatePath("/", "layout");
  redirect("/home");
}
