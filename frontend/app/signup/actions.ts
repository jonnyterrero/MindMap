"use server";

import { signUp as baseSignUp, resendConfirmation } from "@/app/login/actions";
import {
  attributionFromFormData,
  hasAttributionSignal,
} from "@/lib/attribution";
import { createServiceClient } from "@/lib/supabase-server";

export { resendConfirmation };

/**
 * Stash first-touch attribution (UTM/ref/referrer host) keyed by email hash
 * so the DB trigger can promote it when the profile row is created.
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

/** Signup entry used by the open-beta form — persists attribution then delegates. */
export async function signUp(formData: FormData) {
  await stashAttributionFromForm(formData);
  return baseSignUp(formData);
}
