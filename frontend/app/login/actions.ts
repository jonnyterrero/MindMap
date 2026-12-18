"use server";

import { revalidatePath } from "next/cache";
import { headers } from "next/headers";
import { redirect } from "next/navigation";
import { createClient, createServiceClient } from "@/lib/supabase-server";
import { AnalyticsEvent } from "@/lib/analytics-events";
import { captureServerEvent } from "@/lib/analytics-server";
import { getAppOrigin } from "@/lib/app-origin";
import {
  assertSignupAllowed,
  consumeInviteAfterSignup,
} from "@/lib/invite-gate";
import { rejectIfPwnedPassword } from "@/lib/pwned-passwords";
import {
  checkAndRecordSignupAttempt,
  clientIpFingerprint,
} from "@/lib/signup-rate-limit";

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

// ─── Sign In ────────────────────────────────────────────────────────────────
export async function signIn(formData: FormData) {
  const supabase = await createClient();

  const email = formData.get("email") as string;
  const password = formData.get("password") as string;

  const { error } = await supabase.auth.signInWithPassword({ email, password });

  if (error) {
    // A user whose email isn't confirmed yet can't sign in. Supabase surfaces
    // this as the `email_not_confirmed` code (older versions fold it into the
    // generic "Invalid login credentials"). Give these users a clear message
    // and a flag so the login page can offer to resend the confirmation link,
    // instead of leaving them staring at "invalid credentials" after signup.
    if (error.code === "email_not_confirmed") {
      return {
        error:
          "Your email isn't confirmed yet. Check your inbox for the confirmation link — we can resend it below.",
        needsConfirmation: true,
        email,
      };
    }
    // Return error message to show in the form
    return { error: error.message };
  }

  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (user) await captureServerEvent(user.id, AnalyticsEvent.SignedIn);

  revalidatePath("/", "layout");
  redirect("/home");
}

// ─── Sign Up ─────────────────────────────────────────────────────────────────
export async function signUp(formData: FormData) {
  const supabase = await createClient();
  const rpc = await asRpc(supabase);

  const email = formData.get("email") as string;
  const password = formData.get("password") as string;
  const inviteCode = (formData.get("inviteCode") as string | null) ?? "";

  // M3.2: coarse per-email / per-IP signup abuse guard (before Auth + email send).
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

  // M1.1: when INVITE_GATE_ENABLED, require invite code or approved waitlist.
  // Validate only here — consume after Auth succeeds so a failed signup does
  // not burn a one-shot invite.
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

  // When "Confirm email" is enabled in Supabase, signUp creates the user but
  // returns NO session — the account isn't usable until the email link is
  // clicked. Redirecting to /home here (as this did before) dropped the user
  // into a route with no auth cookie, so the (app) layout immediately bounced
  // them back to /login and left the client router cache stale (the "had to
  // refresh for the page to load" symptom). Instead, tell the UI to show a
  // "check your inbox" state and stop.
  //
  // This branch also covers Supabase's email-enumeration guard: signing up an
  // address that already exists returns a user with no session and no error.
  // Showing the same confirmation screen avoids leaking which emails are
  // registered.
  if (!data.session) {
    if (data.user) {
      await recordBetaAdmission(data.user.id, gate.via, inviteCodeId);
      await captureServerEvent(data.user.id, AnalyticsEvent.SignedUp);
    }
    return { confirmEmail: true, email };
  }

  // Confirmation disabled — a real session exists, so the user is signed in.
  // Home is the daily hub; the app layout still sends new accounts through
  // consent and onboarding before they can stay there.
  if (data.user) {
    await recordBetaAdmission(data.user.id, gate.via, inviteCodeId);
    await captureServerEvent(data.user.id, AnalyticsEvent.SignedUp);
  }
  revalidatePath("/", "layout");
  redirect("/home");
}

// ─── Resend Confirmation Email ───────────────────────────────────────────────
export async function resendConfirmation(email: string) {
  if (!email) return { error: "Email is required." };

  const supabase = await createClient();
  const origin = await getAppOrigin();

  const { error } = await supabase.auth.resend({
    type: "signup",
    email,
    options: { emailRedirectTo: `${origin}/auth/confirm` },
  });

  if (error) return { error: error.message };

  // Same neutral message whether or not the address has a pending signup, so
  // this doesn't leak which emails are registered.
  return {
    success:
      "If that account needs confirming, we've sent a new link. Check your inbox (and spam).",
  };
}

// ─── Sign Out ─────────────────────────────────────────────────────────────────
export async function signOut() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (user) {
    await captureServerEvent(user.id, AnalyticsEvent.SignedOut);
    // Stop server push to this account's devices after logout.
    await supabase
      .from("device_push_tokens")
      .update({ is_active: false })
      .eq("user_id", user.id)
      .eq("is_active", true);
  }
  await supabase.auth.signOut();
  revalidatePath("/", "layout");
  redirect("/login");
}

// ─── Forgot Password ─────────────────────────────────────────────────────────
export async function forgotPassword(formData: FormData) {
  const supabase = await createClient();
  const email = formData.get("email") as string;

  if (!email) return { error: "Email is required." };

  const origin = await getAppOrigin();
  const { error } = await supabase.auth.resetPasswordForEmail(email, {
    redirectTo: `${origin}/auth/confirm?next=/reset-password`,
  });

  if (error) return { error: error.message };

  // Always return the same success message so the endpoint doesn't leak
  // which addresses are registered.
  return {
    success:
      "If an account exists for that email, we've sent password reset instructions.",
  };
}

// ─── Update Password (after recovery OTP) ────────────────────────────────────
export async function updatePassword(formData: FormData) {
  const supabase = await createClient();
  const password = formData.get("password") as string;
  const confirm = formData.get("confirm") as string;

  if (!password || password.length < 8) {
    return { error: "Password must be at least 8 characters." };
  }
  if (password !== confirm) {
    return { error: "Passwords do not match." };
  }

  const pwnedError = await rejectIfPwnedPassword(password);
  if (pwnedError) return { error: pwnedError };

  const { error } = await supabase.auth.updateUser({ password });
  if (error) return { error: error.message };

  revalidatePath("/", "layout");
  redirect("/home");
}
