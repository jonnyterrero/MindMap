"use server";

import { createClient } from "@/lib/supabase-server";
import { revalidatePath } from "next/cache";

export type UpsertPushTokenInput = {
  token: string;
  platform: "ios" | "android";
  provider: "fcm" | "apns" | "expo";
  deviceId?: string | null;
  appVersion?: string | null;
  osVersion?: string | null;
};

/**
 * Upsert the caller's device push token (RLS: auth.uid() = user_id).
 * Does NOT change push_notifications_opt_in — consent stays separate from
 * token refresh so an account-level opt-out survives app relaunches.
 */
export async function upsertDevicePushToken(
  input: UpsertPushTokenInput,
): Promise<{ error: string } | { id: string }> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const token = input.token?.trim();
  if (!token || token.length < 8) return { error: "Invalid push token." };
  if (!["ios", "android"].includes(input.platform)) {
    return { error: "Unsupported platform." };
  }
  if (!["fcm", "apns", "expo"].includes(input.provider)) {
    return { error: "Unsupported provider." };
  }

  const { data, error } = await supabase
    .from("device_push_tokens")
    .upsert(
      {
        user_id: user.id,
        platform: input.platform,
        provider: input.provider,
        token,
        device_id: input.deviceId ?? null,
        app_version: input.appVersion ?? null,
        os_version: input.osVersion ?? null,
        is_active: true,
        last_seen_at: new Date().toISOString(),
      },
      { onConflict: "provider,token" },
    )
    .select("id")
    .maybeSingle();

  if (error) return { error: error.message };

  revalidatePath("/settings");
  return { id: data?.id ?? "ok" };
}

/** Explicit account-level push consent (separate from OS permission / tokens). */
export async function setPushNotificationsOptIn(
  enabled: boolean,
): Promise<{ error: string } | { success: true }> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const { error } = await supabase.from("user_privacy_settings").upsert(
    {
      user_id: user.id,
      push_notifications_opt_in: enabled,
    },
    { onConflict: "user_id" },
  );
  if (error) return { error: error.message };

  if (!enabled) {
    await supabase
      .from("device_push_tokens")
      .update({ is_active: false })
      .eq("user_id", user.id)
      .eq("is_active", true);
  }

  revalidatePath("/settings");
  return { success: true };
}

/** Soft-deactivate all of the caller's push tokens (logout / revoke). */
export async function deactivateMyPushTokens(): Promise<{ error?: string }> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const { error } = await supabase
    .from("device_push_tokens")
    .update({ is_active: false })
    .eq("user_id", user.id)
    .eq("is_active", true);

  if (error) return { error: error.message };
  return {};
}

export async function getPushNotificationOptIn(): Promise<boolean> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return false;

  const { data } = await supabase
    .from("user_privacy_settings")
    .select("push_notifications_opt_in")
    .eq("user_id", user.id)
    .maybeSingle();

  return data?.push_notifications_opt_in === true;
}

export async function hasActivePushToken(): Promise<boolean> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return false;

  const { data } = await supabase
    .from("device_push_tokens")
    .select("id")
    .eq("user_id", user.id)
    .eq("is_active", true)
    .limit(1)
    .maybeSingle();

  return Boolean(data?.id);
}
