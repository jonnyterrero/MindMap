/**
 * send-reminder — process due reminder_occurrences with real push/email.
 *
 * Auth: Bearer CRON_SECRET, or Vault cron_secret via cron_secret_matches
 * when env is missing/out of sync. Never accept the service role as bearer.
 * Privacy: notification title/body are always generic.
 */
import { createClient } from "https://esm.sh/@supabase/supabase-js@2.45.4";
import { jsonResponse, requireCronSecret } from "../_shared/cron_auth.ts";
import {
  decideDelivery,
  finalizeOccurrenceStatus,
  reminderNotificationCopy,
  shouldDeactivateToken,
  STALE_PROCESSING_MS,
  type OptInState,
} from "../_shared/delivery_policy.ts";
import { dispatchPush, sendEmailResend } from "../_shared/push_providers.ts";

const SUPABASE_URL = Deno.env.get("SUPABASE_URL")!;
const SERVICE_ROLE = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
const BATCH_LIMIT = 100;

type Occurrence = {
  id: string;
  reminder_id: string;
  user_id: string;
  scheduled_for: string;
  attempt_count: number | null;
  status: string;
  processing_started_at: string | null;
};

type DeviceToken = {
  id: string;
  user_id: string;
  platform: "ios" | "android" | "web";
  provider: "apns" | "fcm" | "expo" | "web_push";
  token: string;
};

Deno.serve(async (req) => {
  const admin = createClient(SUPABASE_URL, SERVICE_ROLE, {
    auth: { persistSession: false },
  });

  const authErr = await requireCronSecret(req, admin);
  if (authErr) return authErr;

  // Best-effort: materialize occurrences if migration 034 is applied.
  try {
    await admin.rpc("generate_reminder_occurrences", { horizon_hours: 48 });
  } catch (err) {
    console.warn(
      "generate_reminder_occurrences RPC unavailable:",
      err instanceof Error ? err.message : err,
    );
  }

  const now = new Date();
  const nowIso = now.toISOString();
  const staleBefore = new Date(now.getTime() - STALE_PROCESSING_MS).toISOString();

  // Reclaim stale processing rows so crashes retry.
  await admin
    .from("reminder_occurrences")
    .update({ status: "pending", processing_started_at: null })
    .eq("status", "processing")
    .lt("processing_started_at", staleBefore);

  const { data: due, error: dueErr } = await admin
    .from("reminder_occurrences")
    .select(
      "id, reminder_id, user_id, scheduled_for, attempt_count, status, processing_started_at",
    )
    .eq("status", "pending")
    .lte("scheduled_for", nowIso)
    .order("scheduled_for", { ascending: true })
    .limit(BATCH_LIMIT);

  if (dueErr) return jsonResponse({ error: dueErr.message }, 500);
  if (!due || due.length === 0) return jsonResponse({ ok: true, processed: 0 });

  const copy = reminderNotificationCopy();
  let sent = 0;
  let failed = 0;
  let skipped = 0;

  for (const occ of due as Occurrence[]) {
    const attemptCount = (occ.attempt_count ?? 0) + 1;
    const { data: claimed } = await admin
      .from("reminder_occurrences")
      .update({
        status: "processing",
        processing_started_at: nowIso,
        last_attempt_at: nowIso,
        attempt_count: attemptCount,
      })
      .eq("id", occ.id)
      .eq("status", "pending")
      .select("id")
      .maybeSingle();
    if (!claimed) continue;

    // Stale occurrences: reminder deleted or deactivated after materialization.
    const { data: reminderRow } = await admin
      .from("mindmap_reminders")
      .select("id, is_active")
      .eq("id", occ.reminder_id)
      .maybeSingle();
    if (!reminderRow || reminderRow.is_active !== true) {
      await admin
        .from("reminder_occurrences")
        .update({
          status: "cancelled",
          processing_started_at: null,
          last_error: !reminderRow ? "reminder deleted" : "reminder inactive",
        })
        .eq("id", occ.id);
      skipped++;
      continue;
    }

    const [{ data: privacy }, { data: tokens }, rateLimitRes] =
      await Promise.all([
        admin
          .from("user_privacy_settings")
          .select("push_notifications_opt_in, email_notifications_opt_in")
          .eq("user_id", occ.user_id)
          .maybeSingle(),
        admin
          .from("device_push_tokens")
          .select("id, user_id, platform, provider, token")
          .eq("user_id", occ.user_id)
          .eq("is_active", true),
        admin
          .from("notification_delivery_log")
          .select("id", { count: "exact", head: true })
          .eq("user_id", occ.user_id)
          .eq("status", "sent")
          .gte(
            "sent_at",
            new Date(now.getTime() - 60 * 60_000).toISOString(),
          ),
      ]);

    const optIn: OptInState = {
      pushOptIn: privacy?.push_notifications_opt_in === true,
      emailOptIn: privacy?.email_notifications_opt_in === true,
    };
    const activeTokens = (tokens ?? []) as DeviceToken[];
    const sendsInLastHour = rateLimitRes.count ?? 0;

    const decision = decideDelivery({
      optIn,
      activeTokenCount: activeTokens.length,
      sendsInLastHour,
      attemptCount,
    });

    if (decision.action === "retry_later") {
      await admin
        .from("reminder_occurrences")
        .update({
          status: "pending",
          processing_started_at: null,
          last_error: decision.reason,
        })
        .eq("id", occ.id);
      skipped++;
      continue;
    }

    if (decision.action === "skip") {
      await admin.from("notification_delivery_log").insert({
        user_id: occ.user_id,
        reminder_id: occ.reminder_id,
        channel: "push",
        title: copy.title,
        body: copy.body,
        status: "cancelled",
        error_message: decision.reason,
        scheduled_for: occ.scheduled_for,
      });
      await admin
        .from("reminder_occurrences")
        .update({
          status: "missed",
          processing_started_at: null,
          last_error: decision.reason,
        })
        .eq("id", occ.id);
      skipped++;
      continue;
    }

    let anySent = false;
    let anyTransient = false;
    let lastError: string | null = null;

    if (decision.action === "send_push") {
      for (const t of activeTokens) {
        const result = await dispatchPush(
          t.provider,
          t.token,
          copy.title,
          copy.body,
        );
        if (result.kind === "sent") {
          anySent = true;
          sent++;
          await admin.from("notification_delivery_log").insert({
            user_id: occ.user_id,
            reminder_id: occ.reminder_id,
            device_token_id: t.id,
            channel: "push",
            title: copy.title,
            body: copy.body,
            status: "sent",
            provider_message_id: result.providerMessageId ?? null,
            scheduled_for: occ.scheduled_for,
            sent_at: new Date().toISOString(),
          });
        } else {
          if (result.kind === "transient_failure") anyTransient = true;
          lastError = result.errorMessage ?? result.kind;
          failed++;
          await admin.from("notification_delivery_log").insert({
            user_id: occ.user_id,
            reminder_id: occ.reminder_id,
            device_token_id: t.id,
            channel: "push",
            title: copy.title,
            body: copy.body,
            status: "failed",
            error_message: lastError,
            scheduled_for: occ.scheduled_for,
          });
          if (shouldDeactivateToken(result.kind)) {
            await admin
              .from("device_push_tokens")
              .update({ is_active: false })
              .eq("id", t.id);
          }
        }
      }

      // Email fallback when push opted in but every token failed permanently
      // or no delivery succeeded, and email is allowed.
      if (!anySent && optIn.emailOptIn && !anyTransient) {
        const emailResult = await sendReminderEmail(
          admin,
          occ,
          copy.title,
          copy.body,
        );
        if (emailResult.sent) {
          anySent = true;
          sent++;
        } else if (emailResult.transient) {
          anyTransient = true;
          lastError = emailResult.error;
          failed++;
        } else {
          lastError = emailResult.error;
          failed++;
        }
      }
    } else if (decision.action === "send_email_only") {
      const emailResult = await sendReminderEmail(
        admin,
        occ,
        copy.title,
        copy.body,
      );
      if (emailResult.sent) {
        anySent = true;
        sent++;
      } else if (emailResult.transient) {
        anyTransient = true;
        lastError = emailResult.error;
        failed++;
      } else {
        lastError = emailResult.error;
        failed++;
      }
    }

    const finalStatus = finalizeOccurrenceStatus({
      anySent,
      anyTransient,
      attemptCount,
      skipped: false,
    });

    await admin
      .from("reminder_occurrences")
      .update({
        status: finalStatus,
        processing_started_at: null,
        last_error: anySent ? null : lastError,
        completed_at: anySent ? new Date().toISOString() : null,
      })
      .eq("id", occ.id);

    if (anySent) {
      await admin
        .from("mindmap_reminders")
        .update({
          last_triggered_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        })
        .eq("id", occ.reminder_id);
    }
  }

  return jsonResponse({
    ok: true,
    processed: due.length,
    sent,
    failed,
    skipped,
  });
});

async function sendReminderEmail(
  admin: ReturnType<typeof createClient>,
  occ: Occurrence,
  title: string,
  body: string,
): Promise<{ sent: boolean; transient: boolean; error?: string }> {
  const { data: userData, error: userErr } = await admin.auth.admin.getUserById(
    occ.user_id,
  );
  if (userErr || !userData?.user?.email) {
    await admin.from("notification_delivery_log").insert({
      user_id: occ.user_id,
      reminder_id: occ.reminder_id,
      channel: "email",
      title,
      body,
      status: "failed",
      error_message: userErr?.message ?? "No email on account",
      scheduled_for: occ.scheduled_for,
    });
    return { sent: false, transient: false, error: "No email on account" };
  }

  const result = await sendEmailResend({
    to: userData.user.email,
    title,
    body,
  });

  if (result.kind === "sent") {
    await admin.from("notification_delivery_log").insert({
      user_id: occ.user_id,
      reminder_id: occ.reminder_id,
      channel: "email",
      title,
      body,
      status: "sent",
      provider_message_id: result.providerMessageId ?? null,
      scheduled_for: occ.scheduled_for,
      sent_at: new Date().toISOString(),
    });
    return { sent: true, transient: false };
  }

  await admin.from("notification_delivery_log").insert({
    user_id: occ.user_id,
    reminder_id: occ.reminder_id,
    channel: "email",
    title,
    body,
    status: "failed",
    error_message: result.errorMessage ?? result.kind,
    scheduled_for: occ.scheduled_for,
  });
  return {
    sent: false,
    transient: result.kind === "transient_failure",
    error: result.errorMessage,
  };
}
