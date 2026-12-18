import { NextResponse } from "next/server";
import { createServiceClient } from "@/lib/supabase-server";
import { getAppOrigin } from "@/lib/app-origin";
import {
  AnalyticsEvent,
  retentionEmailSentProps,
} from "@/lib/analytics-events";
import { captureServerEvent } from "@/lib/analytics-server";
import { calendarDate } from "@/lib/local-date";
import {
  evaluateLapseNudge,
  evaluateWeeklyRecap,
} from "@/lib/retention/email-eligibility";
import { sendRetentionEmailViaResend } from "@/lib/retention/send-retention-email";
import {
  buildUnsubscribeUrl,
  unsubscribeSecret,
} from "@/lib/retention/unsubscribe";

// Daily retention emails (Vercel Cron — see frontend/vercel.json).
// Privacy: subjects/bodies never include mood, symptoms, journal, scores, or meds.
export const dynamic = "force-dynamic";
export const maxDuration = 300;

const PAGE_SIZE = 200;
/** Safety ceiling so a runaway cohort cannot exceed maxDuration. */
const MAX_USERS_PER_RUN = 5_000;

export async function GET(request: Request) {
  const secret = process.env.CRON_SECRET;
  const auth = request.headers.get("authorization");
  if (!secret || auth !== `Bearer ${secret}`) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  if (!process.env.SUPABASE_SERVICE_ROLE_KEY) {
    return NextResponse.json(
      { error: "SUPABASE_SERVICE_ROLE_KEY not configured" },
      { status: 503 },
    );
  }
  if (!process.env.RESEND_API_KEY) {
    return NextResponse.json(
      { error: "RESEND_API_KEY not configured" },
      { status: 503 },
    );
  }
  const unsubSecret = unsubscribeSecret();
  if (!unsubSecret) {
    return NextResponse.json(
      { error: "EMAIL_UNSUBSCRIBE_SECRET (or CRON_SECRET) not configured" },
      { status: 503 },
    );
  }

  const supabase = await createServiceClient();
  const appOrigin =
    (await getAppOrigin()) || "https://getmindmapplus.app";

  const listed = await listOptedInUserIds(supabase);
  if ("error" in listed) {
    return NextResponse.json({ error: listed.error }, { status: 500 });
  }
  const userIds = listed.userIds;
  let lapseSent = 0;
  let weeklySent = 0;
  let skipped = 0;
  let failed = 0;

  for (const userId of userIds) {
    try {
      const [{ data: profile }, { data: entries }] = await Promise.all([
        supabase
          .from("profiles")
          .select("timezone")
          .eq("id", userId)
          .maybeSingle(),
        supabase
          .from("mindmap_entries")
          .select("entry_date")
          .eq("user_id", userId)
          .order("entry_date", { ascending: false })
          .limit(30),
      ]);

      const tz =
        typeof profile?.timezone === "string" && profile.timezone.trim()
          ? profile.timezone.trim()
          : "America/New_York";
      const today = calendarDate(tz);
      const entryDates = (entries ?? []).map((e) => e.entry_date as string);
      const lastCheckInDate = entryDates[0] ?? null;

      const { data: userData, error: userErr } =
        await supabase.auth.admin.getUserById(userId);
      if (userErr || !userData.user?.email) {
        skipped++;
        continue;
      }
      const email = userData.user.email;
      const unsubscribeUrl = buildUnsubscribeUrl({
        appOrigin,
        userId,
        secret: unsubSecret,
      });

      // --- Lapse nudge ---
      const { data: priorLapse } = lastCheckInDate
        ? await supabase
            .from("retention_email_log")
            .select("id")
            .eq("user_id", userId)
            .eq("kind", "lapse_nudge")
            .eq("lapse_anchor_date", lastCheckInDate)
            .maybeSingle()
        : { data: null };

      const lapse = evaluateLapseNudge({
        emailOptIn: true,
        lastCheckInDate,
        today,
        alreadySentForAnchor: Boolean(priorLapse?.id),
      });

      if (lapse.eligible && lapse.lapseAnchorDate) {
        const claimed = await claimAndSend({
          supabase,
          userId,
          email,
          kind: "lapse_nudge",
          lapseAnchorDate: lapse.lapseAnchorDate,
          periodStart: null,
          appOrigin,
          unsubscribeUrl,
        });
        if (claimed === "sent") {
          lapseSent++;
          await captureServerEvent(
            userId,
            AnalyticsEvent.RetentionEmailSent,
            retentionEmailSentProps("lapse_nudge"),
          );
        } else if (claimed === "failed") failed++;
        else skipped++;
      }

      // --- Weekly recap (Mondays) ---
      const periodStart = evaluateWeeklyRecap({
        emailOptIn: true,
        today,
        entryDates,
        alreadySentForPeriod: false,
      }).periodStart;

      const { data: priorWeekly } = periodStart
        ? await supabase
            .from("retention_email_log")
            .select("id")
            .eq("user_id", userId)
            .eq("kind", "weekly_recap")
            .eq("period_start", periodStart)
            .maybeSingle()
        : { data: null };

      const weekly = evaluateWeeklyRecap({
        emailOptIn: true,
        today,
        entryDates,
        alreadySentForPeriod: Boolean(priorWeekly?.id),
      });

      if (weekly.eligible && weekly.periodStart) {
        const claimed = await claimAndSend({
          supabase,
          userId,
          email,
          kind: "weekly_recap",
          lapseAnchorDate: null,
          periodStart: weekly.periodStart,
          appOrigin,
          unsubscribeUrl,
        });
        if (claimed === "sent") {
          weeklySent++;
          await captureServerEvent(
            userId,
            AnalyticsEvent.RetentionEmailSent,
            retentionEmailSentProps("weekly_recap"),
          );
        } else if (claimed === "failed") failed++;
        else skipped++;
      }
    } catch {
      failed++;
    }
  }

  return NextResponse.json({
    ok: true,
    candidates: userIds.length,
    lapseSent,
    weeklySent,
    skipped,
    failed,
  });
}

type ServiceClient = Awaited<ReturnType<typeof createServiceClient>>;

async function listOptedInUserIds(
  supabase: ServiceClient,
): Promise<{ userIds: string[] } | { error: string }> {
  const userIds: string[] = [];
  let from = 0;
  for (;;) {
    const { data, error } = await supabase
      .from("user_privacy_settings")
      .select("user_id")
      .eq("email_notifications_opt_in", true)
      .order("user_id", { ascending: true })
      .range(from, from + PAGE_SIZE - 1);
    if (error) return { error: error.message };
    const page = (data ?? []).map((r) => r.user_id as string);
    userIds.push(...page);
    if (page.length < PAGE_SIZE || userIds.length >= MAX_USERS_PER_RUN) break;
    from += PAGE_SIZE;
  }
  return { userIds: userIds.slice(0, MAX_USERS_PER_RUN) };
}

/**
 * Insert log row first (unique index = send-once). Only send if insert wins.
 * On send failure, mark status failed so ops can see it; do not delete the row
 * (prevents retry double-send for the same anchor/period).
 */
async function claimAndSend(input: {
  supabase: ServiceClient;
  userId: string;
  email: string;
  kind: "lapse_nudge" | "weekly_recap";
  lapseAnchorDate: string | null;
  periodStart: string | null;
  appOrigin: string;
  unsubscribeUrl: string;
}): Promise<"sent" | "skipped" | "failed"> {
  const row = {
    user_id: input.userId,
    kind: input.kind,
    lapse_anchor_date: input.lapseAnchorDate,
    period_start: input.periodStart,
    status: "pending",
  };

  const { data: inserted, error: insertErr } = await input.supabase
    .from("retention_email_log")
    .insert(row)
    .select("id")
    .maybeSingle();

  if (insertErr || !inserted?.id) {
    // Unique violation or race — already claimed.
    return "skipped";
  }

  const result = await sendRetentionEmailViaResend({
    to: input.email,
    kind: input.kind,
    appOrigin: input.appOrigin,
    unsubscribeUrl: input.unsubscribeUrl,
  });

  if (!result.ok) {
    await input.supabase
      .from("retention_email_log")
      .update({ status: "failed" })
      .eq("id", inserted.id);
    return "failed";
  }

  await input.supabase
    .from("retention_email_log")
    .update({ status: "sent", sent_at: new Date().toISOString() })
    .eq("id", inserted.id);

  return "sent";
}
