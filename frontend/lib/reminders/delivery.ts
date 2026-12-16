/**
 * Pure delivery policy for server-side reminders.
 *
 * Privacy: push/email content is always generic — never journal, mood,
 * health details, or medical advice.
 */

export const GENERIC_REMINDER_TITLE = "Time for your check-in";
export const GENERIC_REMINDER_BODY =
  "Open MindMap when you're ready — it takes under 90 seconds.";

export const MAX_SENDS_PER_USER_PER_HOUR = 3;
export const MAX_ATTEMPTS_PER_OCCURRENCE = 5;
export const STALE_PROCESSING_MS = 5 * 60_000;

export type PushProvider = "apns" | "fcm" | "expo" | "web_push";

export type SendOutcomeKind =
  | "sent"
  | "transient_failure"
  | "permanent_failure"
  | "invalid_token"
  | "skipped";

export type SendOutcome = {
  kind: SendOutcomeKind;
  providerMessageId?: string;
  errorMessage?: string;
};

export type DeliveryDecision =
  | { action: "send_push"; reason?: undefined }
  | { action: "send_email_only"; reason: string }
  | { action: "skip"; reason: string }
  | { action: "retry_later"; reason: string };

export type OptInState = {
  pushOptIn: boolean;
  emailOptIn: boolean;
};

export type RateLimitState = {
  sendsInLastHour: number;
  maxPerHour?: number;
};

/** Stable privacy-safe notification copy (ignores reminder title/body). */
export function reminderNotificationCopy(_reminderType?: string): {
  title: string;
  body: string;
} {
  return {
    title: GENERIC_REMINDER_TITLE,
    body: GENERIC_REMINDER_BODY,
  };
}

export function isRateLimited(state: RateLimitState): boolean {
  const max = state.maxPerHour ?? MAX_SENDS_PER_USER_PER_HOUR;
  return state.sendsInLastHour >= max;
}

/**
 * Decide whether to push, fall back to email, skip, or wait.
 * Email is only used when emailOptIn is true and push cannot deliver.
 */
export function decideDelivery(input: {
  optIn: OptInState;
  activeTokenCount: number;
  rateLimit: RateLimitState;
  attemptCount: number;
}): DeliveryDecision {
  if (isRateLimited(input.rateLimit)) {
    return { action: "retry_later", reason: "per-user rate limit" };
  }
  if (input.attemptCount >= MAX_ATTEMPTS_PER_OCCURRENCE) {
    return { action: "skip", reason: "max attempts exceeded" };
  }
  if (!input.optIn.pushOptIn && !input.optIn.emailOptIn) {
    return { action: "skip", reason: "notifications opted out" };
  }
  if (input.optIn.pushOptIn && input.activeTokenCount > 0) {
    return { action: "send_push" };
  }
  if (input.optIn.emailOptIn) {
    return {
      action: "send_email_only",
      reason: input.optIn.pushOptIn
        ? "no active push tokens"
        : "email-only opt-in",
    };
  }
  return { action: "skip", reason: "push opted in but no devices" };
}

/** Classify provider errors for retry / token deactivation. */
export function classifyProviderError(
  provider: PushProvider,
  status: number | null,
  bodyText: string,
): SendOutcomeKind {
  const lower = bodyText.toLowerCase();
  if (provider === "web_push") return "permanent_failure";

  if (
    status === 404 ||
    status === 410 ||
    lower.includes("unregistered") ||
    lower.includes("notregistered") ||
    lower.includes("invalidregistration") ||
    lower.includes("baddevicetoken") ||
    lower.includes("unregistered")
  ) {
    return "invalid_token";
  }

  if (status !== null && status >= 500) return "transient_failure";
  if (status === 429) return "transient_failure";
  if (status === 401 || status === 403) return "transient_failure"; // creds/config — retry after fix
  if (status !== null && status >= 400) return "permanent_failure";

  if (
    lower.includes("unavailable") ||
    lower.includes("timeout") ||
    lower.includes("econnreset") ||
    lower.includes("fetch failed")
  ) {
    return "transient_failure";
  }

  return "permanent_failure";
}

/**
 * After attempting all channels for one occurrence, pick the final row status.
 */
export function finalizeOccurrenceStatus(input: {
  anySent: boolean;
  anyTransient: boolean;
  attemptCount: number;
  skipped: boolean;
}): "triggered" | "pending" | "failed" | "missed" {
  if (input.anySent) return "triggered";
  if (input.skipped) return "missed";
  if (input.anyTransient && input.attemptCount < MAX_ATTEMPTS_PER_OCCURRENCE) {
    return "pending"; // retry
  }
  return "failed";
}

export function shouldDeactivateToken(outcome: SendOutcomeKind): boolean {
  return outcome === "invalid_token";
}

/** Prefer server push over local when an active push path exists. */
export function shouldScheduleLocalNotifications(input: {
  isNative: boolean;
  pushOptIn: boolean;
  hasActivePushToken: boolean;
}): boolean {
  if (!input.isNative) return false;
  // Dedupe: once server can reach this device, local alarms would double-fire.
  if (input.pushOptIn && input.hasActivePushToken) return false;
  return true;
}
