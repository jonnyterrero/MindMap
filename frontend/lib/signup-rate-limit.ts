/**
 * Coarse in-process signup abuse guard (M3.2).
 *
 * Caps attempts per normalized email and per client IP fingerprint so
 * scripted signup / confirmation-email hammering cannot blow through
 * Auth email quotas. Limits are generous enough for legitimate beta
 * retries (typos, resends) on a single device.
 *
 * Note: on multi-instance serverless this is best-effort per isolate —
 * still useful against bursts; waitlist already has SQL rate limits.
 */

export const SIGNUP_RATE_LIMITS = {
  /** Max signup attempts for one email in the rolling window. */
  perEmail: 8,
  /** Max signup attempts for one IP fingerprint in the rolling window. */
  perIp: 30,
  /** Rolling window length. */
  windowMs: 60 * 60 * 1000,
} as const;

export type SignupRateLimitDecision =
  | { allowed: true }
  | { allowed: false; error: string };

export type SignupRateLimitStore = {
  /** key → epoch-ms timestamps of recent attempts */
  hits: Map<string, number[]>;
};

const defaultStore: SignupRateLimitStore = { hits: new Map() };

function normalizeEmail(email: string): string {
  return email.trim().toLowerCase();
}

function prune(timestamps: number[], now: number, windowMs: number): number[] {
  const cutoff = now - windowMs;
  return timestamps.filter((t) => t > cutoff);
}

function countHits(
  store: SignupRateLimitStore,
  key: string,
  now: number,
  windowMs: number,
): number {
  const next = prune(store.hits.get(key) ?? [], now, windowMs);
  if (next.length === 0) store.hits.delete(key);
  else store.hits.set(key, next);
  return next.length;
}

function recordHit(
  store: SignupRateLimitStore,
  key: string,
  now: number,
  windowMs: number,
): void {
  const next = prune(store.hits.get(key) ?? [], now, windowMs);
  next.push(now);
  store.hits.set(key, next);
}

/**
 * Build the coarse fingerprint used for IP-bucket rate limiting
 * (same shape as waitlist: `ip:<addr>`).
 */
export function clientIpFingerprint(
  forwardedFor: string | null | undefined,
  realIp?: string | null,
): string | null {
  const forwarded = (forwardedFor ?? "").trim();
  const ip =
    (forwarded ? forwarded.split(",")[0]?.trim() : "") ||
    (realIp ?? "").trim();
  return ip ? `ip:${ip}` : null;
}

/**
 * Check and record a signup attempt. Returns a calm denial when the
 * email or IP bucket is exhausted. Always records the attempt when
 * keys are present so floods still fill the bucket.
 */
export function checkAndRecordSignupAttempt(options: {
  email: string;
  clientFingerprint?: string | null;
  now?: number;
  store?: SignupRateLimitStore;
  limits?: {
    perEmail?: number;
    perIp?: number;
    windowMs?: number;
  };
}): SignupRateLimitDecision {
  const store = options.store ?? defaultStore;
  const now = options.now ?? Date.now();
  const windowMs = options.limits?.windowMs ?? SIGNUP_RATE_LIMITS.windowMs;
  const perEmail = options.limits?.perEmail ?? SIGNUP_RATE_LIMITS.perEmail;
  const perIp = options.limits?.perIp ?? SIGNUP_RATE_LIMITS.perIp;

  const email = normalizeEmail(options.email);
  if (!email || !email.includes("@")) {
    return { allowed: false, error: "Enter a valid email address." };
  }

  const emailKey = `email:${email}`;
  const emailCount = countHits(store, emailKey, now, windowMs);
  if (emailCount >= perEmail) {
    return {
      allowed: false,
      error: "Too many signup attempts for this email. Try again in a little while.",
    };
  }

  const fp = options.clientFingerprint?.trim() || null;
  if (fp) {
    const ipKey = `fp:${fp}`;
    const ipCount = countHits(store, ipKey, now, windowMs);
    if (ipCount >= perIp) {
      return {
        allowed: false,
        error: "Too many signup attempts from this network. Try again later.",
      };
    }
    recordHit(store, ipKey, now, windowMs);
  }

  recordHit(store, emailKey, now, windowMs);
  return { allowed: true };
}

/** Test helper: clear the default in-process store. */
export function resetSignupRateLimitStoreForTests(
  store: SignupRateLimitStore = defaultStore,
): void {
  store.hits.clear();
}
