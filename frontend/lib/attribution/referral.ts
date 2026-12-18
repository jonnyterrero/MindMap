import { sanitizeAttributionToken } from "./sanitize";

export const DEFAULT_APP_ORIGIN = "https://getmindmapplus.app";

/**
 * Build a privacy-safe referral signup URL.
 * Code is uppercased for display consistency; query value stays the sanitized token.
 */
export function buildReferralSignupUrl(
  referralCode: string,
  origin: string = DEFAULT_APP_ORIGIN,
): string | null {
  const code = sanitizeAttributionToken(referralCode);
  if (!code) return null;
  const base = origin.replace(/\/$/, "") || DEFAULT_APP_ORIGIN;
  return `${base}/signup?ref=${encodeURIComponent(code.toUpperCase())}`;
}

/** Normalize a user-facing referral code for lookups (uppercase). */
export function normalizeReferralCode(raw: string | null | undefined): string | null {
  const token = sanitizeAttributionToken(raw);
  return token ? token.toUpperCase() : null;
}
