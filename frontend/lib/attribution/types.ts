/**
 * First-party signup attribution. No email, name, journal, or health fields.
 * Stored in browser storage and (optionally) mirrored to Postgres at signup.
 */

export type AttributionSnapshot = {
  utm_source: string | null;
  utm_medium: string | null;
  utm_campaign: string | null;
  /** Referral / invite share code from ?ref= */
  ref: string | null;
  /** Hostname only from document.referrer (never full URL with path/query). */
  referrer_host: string | null;
  /** ISO timestamp of first capture. */
  captured_at: string;
};

export const ATTRIBUTION_STORAGE_KEY = "mindmap_signup_attribution_v1";

/** Max length for UTM / ref tokens stored client-side or in DB. */
export const ATTRIBUTION_TOKEN_MAX = 64;

/** Max length for referrer hostname. */
export const REFERRER_HOST_MAX = 253;
