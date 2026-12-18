import {
  ATTRIBUTION_TOKEN_MAX,
  REFERRER_HOST_MAX,
  type AttributionSnapshot,
} from "./types";

/** Allow only safe marketing tokens — no spaces, emails, or free text. */
const TOKEN_RE = /^[a-zA-Z0-9_./+-]{1,64}$/;

export function sanitizeAttributionToken(
  raw: unknown,
  max = ATTRIBUTION_TOKEN_MAX,
): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim().slice(0, max);
  if (!trimmed) return null;
  if (!TOKEN_RE.test(trimmed)) return null;
  return trimmed;
}

/**
 * Extract hostname from a document.referrer URL.
 * Returns null for empty, invalid, or same-site origins we choose to ignore later.
 */
export function sanitizeReferrerHost(
  referrer: unknown,
  max = REFERRER_HOST_MAX,
): string | null {
  if (typeof referrer !== "string" || !referrer.trim()) return null;
  try {
    const url = new URL(referrer);
    const host = url.hostname.trim().toLowerCase().slice(0, max);
    if (!host || host === "localhost" || host.endsWith(".local")) return null;
    return host;
  } catch {
    return null;
  }
}

export function emptyAttribution(capturedAt = new Date().toISOString()): AttributionSnapshot {
  return {
    utm_source: null,
    utm_medium: null,
    utm_campaign: null,
    ref: null,
    referrer_host: null,
    captured_at: capturedAt,
  };
}

/** Merge first-touch fields: existing non-null values win over new ones. */
export function mergeFirstTouch(
  existing: AttributionSnapshot | null,
  incoming: Partial<AttributionSnapshot>,
): AttributionSnapshot {
  const base = existing ?? emptyAttribution(incoming.captured_at);
  return {
    utm_source: base.utm_source ?? incoming.utm_source ?? null,
    utm_medium: base.utm_medium ?? incoming.utm_medium ?? null,
    utm_campaign: base.utm_campaign ?? incoming.utm_campaign ?? null,
    ref: base.ref ?? incoming.ref ?? null,
    referrer_host: base.referrer_host ?? incoming.referrer_host ?? null,
    captured_at: base.captured_at || incoming.captured_at || new Date().toISOString(),
  };
}

export function parseAttributionJson(raw: string | null): AttributionSnapshot | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<AttributionSnapshot>;
    if (!parsed || typeof parsed !== "object") return null;
    return {
      utm_source: sanitizeAttributionToken(parsed.utm_source),
      utm_medium: sanitizeAttributionToken(parsed.utm_medium),
      utm_campaign: sanitizeAttributionToken(parsed.utm_campaign),
      ref: sanitizeAttributionToken(parsed.ref),
      referrer_host:
        typeof parsed.referrer_host === "string"
          ? parsed.referrer_host.trim().toLowerCase().slice(0, REFERRER_HOST_MAX) ||
            null
          : null,
      captured_at:
        typeof parsed.captured_at === "string" && parsed.captured_at
          ? parsed.captured_at
          : new Date().toISOString(),
    };
  } catch {
    return null;
  }
}

/** True when at least one marketing signal is present. */
export function hasAttributionSignal(snap: AttributionSnapshot | null): boolean {
  if (!snap) return false;
  return Boolean(
    snap.utm_source ||
      snap.utm_medium ||
      snap.utm_campaign ||
      snap.ref ||
      snap.referrer_host,
  );
}
