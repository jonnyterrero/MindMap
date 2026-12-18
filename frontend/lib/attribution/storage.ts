import {
  emptyAttribution,
  mergeFirstTouch,
  parseAttributionJson,
  sanitizeAttributionToken,
  sanitizeReferrerHost,
} from "./sanitize";
import {
  ATTRIBUTION_STORAGE_KEY,
  type AttributionSnapshot,
} from "./types";

function canUseStorage(): boolean {
  try {
    return (
      typeof window !== "undefined" &&
      typeof window.localStorage !== "undefined" &&
      window.localStorage !== null
    );
  } catch {
    // Storage blocked by browser policy (SecurityError on the getter).
    return false;
  }
}

export function readStoredAttribution(): AttributionSnapshot | null {
  if (!canUseStorage()) return null;
  try {
    return parseAttributionJson(
      window.localStorage.getItem(ATTRIBUTION_STORAGE_KEY),
    );
  } catch {
    return null;
  }
}

export function writeStoredAttribution(snap: AttributionSnapshot): void {
  if (!canUseStorage()) return;
  try {
    window.localStorage.setItem(ATTRIBUTION_STORAGE_KEY, JSON.stringify(snap));
  } catch {
    // Quota / private mode — ignore; attribution is best-effort.
  }
}

export type CaptureAttributionInput = {
  searchParams?: URLSearchParams | { get(name: string): string | null };
  /** document.referrer */
  documentReferrer?: string;
  /** Override "now" for tests */
  now?: string;
};

/**
 * First-touch capture from the current URL + document referrer.
 * Existing stored values are preserved (first win).
 */
export function captureAttribution(
  input: CaptureAttributionInput = {},
): AttributionSnapshot {
  const params =
    input.searchParams ??
    (typeof window !== "undefined"
      ? new URLSearchParams(window.location.search)
      : new URLSearchParams());

  const referrer =
    input.documentReferrer ??
    (typeof document !== "undefined" ? document.referrer : "");

  const incoming: AttributionSnapshot = {
    utm_source: sanitizeAttributionToken(params.get("utm_source")),
    utm_medium: sanitizeAttributionToken(params.get("utm_medium")),
    utm_campaign: sanitizeAttributionToken(params.get("utm_campaign")),
    ref: sanitizeAttributionToken(params.get("ref")),
    referrer_host: sanitizeReferrerHost(referrer),
    captured_at: input.now ?? new Date().toISOString(),
  };

  const merged = mergeFirstTouch(readStoredAttribution(), incoming);
  // Only persist when we have something useful, or when we already had a row
  // (keep captured_at stable).
  if (
    merged.utm_source ||
    merged.utm_medium ||
    merged.utm_campaign ||
    merged.ref ||
    merged.referrer_host ||
    readStoredAttribution()
  ) {
    writeStoredAttribution(merged);
  }
  return merged;
}

/** Ensure a explicit ?ref= from the signup page is stored (first-touch). */
export function rememberReferralCode(ref: string | null | undefined): AttributionSnapshot {
  const token = sanitizeAttributionToken(ref);
  const existing = readStoredAttribution();
  if (!token) return existing ?? emptyAttribution();
  const merged = mergeFirstTouch(existing, {
    ref: token,
    captured_at: new Date().toISOString(),
  });
  writeStoredAttribution(merged);
  return merged;
}

/** Payload safe to put in FormData / RPC — still no PII. */
export function attributionFormFields(
  snap: AttributionSnapshot | null = readStoredAttribution(),
): Record<string, string> {
  if (!snap) return {};
  const out: Record<string, string> = {};
  if (snap.utm_source) out.attr_utm_source = snap.utm_source;
  if (snap.utm_medium) out.attr_utm_medium = snap.utm_medium;
  if (snap.utm_campaign) out.attr_utm_campaign = snap.utm_campaign;
  if (snap.ref) out.attr_ref = snap.ref;
  if (snap.referrer_host) out.attr_referrer_host = snap.referrer_host;
  if (snap.captured_at) out.attr_captured_at = snap.captured_at;
  return out;
}

function sanitizeStoredReferrerHost(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const host = raw.trim().toLowerCase().slice(0, 253);
  if (!host) return null;
  // Hostname labels only — never a full URL or free text.
  if (!/^[a-z0-9][a-z0-9.-]{0,251}[a-z0-9]$|^[a-z0-9]$/.test(host)) {
    return null;
  }
  return host;
}

export function attributionFromFormData(formData: FormData): AttributionSnapshot {
  return {
    utm_source: sanitizeAttributionToken(formData.get("attr_utm_source")),
    utm_medium: sanitizeAttributionToken(formData.get("attr_utm_medium")),
    utm_campaign: sanitizeAttributionToken(formData.get("attr_utm_campaign")),
    ref: sanitizeAttributionToken(formData.get("attr_ref")),
    referrer_host: sanitizeStoredReferrerHost(formData.get("attr_referrer_host")),
    captured_at:
      (typeof formData.get("attr_captured_at") === "string" &&
        (formData.get("attr_captured_at") as string)) ||
      new Date().toISOString(),
  };
}
