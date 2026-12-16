/**
 * Resolve the public app origin for auth email redirects and absolute URLs.
 *
 * Prefer NEXT_PUBLIC_APP_URL (production: https://getmindmapplus.app).
 * Fall back to the incoming request origin so local/preview still works when
 * the env var is unset. Never invent a host — empty string means "caller must
 * handle missing origin" (Supabase rejects relative redirect URLs).
 */
import { isInviteGateEnabled } from "./invite-gate-flag";

export { isInviteGateEnabled };

const PRODUCTION_HINT = "https://getmindmapplus.app";

let warnedMissingAppUrl = false;

export async function getAppOrigin(
  env: Partial<NodeJS.ProcessEnv> = process.env,
): Promise<string> {
  const configured = (env.NEXT_PUBLIC_APP_URL ?? "").trim().replace(/\/$/, "");
  if (configured) return configured;

  // Production without APP_URL is brittle (multi-domain / email links). Warn
  // once per process; do not throw — auth should still work via request host.
  const isProd =
    env.VERCEL_ENV === "production" ||
    (env.NODE_ENV === "production" && !env.VERCEL_ENV);
  if (isProd && !warnedMissingAppUrl) {
    warnedMissingAppUrl = true;
    console.warn(
      `[mindmap] NEXT_PUBLIC_APP_URL is unset in production. ` +
        `Set it to ${PRODUCTION_HINT} on Vercel. Falling back to request origin.`,
    );
  }

  try {
    // Dynamic import so unit tests that only need getSentryDsn / gate flags
    // do not pull next/headers at module load.
    const { headers } = await import("next/headers");
    const h = await headers();
    const host = h.get("x-forwarded-host") ?? h.get("host");
    const proto = h.get("x-forwarded-proto") ?? "https";
    if (host) return `${proto}://${host}`;
  } catch {
    // headers() unavailable outside a request (scripts/tests) — leave empty.
  }
  return "";
}

/** Reset the one-shot warning (tests only). */
export function __resetAppOriginWarningForTests(): void {
  warnedMissingAppUrl = false;
}
