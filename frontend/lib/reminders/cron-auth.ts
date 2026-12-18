/**
 * Pure cron bearer auth decision (mirrors supabase/functions/_shared/cron_auth.ts).
 *
 * Env CRON_SECRET first; Vault via cron_secret_matches when env is missing or
 * out of sync. Never accept the service role key as a bearer.
 */

export function bearerFromAuthorization(
  authorizationHeader: string | null | undefined,
): string {
  const auth = authorizationHeader ?? "";
  return auth.startsWith("Bearer ") ? auth.slice(7) : "";
}

export type VaultCronMatchResult = { data: unknown; error: unknown };

/**
 * Authorize a cron bearer token.
 *
 * 1. Exact match against env `CRON_SECRET` when that env value is non-empty.
 * 2. Otherwise, if `provided` is non-empty, call Vault matcher; accept only
 *    when `data === true && !error`.
 * 3. Missing, empty, or wrong bearers → unauthorized.
 */
export async function authorizeCronBearer(
  provided: string,
  envCronSecret: string | null | undefined,
  vaultMatch: ((candidate: string) => Promise<VaultCronMatchResult>) | null,
): Promise<"ok" | "unauthorized"> {
  if (!provided) return "unauthorized";

  const env = envCronSecret ?? "";
  if (env !== "" && provided === env) {
    return "ok";
  }

  if (!vaultMatch) return "unauthorized";

  try {
    const { data, error } = await vaultMatch(provided);
    if (error == null && data === true) return "ok";
  } catch {
    // RPC missing / network — treat as unauthorized
  }
  return "unauthorized";
}
