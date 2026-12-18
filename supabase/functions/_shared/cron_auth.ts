/**
 * Cron bearer auth: env CRON_SECRET first, then Vault via
 * public.cron_secret_matches. Never accept the service role key as a bearer.
 */

export function bearerFromAuthorization(
  authorizationHeader: string | null | undefined,
): string {
  const auth = authorizationHeader ?? "";
  return auth.startsWith("Bearer ") ? auth.slice(7) : "";
}

export type VaultCronMatchResult = { data: unknown; error: unknown };

/** Service-role client capable of calling cron_secret_matches. */
export type CronAuthRpcClient = {
  rpc(
    fn: "cron_secret_matches",
    args: { candidate: string },
  ): Promise<VaultCronMatchResult>;
};

/**
 * Authorize a cron bearer token.
 *
 * 1. Exact match against env `CRON_SECRET` when that env value is non-empty.
 * 2. Otherwise, if `provided` is non-empty, call Vault matcher
 *    (`cron_secret_matches`); accept only when `data === true && !error`.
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

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function vaultMatcherFor(
  admin: CronAuthRpcClient,
): (candidate: string) => Promise<VaultCronMatchResult> {
  return (candidate) => admin.rpc("cron_secret_matches", { candidate });
}

/** True when the bearer is authorized as cron (env or Vault). */
export async function isCronAuthorized(
  provided: string,
  admin: CronAuthRpcClient,
  envCronSecret: string | null | undefined = Deno.env.get("CRON_SECRET"),
): Promise<boolean> {
  const result = await authorizeCronBearer(
    provided,
    envCronSecret,
    vaultMatcherFor(admin),
  );
  return result === "ok";
}

/**
 * Require cron auth on a request. Returns a 401 Response on failure, or null
 * when authorized. Uses env CRON_SECRET first, then Vault fallback.
 */
export async function requireCronSecret(
  req: Request,
  admin: CronAuthRpcClient,
  envCronSecret: string | null | undefined = Deno.env.get("CRON_SECRET"),
): Promise<Response | null> {
  const provided = bearerFromAuthorization(req.headers.get("Authorization"));
  const result = await authorizeCronBearer(
    provided,
    envCronSecret,
    vaultMatcherFor(admin),
  );
  if (result === "ok") return null;
  return jsonResponse({ error: "Unauthorized" }, 401);
}
