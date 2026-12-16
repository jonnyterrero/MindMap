/** Cron bearer auth: CRON_SECRET only — never fall back to the service role key. */

export function requireCronSecret(req: Request): Response | null {
  const cronSecret = Deno.env.get("CRON_SECRET");
  if (!cronSecret || cronSecret.trim() === "") {
    return jsonResponse(
      { error: "CRON_SECRET is not configured" },
      500,
    );
  }
  const auth = req.headers.get("Authorization") ?? "";
  const provided = auth.startsWith("Bearer ") ? auth.slice(7) : "";
  if (provided !== cronSecret) {
    return jsonResponse({ error: "Unauthorized" }, 401);
  }
  return null;
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}
