/**
 * Pure flag helpers for the private-beta invite gate (no Next.js imports).
 * Kept separate from app-origin so unit tests can load without next/headers.
 */

export function isInviteGateEnabled(
  env: Partial<NodeJS.ProcessEnv> = process.env,
): boolean {
  const raw = (env.INVITE_GATE_ENABLED ?? "").trim().toLowerCase();
  return raw === "1" || raw === "true" || raw === "yes" || raw === "on";
}
