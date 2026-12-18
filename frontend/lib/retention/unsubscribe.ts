/**
 * Signed one-click unsubscribe tokens for retention emails.
 * Token format: base64url(userId) + "." + base64url(hmac-sha256)
 */

import { createHmac, timingSafeEqual } from "node:crypto";

function b64url(buf: Buffer | string): string {
  const b = typeof buf === "string" ? Buffer.from(buf, "utf8") : buf;
  return b
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
}

function fromB64url(s: string): Buffer {
  const padded = s.replace(/-/g, "+").replace(/_/g, "/");
  const pad = padded.length % 4 === 0 ? "" : "=".repeat(4 - (padded.length % 4));
  return Buffer.from(padded + pad, "base64");
}

export function unsubscribeSecret(
  env: Partial<NodeJS.ProcessEnv> = process.env,
): string | null {
  const dedicated = (env.EMAIL_UNSUBSCRIBE_SECRET ?? "").trim();
  if (dedicated) return dedicated;
  const fallback = (env.CRON_SECRET ?? "").trim();
  return fallback || null;
}

export function signUnsubscribeToken(
  userId: string,
  secret: string,
): string {
  const payload = b64url(userId);
  const sig = createHmac("sha256", secret).update(userId, "utf8").digest();
  return `${payload}.${b64url(sig)}`;
}

export function verifyUnsubscribeToken(
  token: string,
  secret: string,
): string | null {
  const parts = token.split(".");
  if (parts.length !== 2) return null;
  const [payload, sigPart] = parts;
  if (!payload || !sigPart) return null;

  let userId: string;
  try {
    userId = fromB64url(payload).toString("utf8");
  } catch {
    return null;
  }
  if (!userId || userId.length < 8) return null;

  const expected = createHmac("sha256", secret).update(userId, "utf8").digest();
  let actual: Buffer;
  try {
    actual = fromB64url(sigPart);
  } catch {
    return null;
  }
  if (expected.length !== actual.length) return null;
  if (!timingSafeEqual(expected, actual)) return null;
  return userId;
}

export function buildUnsubscribeUrl(input: {
  appOrigin: string;
  userId: string;
  secret: string;
}): string {
  const token = signUnsubscribeToken(input.userId, input.secret);
  const origin = input.appOrigin.replace(/\/$/, "");
  return `${origin}/api/email/unsubscribe?token=${encodeURIComponent(token)}`;
}
