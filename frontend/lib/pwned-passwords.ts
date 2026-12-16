/**
 * Have I Been Pwned — Pwned Passwords range API (k-anonymity).
 *
 * SHA-1 the password, send only the first 5 hex chars to
 * https://api.pwnedpasswords.com/range/{prefix}, compare suffixes locally.
 * Never sends the password or full hash.
 *
 * Fail-open: if the API is unreachable / times out / returns non-OK, we log
 * a warning and allow the password (Supabase still enforces length/policy).
 */
import { createHash } from "node:crypto";

export const PWNED_PASSWORDS_RANGE_URL =
  "https://api.pwnedpasswords.com/range";

export const PWNED_CHECK_TIMEOUT_MS = 2000;

export const PWNED_PASSWORD_USER_MESSAGE =
  "That password appears in a known data breach. Please choose a different one.";

export type PwnedCheckResult =
  | { status: "ok" }
  | { status: "pwned"; count: number }
  | { status: "unavailable"; reason: string };

export function sha1HexUpper(password: string): string {
  return createHash("sha1").update(password, "utf8").digest("hex").toUpperCase();
}

/** Pure parser for the range API body (SUFFIX:count per line). */
export function rangeResponseContainsSuffix(
  body: string,
  suffixUpper: string,
): number | null {
  const target = suffixUpper.toUpperCase();
  for (const line of body.split(/\r?\n/)) {
    if (!line) continue;
    const [hashSuffix, countRaw] = line.split(":");
    if (!hashSuffix) continue;
    if (hashSuffix.trim().toUpperCase() === target) {
      const count = Number.parseInt((countRaw ?? "0").trim(), 10);
      return Number.isFinite(count) ? count : 1;
    }
  }
  return null;
}

export type PwnedFetch = (
  input: string | URL,
  init?: RequestInit,
) => Promise<Response>;

/**
 * Check whether `password` appears in the Pwned Passwords corpus.
 * Injectable `fetchFn` / `now` for tests.
 */
export async function checkPwnedPassword(
  password: string,
  options: {
    fetchFn?: PwnedFetch;
    timeoutMs?: number;
    log?: (msg: string) => void;
  } = {},
): Promise<PwnedCheckResult> {
  if (!password) return { status: "ok" };

  const fetchFn = options.fetchFn ?? fetch;
  const timeoutMs = options.timeoutMs ?? PWNED_CHECK_TIMEOUT_MS;
  const log = options.log ?? ((msg: string) => console.warn(msg));

  const digest = sha1HexUpper(password);
  const prefix = digest.slice(0, 5);
  const suffix = digest.slice(5);
  const url = `${PWNED_PASSWORDS_RANGE_URL}/${prefix}`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetchFn(url, {
      method: "GET",
      headers: {
        "Add-Padding": "true",
        "User-Agent": "MindMap-PasswordCheck",
      },
      signal: controller.signal,
    });

    if (!res.ok) {
      const reason = `HIBP range API HTTP ${res.status}`;
      log(`[pwned-passwords] ${reason}; failing open.`);
      return { status: "unavailable", reason };
    }

    const body = await res.text();
    const count = rangeResponseContainsSuffix(body, suffix);
    if (count != null && count > 0) {
      return { status: "pwned", count };
    }
    return { status: "ok" };
  } catch (err) {
    const reason =
      err instanceof Error
        ? err.name === "AbortError"
          ? `timeout after ${timeoutMs}ms`
          : err.message
        : "unknown error";
    log(`[pwned-passwords] ${reason}; failing open.`);
    return { status: "unavailable", reason };
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Server-action helper: returns a user-facing error string if the password
 * is pwned; otherwise null (including fail-open).
 */
export async function rejectIfPwnedPassword(
  password: string,
  options?: Parameters<typeof checkPwnedPassword>[1],
): Promise<string | null> {
  const result = await checkPwnedPassword(password, options);
  if (result.status === "pwned") return PWNED_PASSWORD_USER_MESSAGE;
  return null;
}
