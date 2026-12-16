/**
 * Shared Sentry init guard. Health app posture:
 * - inert without NEXT_PUBLIC_SENTRY_DSN
 * - never sendDefaultPii
 * - no session replay (configured by callers)
 */
import type { NodeOptions } from "@sentry/nextjs";

export function getSentryDsn(
  env: Partial<NodeJS.ProcessEnv> = process.env,
): string | undefined {
  const raw = env.NEXT_PUBLIC_SENTRY_DSN;
  if (typeof raw !== "string") return undefined;
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

export function buildSentryOptions(
  env: Partial<NodeJS.ProcessEnv> = process.env,
): NodeOptions | null {
  const dsn = getSentryDsn(env);
  if (!dsn) return null;
  return {
    dsn,
    environment: env.VERCEL_ENV ?? env.NEXT_PUBLIC_VERCEL_ENV ?? env.NODE_ENV,
    tracesSampleRate: 0.1,
    sendDefaultPii: false,
  };
}
