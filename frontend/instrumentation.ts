// Server-side instrumentation entry point (Next.js convention).
// Sentry stays fully inert unless NEXT_PUBLIC_SENTRY_DSN is set.
import * as Sentry from "@sentry/nextjs";
import { getSentryDsn } from "./lib/sentry-init";

export async function register() {
  if (!getSentryDsn()) return;

  if (process.env.NEXT_RUNTIME === "nodejs") {
    await import("./sentry.server.config");
  }
  if (process.env.NEXT_RUNTIME === "edge") {
    await import("./sentry.edge.config");
  }
}

// Reports uncaught errors from nested React Server Components.
// No-op-safe when Sentry was never initialized.
export const onRequestError = Sentry.captureRequestError;
