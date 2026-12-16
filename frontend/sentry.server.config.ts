// Sentry for the Node.js runtime (server actions, API routes, RSC).
// Health app: never send PII, never attach request bodies — journal text,
// check-in payloads, and transcripts must not reach a third party.
// Fully inert when NEXT_PUBLIC_SENTRY_DSN is unset.
import * as Sentry from "@sentry/nextjs";
import { buildSentryOptions } from "./lib/sentry-init";

const options = buildSentryOptions();
if (options) {
  Sentry.init(options);
}
