// Sentry for the Edge runtime (middleware). Same privacy posture as the
// server config: no PII, no request bodies. Inert without a DSN.
import * as Sentry from "@sentry/nextjs";
import { buildSentryOptions } from "./lib/sentry-init";

const options = buildSentryOptions();
if (options) {
  Sentry.init(options);
}
