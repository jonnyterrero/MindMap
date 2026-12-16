import { test } from "node:test";
import assert from "node:assert/strict";
import {
  getAppOrigin,
  __resetAppOriginWarningForTests,
} from "../lib/app-origin";
import { isInviteGateEnabled } from "../lib/invite-gate-flag";
import { buildSentryOptions, getSentryDsn } from "../lib/sentry-init";

test("getSentryDsn treats blank as unset", () => {
  assert.equal(getSentryDsn({}), undefined);
  assert.equal(getSentryDsn({ NEXT_PUBLIC_SENTRY_DSN: "   " }), undefined);
  assert.equal(
    getSentryDsn({ NEXT_PUBLIC_SENTRY_DSN: "https://example.ingest.sentry.io/1" }),
    "https://example.ingest.sentry.io/1",
  );
});

test("buildSentryOptions is null without DSN (fail-safe inert)", () => {
  assert.equal(buildSentryOptions({}), null);
  const opts = buildSentryOptions({
    NEXT_PUBLIC_SENTRY_DSN: "https://example.ingest.sentry.io/1",
    VERCEL_ENV: "production",
  });
  assert.ok(opts);
  assert.equal(opts!.sendDefaultPii, false);
  assert.equal(opts!.dsn, "https://example.ingest.sentry.io/1");
});

test("getAppOrigin prefers NEXT_PUBLIC_APP_URL", async () => {
  __resetAppOriginWarningForTests();
  const origin = await getAppOrigin({
    NEXT_PUBLIC_APP_URL: "https://getmindmapplus.app/",
  });
  assert.equal(origin, "https://getmindmapplus.app");
});

test("isInviteGateEnabled accepts truthy strings", () => {
  assert.equal(isInviteGateEnabled({ INVITE_GATE_ENABLED: "true" }), true);
  assert.equal(isInviteGateEnabled({ INVITE_GATE_ENABLED: "false" }), false);
});
