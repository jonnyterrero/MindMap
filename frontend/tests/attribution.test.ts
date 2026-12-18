import { test } from "node:test";
import assert from "node:assert/strict";
import {
  attributionFlagsFromSnapshot,
  landingCtaClickedProps,
  referralLinkCopiedProps,
  signupCompletedProps,
  signupStartedProps,
} from "../lib/analytics-events";
import {
  ATTRIBUTION_STORAGE_KEY,
  attributionFormFields,
  attributionFromFormData,
  buildReferralSignupUrl,
  captureAttribution,
  emptyAttribution,
  hasAttributionSignal,
  mergeFirstTouch,
  normalizeReferralCode,
  parseAttributionJson,
  sanitizeAttributionToken,
  sanitizeReferrerHost,
} from "../lib/attribution/index";

test("sanitizeAttributionToken rejects free text and emails", () => {
  assert.equal(sanitizeAttributionToken("twitter"), "twitter");
  assert.equal(sanitizeAttributionToken("open_beta-1"), "open_beta-1");
  assert.equal(sanitizeAttributionToken("a@b.com"), null);
  assert.equal(sanitizeAttributionToken("hello world"), null);
  assert.equal(sanitizeAttributionToken(""), null);
});

test("sanitizeReferrerHost keeps hostname only", () => {
  assert.equal(
    sanitizeReferrerHost("https://news.ycombinator.com/item?id=1"),
    "news.ycombinator.com",
  );
  assert.equal(sanitizeReferrerHost("https://localhost/path"), null);
  assert.equal(sanitizeReferrerHost("not-a-url"), null);
});

test("mergeFirstTouch preserves first-win UTM and ref", () => {
  const first = mergeFirstTouch(null, {
    utm_source: "x",
    ref: "ABC123",
    captured_at: "2026-01-01T00:00:00.000Z",
  });
  const second = mergeFirstTouch(first, {
    utm_source: "reddit",
    utm_medium: "social",
    ref: "OTHER",
    captured_at: "2026-01-02T00:00:00.000Z",
  });
  assert.equal(second.utm_source, "x");
  assert.equal(second.utm_medium, "social");
  assert.equal(second.ref, "ABC123");
  assert.equal(second.captured_at, "2026-01-01T00:00:00.000Z");
});

test("captureAttribution reads query params without writing PII fields", () => {
  const snap = captureAttribution({
    searchParams: new URLSearchParams(
      "utm_source=x&utm_medium=social&utm_campaign=open_beta&ref=Ab12Cd34&email=nope@example.com",
    ),
    documentReferrer: "https://t.co/abc",
    now: "2026-03-18T12:00:00.000Z",
  });
  assert.equal(snap.utm_source, "x");
  assert.equal(snap.utm_medium, "social");
  assert.equal(snap.utm_campaign, "open_beta");
  assert.equal(snap.ref, "Ab12Cd34");
  assert.equal(snap.referrer_host, "t.co");
  assert.equal((snap as { email?: string }).email, undefined);
  assert.ok(hasAttributionSignal(snap));
});

test("form field round-trip stays PHI-free", () => {
  const snap = {
    ...emptyAttribution("2026-03-18T12:00:00.000Z"),
    utm_source: "ph",
    ref: "ZZZZ9999",
    referrer_host: "www.producthunt.com",
  };
  const fields = attributionFormFields(snap);
  assert.deepEqual(Object.keys(fields).sort(), [
    "attr_captured_at",
    "attr_ref",
    "attr_referrer_host",
    "attr_utm_source",
  ]);
  const fd = new FormData();
  for (const [k, v] of Object.entries(fields)) fd.set(k, v);
  const restored = attributionFromFormData(fd);
  assert.equal(restored.utm_source, "ph");
  assert.equal(restored.ref, "ZZZZ9999");
  assert.equal(restored.referrer_host, "www.producthunt.com");
});

test("referral URL builder uppercases code and ignores junk", () => {
  assert.equal(
    buildReferralSignupUrl("ab12cd34"),
    "https://getmindmapplus.app/signup?ref=AB12CD34",
  );
  assert.equal(buildReferralSignupUrl("bad code"), null);
  assert.equal(normalizeReferralCode("ab12cd34"), "AB12CD34");
});

test("parseAttributionJson ignores malformed storage payloads", () => {
  assert.equal(parseAttributionJson("not-json"), null);
  assert.equal(parseAttributionJson(null), null);
  const ok = parseAttributionJson(
    JSON.stringify({
      utm_source: "x",
      utm_medium: null,
      captured_at: "2026-01-01T00:00:00.000Z",
    }),
  );
  assert.equal(ok?.utm_source, "x");
  assert.equal(ATTRIBUTION_STORAGE_KEY, "mindmap_signup_attribution_v1");
});

test("funnel analytics helpers expose flags only", () => {
  const flags = attributionFlagsFromSnapshot({
    utm_source: "x",
    utm_medium: null,
    utm_campaign: "open_beta",
    ref: "ABC",
    referrer_host: "t.co",
  });
  assert.deepEqual(flags, {
    has_utm_source: true,
    has_utm_medium: false,
    has_utm_campaign: true,
    has_ref: true,
    has_referrer: true,
  });
  assert.deepEqual(
    landingCtaClickedProps({
      cta: "primary",
      href: "/signup",
      attribution: flags,
    }),
    {
      cta: "primary",
      href: "/signup",
      has_utm_source: true,
      has_utm_campaign: true,
      has_ref: true,
      has_referrer: true,
    },
  );
  assert.deepEqual(signupStartedProps({ invited: true, attribution: flags }), {
    invited: true,
    has_utm_source: true,
    has_utm_campaign: true,
    has_ref: true,
    has_referrer: true,
  });
  assert.deepEqual(signupCompletedProps({ invited: false }), { invited: false });
  assert.deepEqual(referralLinkCopiedProps({ has_code: true }), {
    has_code: true,
  });
});
