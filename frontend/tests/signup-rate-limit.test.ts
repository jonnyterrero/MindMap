import { test } from "node:test";
import assert from "node:assert/strict";
import {
  SIGNUP_RATE_LIMITS,
  checkAndRecordSignupAttempt,
  clientIpFingerprint,
  type SignupRateLimitStore,
} from "../lib/signup-rate-limit";

function freshStore(): SignupRateLimitStore {
  return { hits: new Map() };
}

test("clientIpFingerprint prefers first x-forwarded-for hop", () => {
  assert.equal(
    clientIpFingerprint("203.0.113.10, 10.0.0.1", "127.0.0.1"),
    "ip:203.0.113.10",
  );
  assert.equal(clientIpFingerprint(null, "198.51.100.7"), "ip:198.51.100.7");
  assert.equal(clientIpFingerprint("  ", null), null);
});

test("checkAndRecordSignupAttempt allows legitimate first signup", () => {
  const store = freshStore();
  const result = checkAndRecordSignupAttempt({
    email: "beta@example.com",
    clientFingerprint: "ip:203.0.113.1",
    store,
    now: 1_000,
  });
  assert.deepEqual(result, { allowed: true });
});

test("checkAndRecordSignupAttempt rate-limits repeated email attempts", () => {
  const store = freshStore();
  const limits = { perEmail: 3, perIp: 100, windowMs: SIGNUP_RATE_LIMITS.windowMs };
  const base = 10_000;

  for (let i = 0; i < 3; i++) {
    const ok = checkAndRecordSignupAttempt({
      email: "same@example.com",
      clientFingerprint: `ip:1.2.3.${i}`,
      store,
      now: base + i,
      limits,
    });
    assert.equal(ok.allowed, true, `attempt ${i + 1} should succeed`);
  }

  const blocked = checkAndRecordSignupAttempt({
    email: "same@example.com",
    clientFingerprint: "ip:9.9.9.9",
    store,
    now: base + 4,
    limits,
  });
  assert.equal(blocked.allowed, false);
  if (!blocked.allowed) {
    assert.match(blocked.error, /Too many signup attempts for this email/i);
  }
});

test("checkAndRecordSignupAttempt rate-limits per IP fingerprint", () => {
  const store = freshStore();
  const limits = { perEmail: 100, perIp: 2, windowMs: SIGNUP_RATE_LIMITS.windowMs };
  const fp = "ip:198.51.100.50";
  const base = 50_000;

  assert.equal(
    checkAndRecordSignupAttempt({
      email: "a@example.com",
      clientFingerprint: fp,
      store,
      now: base,
      limits,
    }).allowed,
    true,
  );
  assert.equal(
    checkAndRecordSignupAttempt({
      email: "b@example.com",
      clientFingerprint: fp,
      store,
      now: base + 1,
      limits,
    }).allowed,
    true,
  );

  const blocked = checkAndRecordSignupAttempt({
    email: "c@example.com",
    clientFingerprint: fp,
    store,
    now: base + 2,
    limits,
  });
  assert.equal(blocked.allowed, false);
  if (!blocked.allowed) {
    assert.match(blocked.error, /Too many signup attempts from this network/i);
  }
});

test("checkAndRecordSignupAttempt window expiry restores access", () => {
  const store = freshStore();
  const windowMs = 1_000;
  const limits = { perEmail: 1, perIp: 100, windowMs: windowMs };

  assert.equal(
    checkAndRecordSignupAttempt({
      email: "retry@example.com",
      store,
      now: 0,
      limits,
    }).allowed,
    true,
  );
  assert.equal(
    checkAndRecordSignupAttempt({
      email: "retry@example.com",
      store,
      now: 500,
      limits,
    }).allowed,
    false,
  );
  assert.equal(
    checkAndRecordSignupAttempt({
      email: "retry@example.com",
      store,
      now: windowMs + 1,
      limits,
    }).allowed,
    true,
  );
});

test("default per-email limit leaves room for legitimate beta retries", () => {
  assert.ok(SIGNUP_RATE_LIMITS.perEmail >= 5);
  assert.ok(SIGNUP_RATE_LIMITS.perIp >= 15);
});

test("expired distinct-email buckets are evicted from the shared store", () => {
  const store = freshStore();
  const windowMs = 1_000;
  const limits = {
    perEmail: 8,
    perIp: 10_000,
    windowMs,
    maxKeys: 10_000,
  };

  for (let i = 0; i < 1_000; i++) {
    const result = checkAndRecordSignupAttempt({
      email: `user${i}@example.com`,
      clientFingerprint: `ip:10.0.${Math.floor(i / 256)}.${i % 256}`,
      store,
      now: i,
      limits,
    });
    assert.equal(result.allowed, true);
  }
  assert.ok(store.hits.size > 1_000, "each attempt records email + IP keys");

  checkAndRecordSignupAttempt({
    email: "fresh@example.com",
    clientFingerprint: "ip:203.0.113.9",
    store,
    now: windowMs + 1_000,
    limits,
  });

  assert.equal(store.hits.has("email:user0@example.com"), false);
  assert.equal(store.hits.has("email:user999@example.com"), false);
  assert.equal(store.hits.has("email:fresh@example.com"), true);
  assert.ok(
    store.hits.size <= 4,
    `stale keys should be gone, got ${store.hits.size}`,
  );
});

test("signup store is capped so a flood of distinct emails cannot grow unbounded", () => {
  const store = freshStore();
  const limits = {
    perEmail: 8,
    perIp: 10_000,
    windowMs: SIGNUP_RATE_LIMITS.windowMs,
    maxKeys: 20,
  };

  for (let i = 0; i < 50; i++) {
    checkAndRecordSignupAttempt({
      email: `flood${i}@example.com`,
      store,
      now: 1_000 + i,
      limits,
    });
  }

  assert.ok(store.hits.size <= limits.maxKeys);
});
