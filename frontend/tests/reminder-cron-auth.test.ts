import { test } from "node:test";
import assert from "node:assert/strict";
import {
  authorizeCronBearer,
  bearerFromAuthorization,
  type VaultCronMatchResult,
} from "../lib/reminders/cron-auth";

test("bearerFromAuthorization extracts Bearer token", () => {
  assert.equal(bearerFromAuthorization("Bearer secret-value"), "secret-value");
  assert.equal(bearerFromAuthorization("bearer secret-value"), "");
  assert.equal(bearerFromAuthorization(null), "");
  assert.equal(bearerFromAuthorization(""), "");
  assert.equal(bearerFromAuthorization("Token x"), "");
});

test("authorizeCronBearer accepts exact env CRON_SECRET match", async () => {
  let vaultCalls = 0;
  const result = await authorizeCronBearer(
    "env-secret",
    "env-secret",
    async () => {
      vaultCalls += 1;
      return { data: false, error: null };
    },
  );
  assert.equal(result, "ok");
  assert.equal(vaultCalls, 0, "Vault must not be called when env matches");
});

test("authorizeCronBearer falls back to Vault cron_secret_matches when env mismatches", async () => {
  const result = await authorizeCronBearer(
    "vault-secret",
    "stale-env-secret",
    async (candidate) => {
      assert.equal(candidate, "vault-secret");
      return { data: true, error: null };
    },
  );
  assert.equal(result, "ok");
});

test("authorizeCronBearer falls back to Vault when env CRON_SECRET is unset", async () => {
  const result = await authorizeCronBearer(
    "vault-secret",
    undefined,
    async () => ({ data: true, error: null }),
  );
  assert.equal(result, "ok");
});

test("authorizeCronBearer rejects Vault fallback when data is not strictly true", async () => {
  const cases: VaultCronMatchResult[] = [
    { data: false, error: null },
    { data: null, error: null },
    { data: "true", error: null },
    { data: 1, error: null },
  ];
  for (const rpc of cases) {
    const result = await authorizeCronBearer("token", "other", async () => rpc);
    assert.equal(result, "unauthorized", `expected reject for ${JSON.stringify(rpc)}`);
  }
});

test("authorizeCronBearer rejects Vault fallback on RPC error", async () => {
  const result = await authorizeCronBearer(
    "token",
    "other",
    async () => ({ data: true, error: { message: "rpc failed" } }),
  );
  assert.equal(result, "unauthorized");
});

test("authorizeCronBearer rejects when Vault matcher throws", async () => {
  const result = await authorizeCronBearer(
    "token",
    null,
    async () => {
      throw new Error("network");
    },
  );
  assert.equal(result, "unauthorized");
});

test("authorizeCronBearer rejects missing or empty bearer (401 path)", async () => {
  const vault = async (): Promise<VaultCronMatchResult> => ({
    data: true,
    error: null,
  });
  assert.equal(await authorizeCronBearer("", "env-secret", vault), "unauthorized");
  assert.equal(await authorizeCronBearer("", undefined, vault), "unauthorized");
});

test("authorizeCronBearer rejects wrong bearer when Vault also denies", async () => {
  const result = await authorizeCronBearer(
    "wrong",
    "env-secret",
    async () => ({ data: false, error: null }),
  );
  assert.equal(result, "unauthorized");
});

test("authorizeCronBearer rejects wrong bearer when Vault matcher is unavailable", async () => {
  assert.equal(
    await authorizeCronBearer("wrong", "env-secret", null),
    "unauthorized",
  );
  assert.equal(
    await authorizeCronBearer("anything", undefined, null),
    "unauthorized",
  );
});
