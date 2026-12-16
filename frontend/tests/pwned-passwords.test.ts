import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import {
  checkPwnedPassword,
  rangeResponseContainsSuffix,
  rejectIfPwnedPassword,
  sha1HexUpper,
  PWNED_PASSWORD_USER_MESSAGE,
  type PwnedFetch,
} from "../lib/pwned-passwords";

test("sha1HexUpper matches known vector", () => {
  // SHA-1("password") = 5BAA61E4C9B93F3F0682250B6CF8331B7EE68FD8
  assert.equal(
    sha1HexUpper("password"),
    "5BAA61E4C9B93F3F0682250B6CF8331B7EE68FD8",
  );
});

test("rangeResponseContainsSuffix finds matching suffix", () => {
  const body = [
    "0018A45C4D1DEF81644B54AB7F969B88D65:1",
    "1E4C9B93F3F0682250B6CF8331B7EE68FD8:3863386",
    "00D4F6E8DA3F4BFAKE00000000000000000:2",
  ].join("\n");
  assert.equal(
    rangeResponseContainsSuffix(
      "61E4C9B93F3F0682250B6CF8331B7EE68FD8:42\nAAAA:1\n",
      "61E4C9B93F3F0682250B6CF8331B7EE68FD8",
    ),
    42,
  );
  assert.equal(rangeResponseContainsSuffix(body, "NOPE"), null);
});

function mockFetch(body: string, status = 200, delayMs = 0): PwnedFetch {
  return async (_url, init) => {
    if (delayMs > 0) {
      await new Promise((r) => setTimeout(r, delayMs));
      if (init?.signal?.aborted) {
        const err = new Error("aborted");
        err.name = "AbortError";
        throw err;
      }
    }
    return new Response(body, {
      status,
      headers: { "Content-Type": "text/plain" },
    });
  };
}

test("checkPwnedPassword reports pwned when suffix is in range response", async () => {
  const digest = createHash("sha1").update("password", "utf8").digest("hex").toUpperCase();
  const suffix = digest.slice(5);
  const logs: string[] = [];
  const result = await checkPwnedPassword("password", {
    fetchFn: mockFetch(`${suffix}:99\nDEADBEEF:1\n`),
    log: (m) => logs.push(m),
  });
  assert.deepEqual(result, { status: "pwned", count: 99 });
  assert.equal(logs.length, 0);
});

test("checkPwnedPassword reports ok when suffix absent", async () => {
  const result = await checkPwnedPassword("unique-not-in-list-xyz", {
    fetchFn: mockFetch("AAAA1111:1\nBBBB2222:2\n"),
  });
  assert.deepEqual(result, { status: "ok" });
});

test("checkPwnedPassword fails open on HTTP error", async () => {
  const logs: string[] = [];
  const result = await checkPwnedPassword("password", {
    fetchFn: mockFetch("nope", 503),
    log: (m) => logs.push(m),
  });
  assert.equal(result.status, "unavailable");
  assert.match(logs.join("\n"), /failing open/i);
});

test("checkPwnedPassword fails open on timeout", async () => {
  const logs: string[] = [];
  const result = await checkPwnedPassword("password", {
    fetchFn: mockFetch("AAAA:1", 200, 50),
    timeoutMs: 5,
    log: (m) => logs.push(m),
  });
  assert.equal(result.status, "unavailable");
  assert.match(logs.join("\n"), /failing open/i);
});

test("checkPwnedPassword sends only the 5-char prefix and Add-Padding", async () => {
  const digest = sha1HexUpper("hunter2");
  const prefix = digest.slice(0, 5);
  let seenUrl = "";
  let seenPadding = "";
  const fetchFn: PwnedFetch = async (url, init) => {
    seenUrl = String(url);
    const headers = new Headers(init?.headers);
    seenPadding = headers.get("Add-Padding") ?? "";
    return new Response("FFFF:1\n", { status: 200 });
  };
  await checkPwnedPassword("hunter2", { fetchFn });
  assert.ok(seenUrl.endsWith(`/range/${prefix}`));
  assert.equal(seenPadding, "true");
  assert.ok(!seenUrl.includes(digest.slice(5)));
});

test("rejectIfPwnedPassword returns friendly message when pwned", async () => {
  const digest = sha1HexUpper("password");
  const suffix = digest.slice(5);
  const msg = await rejectIfPwnedPassword("password", {
    fetchFn: mockFetch(`${suffix}:1\n`),
  });
  assert.equal(msg, PWNED_PASSWORD_USER_MESSAGE);
});

test("rejectIfPwnedPassword returns null when unavailable (fail open)", async () => {
  const msg = await rejectIfPwnedPassword("password", {
    fetchFn: mockFetch("", 500),
    log: () => {},
  });
  assert.equal(msg, null);
});
