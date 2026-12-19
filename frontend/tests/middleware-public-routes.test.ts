import { test } from "node:test";
import assert from "node:assert/strict";
import {
  isPublicRoute,
  shouldRedirectUnauthenticatedToLogin,
} from "../lib/middleware-public-routes";

test("SEO and social-preview routes are public without auth", () => {
  // Middleware checks pathname only; query strings like /opengraph-image?...
  // never appear in the public-route match and still pass via the prefix.
  for (const path of [
    "/sitemap.xml",
    "/robots.txt",
    "/opengraph-image",
    "/twitter-image",
  ]) {
    assert.equal(isPublicRoute(path), true, `${path} should be public`);
    assert.equal(
      shouldRedirectUnauthenticatedToLogin(path),
      false,
      `${path} must not redirect to /login`,
    );
  }
});

test("opengraph-image prefix covers generated metadata variants", () => {
  // startsWith so nested or hashed metadata paths stay public if Next emits them
  assert.equal(isPublicRoute("/opengraph-image/abc"), true);
  assert.equal(shouldRedirectUnauthenticatedToLogin("/opengraph-image/abc"), false);
});

test("protected app routes still redirect unauthenticated users to /login", () => {
  for (const path of ["/home", "/recap", "/insights", "/invite"]) {
    assert.equal(isPublicRoute(path), false, `${path} must not be public`);
    assert.equal(
      shouldRedirectUnauthenticatedToLogin(path),
      true,
      `${path} must redirect to /login when unauthenticated`,
    );
  }
});

test("existing public legal/auth routes remain allowed", () => {
  for (const path of ["/", "/login", "/privacy", "/auth/callback"]) {
    assert.equal(isPublicRoute(path), true);
    assert.equal(shouldRedirectUnauthenticatedToLogin(path), false);
  }
});
