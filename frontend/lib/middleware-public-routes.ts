/**
 * Auth gate helpers for `middleware.ts`.
 *
 * Kept free of Next.js / Supabase imports so unit tests can verify which
 * paths are public (SEO, legal, auth) vs which unauthenticated page requests
 * should 307 to `/login`.
 */

/** Page and metadata routes that do NOT require authentication. */
export const PUBLIC_ROUTES = [
  "/login",
  "/signup",
  "/waitlist",
  "/forgot-password",
  "/reset-password",
  "/auth/confirm",
  "/auth/callback",
  "/privacy",
  "/terms",
  "/medical-disclaimer",
  "/ai-disclosure",
  "/data-deletion",
  "/support",
  "/crisis-resources",
  // SEO / social preview — crawlers and link unfurlers have no session
  "/sitemap.xml",
  "/robots.txt",
  "/opengraph-image",
  "/twitter-image",
] as const;

/**
 * Marketing landing (`/`) plus any `PUBLIC_ROUTES` prefix.
 * Pathname only — query strings (e.g. `/opengraph-image?...`) are ignored
 * by callers because `NextURL.pathname` already strips them.
 */
export function isPublicRoute(pathname: string): boolean {
  if (pathname === "/") return true;
  return PUBLIC_ROUTES.some((route) => pathname.startsWith(route));
}

/**
 * Whether an unauthenticated *page* request should redirect to `/login`.
 * Mirrors middleware early-exits: public pages, cron/ML/unsubscribe APIs
 * are allowed; other `/api/**` routes get 401 JSON (not a login redirect).
 */
export function shouldRedirectUnauthenticatedToLogin(pathname: string): boolean {
  if (isPublicRoute(pathname)) return false;
  if (pathname.startsWith("/api/cron/")) return false;
  if (pathname.startsWith("/api/internal/ml/")) return false;
  if (pathname === "/api/email/unsubscribe") return false;
  if (pathname.startsWith("/api/")) return false;
  return true;
}
