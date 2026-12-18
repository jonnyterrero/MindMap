import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";

// Routes that do NOT require authentication
const PUBLIC_ROUTES = [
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
];

// API routes that should return 401 JSON (not redirect to login page)
const API_PREFIX = "/api/";

export async function middleware(request: NextRequest) {
  const { pathname } = request.nextUrl;

  // 1. The marketing landing page ("/") is public and is shown to every
  //    visitor, including signed-in users (the page itself adapts its CTAs
  //    based on auth state). Handle it as an exact match here because a
  //    startsWith check would match every route.
  if (pathname === "/") {
    return NextResponse.next();
  }

  // 1b. Always allow public page routes through without auth check
  if (PUBLIC_ROUTES.some((route) => pathname.startsWith(route))) {
    return NextResponse.next();
  }

  // 1c. Vercel Cron has no Supabase session cookie — only CRON_SECRET.
  //     Let /api/cron/* reach the route; the handler still 401s without
  //     a matching Bearer token. Without this, Monday's job never runs.
  if (pathname.startsWith("/api/cron/")) {
    return NextResponse.next();
  }

  // 1d. The ML graph cron (GitHub Actions) calls the journal decrypt
  //     endpoint with ML_JOURNAL_DECRYPT_SECRET and no Supabase session
  //     (ADR-002). Same shape as 1c: let /api/internal/ml/* reach its
  //     handler, which enforces its own Bearer token. Without this the
  //     middleware 401s the request before the route's auth ever runs.
  if (pathname.startsWith("/api/internal/ml/")) {
    return NextResponse.next();
  }

  // 1e. One-click email unsubscribe is opened from mail clients with no
  //     session. The route authenticates via a signed token in the query.
  if (pathname === "/api/email/unsubscribe") {
    return NextResponse.next();
  }

  // 2. Other API routes get no blanket exemption: every remaining /api/**
  //    request falls through to the session check and returns 401 JSON
  //    (not an HTML redirect) when unauthenticated. Supabase's email/OAuth
  //    callbacks live under /auth/** (see /auth/confirm in PUBLIC_ROUTES),
  //    never under /api/auth.

  // 3. Forward the pathname so server components / layouts can read it
  //    via headers().get("x-pathname"). Next.js does not expose the
  //    current path to RSC by default.
  const requestHeaders = new Headers(request.headers);
  requestHeaders.set("x-pathname", pathname);

  // 4. Build the Supabase client and refresh the session cookie
  let supabaseResponse = NextResponse.next({
    request: { headers: requestHeaders },
  });

  const supabase = createServerClient(
    process.env.NEXT_PUBLIC_SUPABASE_URL!,
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!,
    {
      cookies: {
        getAll() {
          return request.cookies.getAll();
        },
        setAll(cookiesToSet) {
          cookiesToSet.forEach(({ name, value }) =>
            request.cookies.set(name, value)
          );
          supabaseResponse = NextResponse.next({
            request: { headers: requestHeaders },
          });
          cookiesToSet.forEach(({ name, value, options }) =>
            supabaseResponse.cookies.set(name, value, options)
          );
        },
      },
    }
  );

  // IMPORTANT: Do not run any logic between createServerClient and
  // supabase.auth.getUser(). A simple mistake could make it very hard to debug
  // issues with users being randomly logged out.
  const {
    data: { user },
  } = await supabase.auth.getUser();

  // 4. Unauthenticated — return 401 for API routes, redirect for pages
  if (!user) {
    if (pathname.startsWith(API_PREFIX)) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const loginUrl = request.nextUrl.clone();
    loginUrl.pathname = "/login";
    return NextResponse.redirect(loginUrl);
  }

  // 5. Authenticated users hitting /login → send them to /home
  if (pathname === "/login" || pathname === "/signup") {
    const homeUrl = request.nextUrl.clone();
    homeUrl.pathname = "/home";
    return NextResponse.redirect(homeUrl);
  }

  // 6. Session valid — return response with refreshed cookies
  return supabaseResponse;
}

export const config = {
  matcher: [
    /*
     * Match all paths EXCEPT:
     * - _next/static  (Next.js static assets)
     * - _next/image   (Next.js image optimization)
     * - favicon.ico
     * - sw.js, manifest.json  (PWA assets — see below)
     * - Any file with an extension (images, fonts, etc.)
     *
     * sw.js and manifest.json must be excluded explicitly: the extension
     * list below covers images and fonts but not .js or .json, so both were
     * matched and redirected to /login for signed-out visitors. That made
     * the PWA uninstallable and stopped the service worker from ever
     * registering on a first visit — exactly when it needs to.
     */
    "/((?!_next/static|_next/image|favicon.ico|sw\\.js|manifest\\.json|.*\\.(?:svg|png|jpg|jpeg|gif|webp|ico|woff|woff2|ttf|otf)$).*)",
  ],
};
