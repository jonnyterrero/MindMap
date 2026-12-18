import type { MetadataRoute } from "next";

const ORIGIN = "https://getmindmapplus.app";

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      {
        userAgent: "*",
        allow: ["/", "/signup", "/waitlist", "/login", "/privacy", "/terms"],
        disallow: [
          "/home",
          "/today",
          "/journal",
          "/insights",
          "/settings",
          "/api/",
          "/invite",
          "/consent",
          "/onboarding",
          "/auth/",
        ],
      },
    ],
    sitemap: `${ORIGIN}/sitemap.xml`,
    host: ORIGIN,
  };
}
