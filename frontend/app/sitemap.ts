import type { MetadataRoute } from "next";

const ORIGIN = "https://getmindmapplus.app";

/** Public marketing / legal URLs only — no authenticated app routes. */
export default function sitemap(): MetadataRoute.Sitemap {
  const now = new Date();

  const paths: Array<{
    path: string;
    changeFrequency: MetadataRoute.Sitemap[number]["changeFrequency"];
    priority: number;
  }> = [
    { path: "/", changeFrequency: "weekly", priority: 1 },
    { path: "/signup", changeFrequency: "weekly", priority: 0.9 },
    { path: "/waitlist", changeFrequency: "weekly", priority: 0.7 },
    { path: "/login", changeFrequency: "monthly", priority: 0.5 },
    { path: "/privacy", changeFrequency: "yearly", priority: 0.4 },
    { path: "/terms", changeFrequency: "yearly", priority: 0.4 },
    { path: "/medical-disclaimer", changeFrequency: "yearly", priority: 0.4 },
    { path: "/ai-disclosure", changeFrequency: "yearly", priority: 0.3 },
    { path: "/data-deletion", changeFrequency: "yearly", priority: 0.3 },
    { path: "/support", changeFrequency: "yearly", priority: 0.3 },
    { path: "/crisis-resources", changeFrequency: "yearly", priority: 0.5 },
  ];

  return paths.map(({ path, changeFrequency, priority }) => ({
    url: `${ORIGIN}${path === "/" ? "" : path}`,
    lastModified: now,
    changeFrequency,
    priority,
  }));
}
