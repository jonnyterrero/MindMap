/**
 * Privacy-safe retention email subjects and bodies.
 *
 * NEVER include mood scores, symptoms, journal text, scores, or medication
 * info in subject, body, or preview text.
 */

export const LAPSE_NUDGE_SUBJECT =
  "Your MindMap check-in is here when you're ready";

export const WEEKLY_RECAP_SUBJECT = "Your weekly MindMap note is ready";

export type RetentionEmailKind = "lapse_nudge" | "weekly_recap";

export function retentionEmailBody(input: {
  kind: RetentionEmailKind;
  appOrigin: string;
  unsubscribeUrl: string;
}): { subject: string; text: string; html: string } {
  const origin = input.appOrigin.replace(/\/$/, "");
  const homeUrl = `${origin}/home`;
  const recapUrl = `${origin}/recap`;
  const unsub = input.unsubscribeUrl;

  if (input.kind === "lapse_nudge") {
    const subject = LAPSE_NUDGE_SUBJECT;
    const text = [
      "Hi — your MindMap check-in is here whenever you're ready.",
      "",
      "It takes under 90 seconds. No pressure, no judgment.",
      "",
      `Open MindMap: ${homeUrl}`,
      "",
      "We never include how you're feeling in these emails.",
      "",
      `Unsubscribe: ${unsub}`,
    ].join("\n");
    const html = [
      "<p>Hi — your MindMap check-in is here whenever you're ready.</p>",
      "<p>It takes under 90 seconds. No pressure, no judgment.</p>",
      `<p><a href="${escapeAttr(homeUrl)}">Open MindMap</a></p>`,
      "<p>We never include how you're feeling in these emails.</p>",
      `<p style="font-size:12px;color:#666"><a href="${escapeAttr(unsub)}">Unsubscribe</a></p>`,
    ].join("");
    return { subject, text, html };
  }

  const subject = WEEKLY_RECAP_SUBJECT;
  const text = [
    "Your weekly MindMap note is ready in the app.",
    "",
    "Open your weekly rhythm recap — we keep the details in-app, not in email.",
    "",
    `Open weekly recap: ${recapUrl}`,
    "",
    "We never include how you're feeling in these emails.",
    "",
    `Unsubscribe: ${unsub}`,
  ].join("\n");
  const html = [
    "<p>Your weekly MindMap note is ready in the app.</p>",
    "<p>Open your weekly rhythm recap — we keep the details in-app, not in email.</p>",
    `<p><a href="${escapeAttr(recapUrl)}">Open weekly recap</a></p>`,
    "<p>We never include how you're feeling in these emails.</p>",
    `<p style="font-size:12px;color:#666"><a href="${escapeAttr(unsub)}">Unsubscribe</a></p>`,
  ].join("");
  return { subject, text, html };
}

function escapeAttr(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/** Words that must never appear in retention email subject/body. */
export const RETENTION_EMAIL_BANNED_WORDS = [
  "streak",
  "lost",
  "broke",
  "missed",
  "failed",
  "mood",
  "anxiety",
  "depression",
  "symptom",
  "migraine",
  "medication",
  "journal",
  "diagnos",
  "prescription",
] as const;
