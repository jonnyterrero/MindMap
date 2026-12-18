/**
 * Send a retention email via Resend with List-Unsubscribe header.
 * Caller must insert retention_email_log *before* invoking this (send-once).
 */

import {
  retentionEmailBody,
  type RetentionEmailKind,
} from "./email-copy";

export async function sendRetentionEmailViaResend(input: {
  to: string;
  kind: RetentionEmailKind;
  appOrigin: string;
  unsubscribeUrl: string;
  apiKey?: string;
  from?: string;
  fetchImpl?: typeof fetch;
}): Promise<{ ok: true; id: string } | { ok: false; error: string }> {
  const apiKey = input.apiKey ?? process.env.RESEND_API_KEY;
  if (!apiKey) {
    return { ok: false, error: "RESEND_API_KEY not configured" };
  }
  const from =
    input.from ??
    process.env.REMINDER_EMAIL_FROM ??
    "MindMap <reminders@getmindmapplus.app>";

  const copy = retentionEmailBody({
    kind: input.kind,
    appOrigin: input.appOrigin,
    unsubscribeUrl: input.unsubscribeUrl,
  });

  const fetchFn = input.fetchImpl ?? fetch;
  try {
    const res = await fetchFn("https://api.resend.com/emails", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        from,
        to: [input.to],
        subject: copy.subject,
        text: copy.text,
        html: copy.html,
        headers: {
          "List-Unsubscribe": `<${input.unsubscribeUrl}>`,
          "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
        },
      }),
    });
    const text = await res.text();
    if (!res.ok) {
      return {
        ok: false,
        error: `Resend ${res.status}: ${text.slice(0, 400)}`,
      };
    }
    let id = "resend-ok";
    try {
      const json = JSON.parse(text) as { id?: string };
      if (json.id) id = json.id;
    } catch {
      // ignore parse errors — send succeeded
    }
    return { ok: true, id };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
