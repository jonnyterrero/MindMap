/**
 * Real push providers for send-reminder.
 * Missing credentials → clear failure (never stub "sent").
 */
import {
  classifyProviderError,
  type PushProvider,
  type SendOutcomeKind,
} from "./delivery_policy.ts";

export type ProviderResult = {
  kind: SendOutcomeKind;
  providerMessageId?: string;
  errorMessage?: string;
};

type ServiceAccount = {
  project_id: string;
  client_email: string;
  private_key: string;
  token_uri?: string;
};

let cachedFcmToken: { accessToken: string; expiresAt: number } | null = null;

function b64url(data: ArrayBuffer | Uint8Array | string): string {
  const bytes =
    typeof data === "string"
      ? new TextEncoder().encode(data)
      : data instanceof Uint8Array
      ? data
      : new Uint8Array(data);
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function pemToArrayBuffer(pem: string): ArrayBuffer {
  const cleaned = pem
    .replace(/-----BEGIN [^-]+-----/g, "")
    .replace(/-----END [^-]+-----/g, "")
    .replace(/\s+/g, "");
  const raw = atob(cleaned);
  const buf = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) buf[i] = raw.charCodeAt(i);
  return buf.buffer;
}

async function signJwtRs256(
  header: Record<string, unknown>,
  payload: Record<string, unknown>,
  privateKeyPem: string,
): Promise<string> {
  const enc = new TextEncoder();
  const unsigned = `${b64url(JSON.stringify(header))}.${b64url(JSON.stringify(payload))}`;
  const key = await crypto.subtle.importKey(
    "pkcs8",
    pemToArrayBuffer(privateKeyPem),
    { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const sig = await crypto.subtle.sign(
    "RSASSA-PKCS1-v1_5",
    key,
    enc.encode(unsigned),
  );
  return `${unsigned}.${b64url(sig)}`;
}

async function signJwtEs256(
  header: Record<string, unknown>,
  payload: Record<string, unknown>,
  privateKeyPem: string,
): Promise<string> {
  const enc = new TextEncoder();
  const unsigned = `${b64url(JSON.stringify(header))}.${b64url(JSON.stringify(payload))}`;
  const key = await crypto.subtle.importKey(
    "pkcs8",
    pemToArrayBuffer(privateKeyPem),
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"],
  );
  const sig = await crypto.subtle.sign(
    { name: "ECDSA", hash: "SHA-256" },
    key,
    enc.encode(unsigned),
  );
  return `${unsigned}.${b64url(sig)}`;
}

function loadServiceAccount(): ServiceAccount {
  const raw = Deno.env.get("FCM_SERVICE_ACCOUNT_JSON");
  if (!raw) {
    throw new Error("FCM_SERVICE_ACCOUNT_JSON is not configured");
  }
  let parsed: ServiceAccount;
  try {
    parsed = JSON.parse(raw) as ServiceAccount;
  } catch {
    throw new Error("FCM_SERVICE_ACCOUNT_JSON is not valid JSON");
  }
  if (!parsed.project_id || !parsed.client_email || !parsed.private_key) {
    throw new Error(
      "FCM_SERVICE_ACCOUNT_JSON missing project_id, client_email, or private_key",
    );
  }
  return parsed;
}

async function getFcmAccessToken(sa: ServiceAccount): Promise<string> {
  const now = Math.floor(Date.now() / 1000);
  if (cachedFcmToken && cachedFcmToken.expiresAt > now + 60) {
    return cachedFcmToken.accessToken;
  }
  const assertion = await signJwtRs256(
    { alg: "RS256", typ: "JWT" },
    {
      iss: sa.client_email,
      scope: "https://www.googleapis.com/auth/firebase.messaging",
      aud: sa.token_uri ?? "https://oauth2.googleapis.com/token",
      iat: now,
      exp: now + 3600,
    },
    sa.private_key,
  );
  const res = await fetch(sa.token_uri ?? "https://oauth2.googleapis.com/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer",
      assertion,
    }),
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`FCM OAuth failed (${res.status}): ${text.slice(0, 300)}`);
  }
  const json = JSON.parse(text) as { access_token: string; expires_in: number };
  cachedFcmToken = {
    accessToken: json.access_token,
    expiresAt: now + (json.expires_in ?? 3600),
  };
  return json.access_token;
}

export async function sendFcm(
  token: string,
  title: string,
  body: string,
): Promise<ProviderResult> {
  let sa: ServiceAccount;
  try {
    sa = loadServiceAccount();
  } catch (err) {
    return {
      kind: "transient_failure",
      errorMessage: err instanceof Error ? err.message : String(err),
    };
  }

  try {
    const accessToken = await getFcmAccessToken(sa);
    const res = await fetch(
      `https://fcm.googleapis.com/v1/projects/${sa.project_id}/messages:send`,
      {
        method: "POST",
        headers: {
          Authorization: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message: {
            token,
            notification: { title, body },
            apns: {
              payload: { aps: { sound: "default" } },
            },
            android: {
              priority: "HIGH",
              notification: { sound: "default" },
            },
          },
        }),
      },
    );
    const text = await res.text();
    if (!res.ok) {
      return {
        kind: classifyProviderError("fcm", res.status, text),
        errorMessage: `FCM ${res.status}: ${text.slice(0, 400)}`,
      };
    }
    const json = JSON.parse(text) as { name?: string };
    return { kind: "sent", providerMessageId: json.name ?? "fcm-ok" };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      kind: classifyProviderError("fcm", null, msg),
      errorMessage: msg,
    };
  }
}

export async function sendApns(
  token: string,
  title: string,
  body: string,
): Promise<ProviderResult> {
  const keyId = Deno.env.get("APNS_KEY_ID");
  const teamId = Deno.env.get("APNS_TEAM_ID");
  const bundleId = Deno.env.get("APNS_BUNDLE_ID") ?? "com.heartwire.mindmap";
  const privateKey = Deno.env.get("APNS_PRIVATE_KEY");
  const host =
    Deno.env.get("APNS_HOST") ?? "https://api.push.apple.com";

  if (!keyId || !teamId || !privateKey) {
    // Prefer FCM-via-Firebase for iOS; APNs direct is optional.
    return {
      kind: "transient_failure",
      errorMessage:
        "APNs credentials missing (APNS_KEY_ID / APNS_TEAM_ID / APNS_PRIVATE_KEY). Prefer FCM tokens via Firebase for iOS.",
    };
  }

  try {
    const now = Math.floor(Date.now() / 1000);
    const jwt = await signJwtEs256(
      { alg: "ES256", kid: keyId },
      { iss: teamId, iat: now },
      privateKey.replace(/\\n/g, "\n"),
    );
    const res = await fetch(`${host}/3/device/${token}`, {
      method: "POST",
      headers: {
        authorization: `bearer ${jwt}`,
        "apns-topic": bundleId,
        "apns-push-type": "alert",
        "apns-priority": "10",
        "content-type": "application/json",
      },
      body: JSON.stringify({
        aps: {
          alert: { title, body },
          sound: "default",
        },
      }),
    });
    const text = await res.text();
    if (!res.ok) {
      return {
        kind: classifyProviderError("apns", res.status, text),
        errorMessage: `APNs ${res.status}: ${text.slice(0, 400)}`,
      };
    }
    const messageId = res.headers.get("apns-id") ?? `apns-${crypto.randomUUID()}`;
    return { kind: "sent", providerMessageId: messageId };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      kind: classifyProviderError("apns", null, msg),
      errorMessage: msg,
    };
  }
}

export async function sendExpo(
  token: string,
  title: string,
  body: string,
): Promise<ProviderResult> {
  try {
    const res = await fetch("https://exp.host/--/api/v2/push/send", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({ to: token, title, body, sound: "default" }),
    });
    const text = await res.text();
    if (!res.ok) {
      return {
        kind: classifyProviderError("expo", res.status, text),
        errorMessage: `Expo ${res.status}: ${text.slice(0, 400)}`,
      };
    }
    let json: { data?: { id?: string; status?: string; message?: string } };
    try {
      json = JSON.parse(text);
    } catch {
      return { kind: "transient_failure", errorMessage: "Expo returned non-JSON" };
    }
    if (json.data?.status === "error") {
      const msg = json.data.message ?? "Expo push error";
      return {
        kind: classifyProviderError("expo", 400, msg),
        errorMessage: msg,
      };
    }
    return {
      kind: "sent",
      providerMessageId: json.data?.id ?? "expo-ok",
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      kind: classifyProviderError("expo", null, msg),
      errorMessage: msg,
    };
  }
}

export async function sendEmailResend(input: {
  to: string;
  title: string;
  body: string;
}): Promise<ProviderResult> {
  const apiKey = Deno.env.get("RESEND_API_KEY");
  const from =
    Deno.env.get("REMINDER_EMAIL_FROM") ??
    "MindMap <reminders@getmindmapplus.app>";
  if (!apiKey) {
    return {
      kind: "transient_failure",
      errorMessage: "RESEND_API_KEY is not configured",
    };
  }
  try {
    const res = await fetch("https://api.resend.com/emails", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        from,
        to: [input.to],
        subject: input.title,
        text: input.body,
      }),
    });
    const text = await res.text();
    if (!res.ok) {
      const kind =
        res.status >= 500 || res.status === 429
          ? "transient_failure"
          : "permanent_failure";
      return {
        kind,
        errorMessage: `Resend ${res.status}: ${text.slice(0, 400)}`,
      };
    }
    const json = JSON.parse(text) as { id?: string };
    return { kind: "sent", providerMessageId: json.id ?? "resend-ok" };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { kind: "transient_failure", errorMessage: msg };
  }
}

export async function dispatchPush(
  provider: PushProvider,
  token: string,
  title: string,
  body: string,
): Promise<ProviderResult> {
  switch (provider) {
    case "fcm":
      return sendFcm(token, title, body);
    case "apns":
      return sendApns(token, title, body);
    case "expo":
      return sendExpo(token, title, body);
    case "web_push":
      return {
        kind: "permanent_failure",
        errorMessage: "web_push is not supported",
      };
    default:
      return {
        kind: "permanent_failure",
        errorMessage: `Unsupported provider: ${provider}`,
      };
  }
}
