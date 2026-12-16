"use server";

import { headers } from "next/headers";
import { createClient } from "@/lib/supabase-server";
import { joinWaitlistWithRpc } from "@/lib/invite-gate";

export type WaitlistActionResult = {
  ok: boolean;
  message: string;
};

export async function submitWaitlist(
  formData: FormData,
): Promise<WaitlistActionResult> {
  const email = String(formData.get("email") ?? "").trim();
  const conditionInterest = String(formData.get("conditionInterest") ?? "").trim();
  const consent = formData.get("consentContact") === "on" ||
    formData.get("consentContact") === "true";

  if (!email) {
    return { ok: false, message: "Enter a valid email address." };
  }
  if (!consent) {
    return { ok: false, message: "Consent to be contacted is required." };
  }

  // Coarse fingerprint for SQL rate limiting (not a tracking ID).
  let fingerprint: string | null = null;
  try {
    const h = await headers();
    const forwarded = h.get("x-forwarded-for") ?? h.get("x-real-ip") ?? "";
    const ip = forwarded.split(",")[0]?.trim() ?? "";
    fingerprint = ip ? `ip:${ip}` : null;
  } catch {
    fingerprint = null;
  }

  const supabase = await createClient();
  return joinWaitlistWithRpc(
    {
      rpc: (fn, args) => supabase.rpc(fn, args),
    },
    {
      email,
      conditionInterest: conditionInterest || null,
      consentContact: consent,
      clientFingerprint: fingerprint,
    },
  );
}
