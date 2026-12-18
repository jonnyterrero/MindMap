import type { Metadata } from "next";
import { isInviteGateEnabled } from "@/lib/invite-gate-flag";
import { sanitizeAttributionToken } from "@/lib/attribution";
import { SignUpForm } from "./signup-form";

export const metadata: Metadata = {
  title: "Start free beta",
  description:
    "Create a free MindMap beta account for calm daily check-ins and personal pattern insights. Self-tracking — not medical advice.",
  alternates: {
    canonical: "https://getmindmapplus.app/signup",
  },
  openGraph: {
    url: "https://getmindmapplus.app/signup",
    title: "Start free beta · MindMap",
    description:
      "Create a free MindMap beta account. Private self-tracking for mood, sleep, energy, and routines — not medical advice.",
  },
};

function firstString(
  value: string | string[] | undefined,
): string | undefined {
  if (typeof value === "string") return value;
  if (Array.isArray(value) && typeof value[0] === "string") return value[0];
  return undefined;
}

export default async function SignUpPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const params = await searchParams;
  const inviteGateEnabled = isInviteGateEnabled();
  const referralCode = sanitizeAttributionToken(firstString(params.ref));

  return (
    <SignUpForm
      inviteGateEnabled={inviteGateEnabled}
      referralCode={referralCode}
    />
  );
}
