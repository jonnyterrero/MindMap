/**
 * Landing / signup CTA copy driven by INVITE_GATE_ENABLED.
 * Pure helpers — safe for unit tests without Next.js.
 */

export type PrimaryCta = {
  href: "/signup" | "/waitlist";
  label: string;
};

/** Primary conversion CTA for signed-out visitors. */
export function getPrimarySignupCta(inviteGateEnabled: boolean): PrimaryCta {
  if (inviteGateEnabled) {
    return { href: "/waitlist", label: "Join waitlist" };
  }
  return { href: "/signup", label: "Start free beta" };
}

/** Secondary hero CTA when the invite gate is on (hidden when open beta). */
export function getSecondaryInviteCta(
  inviteGateEnabled: boolean,
): { href: "/signup"; label: string } | null {
  if (!inviteGateEnabled) return null;
  return { href: "/signup", label: "Have an invite?" };
}

/** Closing-section supporting copy for signed-out visitors. */
export function getClosingCtaCopy(inviteGateEnabled: boolean): string {
  if (inviteGateEnabled) {
    return "Join the private beta waitlist, or create an account if you already have an invite. Your data stays private and is always yours.";
  }
  return "Create a free beta account in under a minute. Your data stays private and is always yours.";
}

/** Waitlist page framing when open beta is on vs invite-gated. */
export function getWaitlistPageCopy(inviteGateEnabled: boolean): {
  title: string;
  description: string;
  showSignupLink: boolean;
} {
  if (inviteGateEnabled) {
    return {
      title: "Join the private beta",
      description:
        "MindMap is invite-only while we keep the experience calm and private. Leave your email and we'll send an invite when a spot opens.",
      showSignupLink: true,
    };
  }
  return {
    title: "Open beta is available",
    description:
      "You can create a free account right now — no invite needed. Prefer to be notified about updates instead? Leave your email below.",
    showSignupLink: true,
  };
}
