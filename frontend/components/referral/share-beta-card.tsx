"use client";

import { useCallback, useEffect, useState } from "react";
import { ANALYTICS_CONSENT_CHANGED_EVENT } from "@/lib/analytics-consent";
import { Check, Link2, Share2 } from "lucide-react";
import { GlassButton, GlassPanel } from "@/components/glass";
import {
  AnalyticsEvent,
  referralLinkCopiedProps,
} from "@/lib/analytics-events";
import {
  DEFAULT_APP_ORIGIN,
  buildReferralSignupUrl,
} from "@/lib/attribution";
import {
  captureFunnelEvent,
  flushQueuedFunnelEvents,
} from "@/lib/attribution/funnel-capture";

export type ShareBetaCardProps = {
  referralCode: string | null;
  referralCount?: number | null;
  /** Override origin in tests or non-prod previews. */
  origin?: string;
};

/**
 * Calm, privacy-safe “Share MindMap beta” card.
 * Copies `/signup?ref=CODE` — never includes email, name, or health data.
 * Ready to drop into account menus or the dedicated /invite route.
 */
export function ShareBetaCard({
  referralCode,
  referralCount = 0,
  origin = DEFAULT_APP_ORIGIN,
}: ShareBetaCardProps) {
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    flushQueuedFunnelEvents();
    const onConsent = () => flushQueuedFunnelEvents();
    window.addEventListener(ANALYTICS_CONSENT_CHANGED_EVENT, onConsent);
    return () =>
      window.removeEventListener(ANALYTICS_CONSENT_CHANGED_EVENT, onConsent);
  }, []);

  const link = referralCode
    ? buildReferralSignupUrl(referralCode, origin)
    : null;

  const onCopy = useCallback(async () => {
    if (!link || !referralCode) {
      setError("Your invite link isn’t ready yet. Try refreshing.");
      return;
    }
    setError(null);
    try {
      await navigator.clipboard.writeText(link);
      setCopied(true);
      captureFunnelEvent(
        AnalyticsEvent.ReferralLinkCopied,
        referralLinkCopiedProps({ has_code: true }),
      );
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setError("Couldn’t copy automatically — select the link and copy it.");
    }
  }, [link, referralCode]);

  return (
    <GlassPanel className="space-y-4 p-6">
      <div className="flex items-start gap-3">
        <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-primary/15 text-primary">
          <Share2 className="h-5 w-5" aria-hidden="true" />
        </span>
        <div className="space-y-1">
          <h2 className="text-lg font-semibold font-[family-name:var(--font-space-grotesk)]">
            Share MindMap beta
          </h2>
          <p className="text-sm leading-relaxed text-muted-foreground">
            Invite a friend with a private link. We never share your journal,
            check-ins, or email in the invite.
          </p>
        </div>
      </div>

      {link ? (
        <div className="space-y-2">
          <label className="text-xs font-medium text-muted-foreground" htmlFor="referral-link">
            Your referral link
          </label>
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <div className="flex min-h-11 flex-1 items-center gap-2 rounded-full border border-white/40 bg-white/45 px-4 text-sm text-foreground backdrop-blur-xl">
              <Link2 className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
              <input
                id="referral-link"
                readOnly
                value={link}
                className="w-full bg-transparent text-sm outline-none"
                onFocus={(e) => e.currentTarget.select()}
              />
            </div>
            <GlassButton
              type="button"
              glow
              className="min-h-11 shrink-0 px-5"
              onClick={() => void onCopy()}
            >
              {copied ? (
                <>
                  <Check className="h-4 w-4" aria-hidden="true" />
                  Copied
                </>
              ) : (
                "Copy link"
              )}
            </GlassButton>
          </div>
        </div>
      ) : (
        <p className="text-sm text-muted-foreground">
          Generating your invite link…
        </p>
      )}

      {typeof referralCount === "number" && referralCount > 0 ? (
        <p className="text-xs text-muted-foreground">
          {referralCount} friend{referralCount === 1 ? "" : "s"} joined with
          your link.
        </p>
      ) : (
        <p className="text-xs text-muted-foreground">
          Friends who join see a quiet “Invited to the MindMap free beta” note
          — nothing about you is shown.
        </p>
      )}

      {error ? (
        <p className="text-xs text-destructive" role="status">
          {error}
        </p>
      ) : null}

      <p className="text-xs leading-relaxed text-muted-foreground">
        MindMap is a self-tracking tool for wellness reflection — not medical
        advice. Journal entries are encrypted (AES-256-GCM); export or delete
        anytime.
      </p>
    </GlassPanel>
  );
}
