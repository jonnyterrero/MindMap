"use client";

import { useEffect } from "react";
import { ANALYTICS_CONSENT_CHANGED_EVENT } from "@/lib/analytics-consent";
import { captureAttribution } from "@/lib/attribution";
import { flushQueuedFunnelEvents } from "@/lib/attribution/funnel-capture";

/**
 * Captures first-touch UTM / ref / referrer host into first-party storage.
 * Mount once on the public landing page. Zero PII/PHI.
 */
export function AttributionCapture() {
  useEffect(() => {
    captureAttribution({
      searchParams: new URLSearchParams(window.location.search),
      documentReferrer: document.referrer,
    });
    flushQueuedFunnelEvents();
    const onConsent = () => flushQueuedFunnelEvents();
    window.addEventListener(ANALYTICS_CONSENT_CHANGED_EVENT, onConsent);
    return () =>
      window.removeEventListener(ANALYTICS_CONSENT_CHANGED_EVENT, onConsent);
  }, []);

  return null;
}
