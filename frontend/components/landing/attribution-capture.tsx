"use client";

import { useEffect } from "react";
import { captureAttribution } from "@/lib/attribution";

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
  }, []);

  return null;
}
