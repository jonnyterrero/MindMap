"use client";

import { useEffect, useRef } from "react";
import { RetentionWave2Event } from "@/lib/retention/events";
import { trackRetentionClientEvent } from "@/lib/retention/track-client";

/** Fire `recap_viewed` once per mount of the weekly recap page. */
export function RecapViewedTracker() {
  const fired = useRef(false);

  useEffect(() => {
    if (fired.current) return;
    fired.current = true;
    trackRetentionClientEvent(RetentionWave2Event.RecapViewed);
  }, []);

  return null;
}
