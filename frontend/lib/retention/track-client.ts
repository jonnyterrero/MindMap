"use client";

import { captureEvent } from "@/lib/analytics";
import {
  asAnalyticsEventName,
  retentionWave2Props,
  type RetentionWave2EventName,
} from "./events";

/** Client-side fire-and-forget (PostHog opt-in gated inside captureEvent). */
export function trackRetentionClientEvent(
  event: RetentionWave2EventName,
): void {
  captureEvent(asAnalyticsEventName(event), retentionWave2Props());
}
