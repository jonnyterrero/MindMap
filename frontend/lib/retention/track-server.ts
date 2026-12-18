import "server-only";

import { captureServerEvent } from "@/lib/analytics-server";
import {
  asAnalyticsEventName,
  retentionWave2Props,
  type RetentionWave2EventName,
} from "./events";

/** Server-side fire-and-forget (consent gated inside captureServerEvent). */
export async function trackRetentionServerEvent(
  userId: string,
  event: RetentionWave2EventName,
): Promise<void> {
  await captureServerEvent(
    userId,
    asAnalyticsEventName(event),
    retentionWave2Props(),
  );
}
