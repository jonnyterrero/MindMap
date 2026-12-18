"use client";

import posthog from "posthog-js";
import { captureEvent } from "@/lib/analytics";
import type { AnalyticsEventName, AnalyticsProps } from "@/lib/analytics-events";

const QUEUE_KEY = "mindmap_funnel_event_queue_v1";
const QUEUE_MAX = 20;

type QueuedFunnelEvent = {
  event: AnalyticsEventName;
  properties?: AnalyticsProps;
};

function readQueue(): QueuedFunnelEvent[] {
  try {
    const raw = window.sessionStorage.getItem(QUEUE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed as QueuedFunnelEvent[]) : [];
  } catch {
    return [];
  }
}

function writeQueue(items: QueuedFunnelEvent[]): void {
  try {
    window.sessionStorage.setItem(
      QUEUE_KEY,
      JSON.stringify(items.slice(-QUEUE_MAX)),
    );
  } catch {
    // best-effort
  }
}

function capturingAllowed(): boolean {
  try {
    return Boolean(posthog.has_opted_in_capturing?.());
  } catch {
    return false;
  }
}

/**
 * Consent-aware funnel capture.
 * If PostHog is opted in, send immediately. Otherwise queue anonymous
 * flag-only events in sessionStorage until capture becomes available.
 */
export function captureFunnelEvent(
  event: AnalyticsEventName,
  properties?: AnalyticsProps,
): void {
  try {
    if (capturingAllowed()) {
      captureEvent(event, properties);
      return;
    }
    const queue = readQueue();
    queue.push({ event, properties });
    writeQueue(queue);
  } catch {
    // never block UX
  }
}

/** Flush queued funnel events once the visitor has opted into analytics. */
export function flushQueuedFunnelEvents(): void {
  try {
    if (!capturingAllowed()) return;
    const queue = readQueue();
    if (queue.length === 0) return;
    writeQueue([]);
    for (const item of queue) {
      captureEvent(item.event, item.properties);
    }
  } catch {
    // swallow
  }
}
