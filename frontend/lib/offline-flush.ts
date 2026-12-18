/**
 * Flush helpers for the web offline queue.
 * Processes items in FIFO order, removes only successful ones, and bumps
 * attempt counters on transient failures so partial flushes stay resilient.
 * Concurrent callers share a single in-flight flush so focus + visibility
 * events cannot double-insert journal rows.
 */
import {
  getQueuedEntries,
  markQueuedAttempt,
  removeQueued,
  type QueuedItem,
  type MedLogPayload,
  type JournalQueuePayload,
  type CheckInQueuePayload,
} from "./offline-queue";

export type FlushAdapters = {
  syncJournal: (
    payloads: JournalQueuePayload[],
  ) => Promise<{ error: string } | { synced: number }>;
  syncCheckIn: (
    payload: CheckInQueuePayload,
    entryDate: string,
  ) => Promise<{ error: string } | { success: true }>;
  syncMedLog: (
    payload: MedLogPayload,
  ) => Promise<{ error: string } | { success: true }>;
};

export type FlushResult = {
  synced: number;
  failed: number;
  remaining: number;
};

let inFlight: Promise<FlushResult> | null = null;

async function runFlush(adapters: FlushAdapters): Promise<FlushResult> {
  const items = getQueuedEntries();
  if (items.length === 0) {
    return { synced: 0, failed: 0, remaining: 0 };
  }

  let synced = 0;
  let failed = 0;
  let i = 0;

  while (i < items.length) {
    const item = items[i];

    if (!item.kind || item.kind === "journal") {
      // Batch contiguous journal writes.
      const batch: QueuedItem[] = [];
      while (i < items.length && (!items[i].kind || items[i].kind === "journal")) {
        batch.push(items[i]);
        i += 1;
      }
      const payloads = batch.map((b) => b.payload as JournalQueuePayload);
      const result = await adapters.syncJournal(payloads);
      if ("error" in result) {
        failed += batch.length;
        for (const b of batch) markQueuedAttempt(b.localId, result.error);
      } else {
        removeQueued(batch.map((b) => b.localId));
        synced += batch.length;
      }
      continue;
    }

    if (item.kind === "checkin") {
      const result = await adapters.syncCheckIn(item.payload, item.entryDate);
      if ("error" in result) {
        failed += 1;
        markQueuedAttempt(item.localId, result.error);
      } else {
        removeQueued([item.localId]);
        synced += 1;
      }
      i += 1;
      continue;
    }

    if (item.kind === "med_log") {
      const result = await adapters.syncMedLog(item.payload);
      if ("error" in result) {
        failed += 1;
        markQueuedAttempt(item.localId, result.error);
      } else {
        removeQueued([item.localId]);
        synced += 1;
      }
      i += 1;
      continue;
    }

    // Unknown / corrupt row — drop so it cannot block the queue forever.
    removeQueued([item.localId]);
    i += 1;
  }

  return { synced, failed, remaining: getQueuedEntries().length };
}

/**
 * Flush the current queue using the provided adapters.
 * Journal items in a contiguous run are batched; check-ins and med logs sync
 * one at a time so a single failure does not block later unrelated kinds.
 * Overlapping calls wait on the same in-flight promise.
 */
export async function flushOfflineQueue(
  adapters: FlushAdapters,
): Promise<FlushResult> {
  if (inFlight) return inFlight;
  inFlight = runFlush(adapters).finally(() => {
    inFlight = null;
  });
  return inFlight;
}
