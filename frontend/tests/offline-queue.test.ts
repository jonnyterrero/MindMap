import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import {
  clearOfflineQueue,
  enqueueCheckIn,
  enqueueJournalEntry,
  enqueueMedLog,
  getQueuedEntries,
  isOfflineOrNetworkFailure,
  markQueuedAttempt,
  queueCount,
  removeQueued,
  shouldRetryQueuedItem,
  OFFLINE_QUEUE_MAX_ATTEMPTS,
} from "../lib/offline-queue";
import { flushOfflineQueue } from "../lib/offline-flush";
import type { CheckInQueuePayload } from "../lib/offline-queue";

/** Minimal in-memory localStorage for Node unit tests. */
function installMemoryStorage() {
  const store = new Map<string, string>();
  const memory = {
    getItem(key: string) {
      return store.has(key) ? store.get(key)! : null;
    },
    setItem(key: string, value: string) {
      store.set(key, String(value));
    },
    removeItem(key: string) {
      store.delete(key);
    },
    clear() {
      store.clear();
    },
  };
  (globalThis as { localStorage?: typeof memory; window?: { localStorage: typeof memory } }).localStorage =
    memory;
  (globalThis as { window?: { localStorage: typeof memory } }).window = {
    localStorage: memory,
  };
  return store;
}

const emptyCheckIn = (): CheckInQueuePayload => ({
  sleep_minutes: 420,
  sleep_quality: 3,
  bed_time: null,
  wake_time: null,
  mood_valence: 0,
  anxiety: 2,
  depression: null,
  mania: null,
  focus: 6,
  productivity: 6,
  migraine: false,
  migraine_intensity: null,
  migraine_aura: null,
  notes: null,
});

beforeEach(() => {
  installMemoryStorage();
  clearOfflineQueue();
});

test("enqueue check-in while offline persists and counts", () => {
  enqueueCheckIn(emptyCheckIn(), "2026-03-18");
  assert.equal(queueCount(), 1);
  const items = getQueuedEntries();
  assert.equal(items[0].kind, "checkin");
  assert.equal((items[0] as { entryDate: string }).entryDate, "2026-03-18");
});

test("check-in dedupes by calendar day (idempotent client key)", () => {
  enqueueCheckIn(emptyCheckIn(), "2026-03-18");
  const second = enqueueCheckIn(
    { ...emptyCheckIn(), anxiety: 8, notes: "updated" },
    "2026-03-18",
  );
  assert.equal(queueCount(), 1);
  const item = getQueuedEntries()[0];
  assert.equal(item.localId, second.localId);
  assert.equal((item.payload as CheckInQueuePayload).anxiety, 8);
});

test("med log dedupes by schedule + day", () => {
  enqueueMedLog({
    scheduleId: "sched-1",
    wasTaken: true,
    wasSkipped: false,
    entryDate: "2026-03-18",
  });
  enqueueMedLog({
    scheduleId: "sched-1",
    wasTaken: false,
    wasSkipped: false,
    entryDate: "2026-03-18",
  });
  enqueueMedLog({
    scheduleId: "sched-2",
    wasTaken: true,
    wasSkipped: false,
    entryDate: "2026-03-18",
  });
  assert.equal(queueCount(), 2);
  const sched1 = getQueuedEntries().find(
    (i) => i.kind === "med_log" && i.payload.scheduleId === "sched-1",
  );
  assert.ok(sched1);
  assert.equal(sched1.kind === "med_log" && sched1.payload.wasTaken, false);
});

test("flush on reconnect removes successful items in order", async () => {
  enqueueJournalEntry({
    entry_date: "2026-03-18",
    title: null,
    content: "hello",
    mood_tags: [],
    is_private: true,
  });
  enqueueCheckIn(emptyCheckIn(), "2026-03-18");
  enqueueMedLog({
    scheduleId: "sched-1",
    wasTaken: true,
    wasSkipped: false,
    entryDate: "2026-03-18",
  });

  const order: string[] = [];
  const result = await flushOfflineQueue({
    syncJournal: async (payloads) => {
      order.push(`journal:${payloads.length}`);
      return { synced: payloads.length };
    },
    syncCheckIn: async (_payload, entryDate) => {
      order.push(`checkin:${entryDate}`);
      return { success: true };
    },
    syncMedLog: async (payload) => {
      order.push(`med:${payload.scheduleId}`);
      return { success: true };
    },
  });

  assert.deepEqual(order, ["journal:1", "checkin:2026-03-18", "med:sched-1"]);
  assert.equal(result.synced, 3);
  assert.equal(result.failed, 0);
  assert.equal(queueCount(), 0);
});

test("flush retries transient failures without dropping later successes", async () => {
  enqueueCheckIn(emptyCheckIn(), "2026-03-17");
  enqueueCheckIn({ ...emptyCheckIn(), anxiety: 4 }, "2026-03-18");

  let calls = 0;
  const result = await flushOfflineQueue({
    syncJournal: async () => ({ synced: 0 }),
    syncCheckIn: async (_payload, entryDate) => {
      calls += 1;
      if (entryDate === "2026-03-17") return { error: "Failed to fetch" };
      return { success: true };
    },
    syncMedLog: async () => ({ success: true }),
  });

  assert.equal(calls, 2);
  assert.equal(result.synced, 1);
  assert.equal(result.failed, 1);
  assert.equal(queueCount(), 1);
  const remaining = getQueuedEntries()[0];
  assert.equal(remaining.kind, "checkin");
  assert.equal((remaining.attempts ?? 0) >= 1, true);
});

test("clearOfflineQueue empties storage (logout hygiene)", () => {
  enqueueCheckIn(emptyCheckIn(), "2026-03-18");
  enqueueMedLog({
    scheduleId: "sched-1",
    wasTaken: true,
    wasSkipped: false,
    entryDate: "2026-03-18",
  });
  assert.equal(queueCount(), 2);
  clearOfflineQueue();
  assert.equal(queueCount(), 0);
  assert.deepEqual(getQueuedEntries(), []);
});

test("removeQueued and markQueuedAttempt update individual items", () => {
  const a = enqueueCheckIn(emptyCheckIn(), "2026-03-18");
  const b = enqueueMedLog({
    scheduleId: "sched-1",
    wasTaken: true,
    wasSkipped: false,
    entryDate: "2026-03-18",
  });
  markQueuedAttempt(a.localId, "timeout");
  const after = getQueuedEntries().find((i) => i.localId === a.localId);
  assert.equal(after?.attempts, 1);
  assert.equal(after?.lastError, "timeout");
  removeQueued([b.localId]);
  assert.equal(queueCount(), 1);
});

test("shouldRetryQueuedItem respects max attempts", () => {
  const item = enqueueCheckIn(emptyCheckIn(), "2026-03-18");
  for (let i = 0; i < OFFLINE_QUEUE_MAX_ATTEMPTS; i++) {
    markQueuedAttempt(item.localId, "fail");
  }
  const stuck = getQueuedEntries()[0];
  assert.equal(shouldRetryQueuedItem(stuck), false);
});

test("isOfflineOrNetworkFailure detects common network errors", () => {
  assert.equal(isOfflineOrNetworkFailure(new TypeError("Failed to fetch")), true);
  assert.equal(isOfflineOrNetworkFailure("NetworkError when attempting to fetch"), true);
  assert.equal(isOfflineOrNetworkFailure(new Error("validation failed")), false);
});

test("legacy journal rows without kind still load", () => {
  const legacy = [
    {
      localId: "local-1",
      payload: {
        entry_date: "2026-03-18",
        title: null,
        content: "legacy",
        mood_tags: [],
        is_private: true,
      },
      createdAt: "2026-03-18T12:00:00.000Z",
    },
  ];
  window.localStorage.setItem("mindmap_offline_queue_v1", JSON.stringify(legacy));
  const items = getQueuedEntries();
  assert.equal(items.length, 1);
  assert.equal(items[0].kind, "journal");
});
