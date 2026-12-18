/**
 * Offline queue (web)
 * -------------------
 * Browser-only localStorage queue for writes made while offline or when a
 * request fails due to a dropped connection. On the web this is the persistence
 * layer; in the native app the same queue is mirrored to SQLite
 * (@capacitor-community/sqlite) — see MOBILE.md. The server table
 * `mindmap_offline_queue` backs the native sync + conflict tracking.
 *
 * Item kinds: journal, checkin, med_log. Check-ins and med logs are deduped by
 * a stable clientKey so re-submits while offline replace the prior queued row
 * instead of stacking duplicates. Clearing the queue on logout is required so
 * a shared device never leaks another account's pending PHI-adjacent writes.
 *
 * Payload shapes are duplicated here (not imported from server actions) so unit
 * tests can load this module under Node without resolving `@/` server graphs.
 */

const KEY = "mindmap_offline_queue_v1";

/** Thrown when localStorage cannot persist the queue (quota / private mode). */
export class OfflineQueuePersistError extends Error {
  constructor(message = "Could not save this item on this device") {
    super(message);
    this.name = "OfflineQueuePersistError";
  }
}

export type OfflineQueueKind = "journal" | "checkin" | "med_log";

/** Mirrors JournalPayload from journal/actions — keep fields in sync. */
export type JournalQueuePayload = {
  entry_date: string;
  title: string | null;
  content: string;
  mood_tags: string[];
  is_private: boolean;
};

/** Mirrors EntryPayload from today/actions — keep fields in sync. */
export type CheckInQueuePayload = {
  sleep_minutes: number | null;
  sleep_quality: number | null;
  bed_time: string | null;
  wake_time: string | null;
  mood_valence: number | null;
  anxiety: number | null;
  depression: number | null;
  mania: number | null;
  focus: number | null;
  productivity: number | null;
  migraine: boolean;
  migraine_intensity: number | null;
  migraine_aura: boolean | null;
  notes: string | null;
};

export type MedLogPayload = {
  scheduleId: string;
  wasTaken: boolean;
  wasSkipped: boolean;
  /** Calendar date the log applies to (YYYY-MM-DD), for idempotent upserts. */
  entryDate: string;
};

export type QueuedJournalEntry = {
  localId: string;
  kind?: "journal";
  payload: JournalQueuePayload;
  createdAt: string;
  clientKey?: string;
  attempts?: number;
  lastError?: string | null;
};

export type QueuedCheckIn = {
  localId: string;
  kind: "checkin";
  payload: CheckInQueuePayload;
  /** Calendar date for the check-in (YYYY-MM-DD). */
  entryDate: string;
  createdAt: string;
  clientKey: string;
  attempts?: number;
  lastError?: string | null;
};

export type QueuedMedLog = {
  localId: string;
  kind: "med_log";
  payload: MedLogPayload;
  createdAt: string;
  clientKey: string;
  attempts?: number;
  lastError?: string | null;
};

export type QueuedItem = QueuedJournalEntry | QueuedCheckIn | QueuedMedLog;

function newLocalId(): string {
  const rand =
    typeof crypto !== "undefined" && "randomUUID" in crypto
      ? crypto.randomUUID().slice(0, 8)
      : Math.random().toString(36).slice(2, 10);
  return `local-${Date.now()}-${rand}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Normalize legacy journal-only rows (no `kind`) into the typed union. */
function normalizeItem(raw: unknown): QueuedItem | null {
  if (!isRecord(raw)) return null;
  const localId = typeof raw.localId === "string" ? raw.localId : null;
  const createdAt = typeof raw.createdAt === "string" ? raw.createdAt : null;
  if (!localId || !createdAt || !isRecord(raw.payload)) return null;

  const kind = raw.kind;
  if (kind === "checkin") {
    const entryDate = typeof raw.entryDate === "string" ? raw.entryDate : null;
    const clientKey =
      typeof raw.clientKey === "string"
        ? raw.clientKey
        : entryDate
          ? checkInClientKey(entryDate)
          : null;
    if (!entryDate || !clientKey) return null;
    return {
      localId,
      kind: "checkin",
      payload: raw.payload as CheckInQueuePayload,
      entryDate,
      createdAt,
      clientKey,
      attempts: typeof raw.attempts === "number" ? raw.attempts : 0,
      lastError: typeof raw.lastError === "string" ? raw.lastError : null,
    };
  }

  if (kind === "med_log") {
    const payload = raw.payload as MedLogPayload;
    if (typeof payload.scheduleId !== "string" || typeof payload.entryDate !== "string") {
      return null;
    }
    const clientKey =
      typeof raw.clientKey === "string"
        ? raw.clientKey
        : medLogClientKey(payload.scheduleId, payload.entryDate);
    return {
      localId,
      kind: "med_log",
      payload,
      createdAt,
      clientKey,
      attempts: typeof raw.attempts === "number" ? raw.attempts : 0,
      lastError: typeof raw.lastError === "string" ? raw.lastError : null,
    };
  }

  // Journal (explicit or legacy).
  const clientKey =
    typeof raw.clientKey === "string" ? raw.clientKey : `journal:${localId}`;
  return {
    localId,
    kind: "journal",
    payload: raw.payload as JournalQueuePayload,
    createdAt,
    clientKey,
    attempts: typeof raw.attempts === "number" ? raw.attempts : 0,
    lastError: typeof raw.lastError === "string" ? raw.lastError : null,
  };
}

function read(): QueuedItem[] {
  if (typeof window === "undefined") return [];
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(KEY) ?? "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed.map(normalizeItem).filter((i): i is QueuedItem => i !== null);
  } catch {
    return [];
  }
}

function write(items: QueuedItem[]) {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(items));
  } catch {
    throw new OfflineQueuePersistError();
  }
  // Confirm the write actually landed (some private-mode shims swallow errors).
  try {
    const stored = window.localStorage.getItem(KEY);
    const parsed: unknown = JSON.parse(stored ?? "null");
    if (!Array.isArray(parsed) || parsed.length !== items.length) {
      throw new OfflineQueuePersistError();
    }
  } catch (err) {
    if (err instanceof OfflineQueuePersistError) throw err;
    throw new OfflineQueuePersistError();
  }
}

export function checkInClientKey(entryDate: string): string {
  return `checkin:${entryDate}`;
}

export function medLogClientKey(scheduleId: string, entryDate: string): string {
  return `med_log:${scheduleId}:${entryDate}`;
}

/**
 * Upsert by clientKey when provided (check-ins / med logs). Journals always
 * append. Returns the stored item.
 */
function upsertByClientKey(item: QueuedItem): QueuedItem {
  const items = read();
  const key = item.clientKey;
  if (key && (item.kind === "checkin" || item.kind === "med_log")) {
    const idx = items.findIndex((i) => i.clientKey === key);
    if (idx >= 0) {
      const next = [...items];
      next[idx] = item;
      write(next);
      return item;
    }
  }
  write([...items, item]);
  return item;
}

function storedHas(localId: string): boolean {
  return read().some((i) => i.localId === localId);
}

export function enqueueJournalEntry(payload: JournalQueuePayload): QueuedJournalEntry {
  const localId = newLocalId();
  const item: QueuedJournalEntry = {
    localId,
    kind: "journal",
    payload,
    createdAt: new Date().toISOString(),
    clientKey: `journal:${localId}`,
    attempts: 0,
    lastError: null,
  };
  write([...read(), item]);
  if (!storedHas(item.localId)) throw new OfflineQueuePersistError();
  return item;
}

export function enqueueCheckIn(
  payload: CheckInQueuePayload,
  entryDate: string,
): QueuedCheckIn {
  const item: QueuedCheckIn = {
    localId: newLocalId(),
    kind: "checkin",
    payload,
    entryDate,
    createdAt: new Date().toISOString(),
    clientKey: checkInClientKey(entryDate),
    attempts: 0,
    lastError: null,
  };
  const stored = upsertByClientKey(item) as QueuedCheckIn;
  if (!storedHas(stored.localId)) throw new OfflineQueuePersistError();
  return stored;
}

export function enqueueMedLog(payload: MedLogPayload): QueuedMedLog {
  const item: QueuedMedLog = {
    localId: newLocalId(),
    kind: "med_log",
    payload,
    createdAt: new Date().toISOString(),
    clientKey: medLogClientKey(payload.scheduleId, payload.entryDate),
    attempts: 0,
    lastError: null,
  };
  const stored = upsertByClientKey(item) as QueuedMedLog;
  if (!storedHas(stored.localId)) throw new OfflineQueuePersistError();
  return stored;
}

export function getQueuedEntries(): QueuedItem[] {
  return read();
}

/** @deprecated Prefer getQueuedEntries — kept for journal call sites. */
export function getQueuedJournalEntries(): QueuedJournalEntry[] {
  return read().filter(
    (i): i is QueuedJournalEntry => !i.kind || i.kind === "journal",
  );
}

export function removeQueued(localIds: string[]) {
  const set = new Set(localIds);
  write(read().filter((i) => !set.has(i.localId)));
}

export function markQueuedAttempt(localId: string, errorMessage: string | null) {
  write(
    read().map((i) =>
      i.localId === localId
        ? {
            ...i,
            attempts: (i.attempts ?? 0) + 1,
            lastError: errorMessage,
          }
        : i,
    ),
  );
}

export function queueCount(): number {
  return read().length;
}

/** Wipe the local queue — call on logout so accounts never share pending items. */
export function clearOfflineQueue(): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    write([]);
  }
}

/**
 * Queued items stay recoverable after any number of failures. Attempts are
 * recorded for diagnostics; flush still retries so a later reconnect can sync.
 */
export function shouldRetryQueuedItem(_item: QueuedItem): boolean {
  return true;
}

/** Reset attempt counters so a recovered network / explicit retry can flush. */
export function resetQueuedAttempts() {
  write(
    read().map((i) => ({
      ...i,
      attempts: 0,
      lastError: null,
    })),
  );
}

/** True when the browser reports offline or the error looks like a network drop. */
export function isOfflineOrNetworkFailure(error?: unknown): boolean {
  if (typeof navigator !== "undefined" && navigator.onLine === false) return true;
  if (error == null) return false;
  const message =
    error instanceof Error
      ? error.message
      : typeof error === "string"
        ? error
        : "";
  return /failed to fetch|networkerror|network request failed|load failed|offline|econnrefused|etimedout|fetch failed/i.test(
    message,
  );
}
