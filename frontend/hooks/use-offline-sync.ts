"use client";

import { useCallback, useEffect, useState } from "react";
import { queueCount, resetQueuedAttempts } from "@/lib/offline-queue";
import { flushOfflineQueue } from "@/lib/offline-flush";
import { syncQueuedEntries } from "@/app/(app)/journal/sync-actions";
import { saveCheckIn } from "@/app/(app)/today/actions";
import { logMedAdherence } from "@/app/(app)/medications/actions";

/**
 * Offline-first sync for journal, check-in, and med-log writes. Tracks
 * connectivity + pending queue, auto-flushes on reconnect, focus, and mount.
 * Wrap writes: when offline (or on a dropped request), enqueue; when online,
 * write directly (callers do the direct write themselves).
 */
export function useOfflineSync() {
  const [isOnline, setIsOnline] = useState(
    () => (typeof navigator !== "undefined" ? navigator.onLine : true),
  );
  const [pendingCount, setPendingCount] = useState(() =>
    typeof window !== "undefined" ? queueCount() : 0,
  );
  const [syncing, setSyncing] = useState(false);

  const refresh = useCallback(() => setPendingCount(queueCount()), []);

  const syncNow = useCallback(async () => {
    if (queueCount() === 0) {
      setPendingCount(0);
      return;
    }
    setSyncing(true);
    try {
      await flushOfflineQueue({
        syncJournal: syncQueuedEntries,
        syncCheckIn: async (payload, entryDate) => {
          const res = await saveCheckIn(payload, entryDate);
          if (res && "error" in res && res.error) return { error: res.error };
          return { success: true };
        },
        syncMedLog: async (payload) => {
          const res = await logMedAdherence(
            payload.scheduleId,
            payload.wasTaken,
            payload.wasSkipped,
            payload.entryDate,
          );
          if (res && "error" in res && res.error) return { error: res.error };
          return { success: true };
        },
      });
    } finally {
      setSyncing(false);
      setPendingCount(queueCount());
    }
  }, []);

  useEffect(() => {
    const onOnline = () => {
      setIsOnline(true);
      try {
        resetQueuedAttempts();
      } catch {
        // Persistence errors must not block a flush attempt.
      }
      void syncNow();
    };
    const onOffline = () => setIsOnline(false);
    const onFocus = () => {
      if (document.visibilityState === "hidden") return;
      refresh();
      if (navigator.onLine) void syncNow();
    };

    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onFocus);

    const t = setInterval(refresh, 4000);
    // Opportunistic flush on mount if anything is pending.
    if (navigator.onLine) void syncNow();

    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onFocus);
      clearInterval(t);
    };
  }, [refresh, syncNow]);

  return { isOnline, pendingCount, syncing, syncNow };
}
