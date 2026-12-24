"use client";

import { useCallback, useEffect, useState } from "react";
import { Capacitor } from "@capacitor/core";
import { Network } from "@capacitor/network";
import { connectedFromNetworkStatus, connectivitySource } from "@/lib/connectivity";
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

  // Native shell: WKWebView's navigator.onLine is unreliable, so the Network
  // plugin is the source of truth there (web keeps the browser events above).
  useEffect(() => {
    if (connectivitySource(Capacitor.isNativePlatform()) !== "capacitor-network") {
      return;
    }
    let cancelled = false;
    let handle: { remove: () => Promise<void> } | undefined;

    const onNativeOnline = () => {
      try {
        resetQueuedAttempts();
      } catch {
        // Persistence errors must not block a flush attempt.
      }
      void syncNow();
    };

    Network.getStatus()
      .then((s) => {
        if (!cancelled) setIsOnline(connectedFromNetworkStatus(s));
      })
      .catch(() => undefined);
    Network.addListener("networkStatusChange", (s) => {
      const online = connectedFromNetworkStatus(s);
      setIsOnline(online);
      if (online) onNativeOnline();
    })
      .then((h) => {
        if (cancelled) void h.remove();
        else handle = h;
      })
      .catch(() => undefined);

    return () => {
      cancelled = true;
      if (handle) void handle.remove();
    };
  }, [syncNow]);

  return { isOnline, pendingCount, syncing, syncNow };
}
