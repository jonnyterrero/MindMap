"use client";

import { useOfflineSync } from "@/hooks/use-offline-sync";
import { cn } from "@/lib/utils";
import { Loader2 } from "lucide-react";

/**
 * Subtle header status for offline queue: hidden when fully synced online.
 * Amber = pending, soft red = offline with queued items, spinner while flushing.
 */
export function SyncIndicator() {
  const { isOnline, pendingCount, syncing, syncNow } = useOfflineSync();

  // Nothing to show when online and fully synced.
  if (isOnline && pendingCount === 0 && !syncing) return null;

  const color = !isOnline
    ? "bg-amber-600"
    : pendingCount > 0
      ? "bg-amber-500"
      : "bg-emerald-500";
  const label = !isOnline
    ? pendingCount
      ? `Saved offline · ${pendingCount} waiting`
      : "You're offline"
    : syncing
      ? "Syncing saved items…"
      : `${pendingCount} waiting to sync`;

  return (
    <button
      type="button"
      onClick={() => isOnline && syncNow()}
      className="flex items-center gap-1.5 rounded-full border border-border/60 bg-background/70 px-2 py-1 text-xs text-muted-foreground"
      title={label}
      aria-live="polite"
    >
      {syncing ? (
        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
      ) : (
        <span className={cn("h-2 w-2 rounded-full", color)} aria-hidden="true" />
      )}
      <span className="hidden sm:inline">{label}</span>
    </button>
  );
}
