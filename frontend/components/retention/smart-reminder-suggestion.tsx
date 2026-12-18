"use client";

import { useCallback, useState, useSyncExternalStore, useTransition } from "react";
import { Button } from "@/components/ui/button";
import { acceptSmartReminderTime } from "@/app/(app)/settings/smart-reminder-actions";
import type { SmartReminderSuggestion } from "@/lib/retention/smart-reminder";

const DISMISS_KEY = "mindmap.smart-reminder.dismissed";

type Props = {
  suggestion: SmartReminderSuggestion;
  /** Compact strip for Home; default is Settings card layout. */
  variant?: "settings" | "home";
};

function subscribeStorage(onStoreChange: () => void) {
  window.addEventListener("storage", onStoreChange);
  return () => window.removeEventListener("storage", onStoreChange);
}

function readDismissedTime(): string | null {
  try {
    return window.localStorage.getItem(DISMISS_KEY);
  } catch {
    return null;
  }
}

export function SmartReminderSuggestionCard({
  suggestion,
  variant = "settings",
}: Props) {
  const dismissedTime = useSyncExternalStore(
    subscribeStorage,
    readDismissedTime,
    () => null,
  );
  const [localDismissed, setLocalDismissed] = useState(false);
  const [accepted, setAccepted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isPending, startTransition] = useTransition();

  const hidden =
    localDismissed || dismissedTime === suggestion.reminderTime;

  const persistDismiss = useCallback(() => {
    try {
      window.localStorage.setItem(DISMISS_KEY, suggestion.reminderTime);
    } catch {
      // ignore quota / private mode
    }
    setLocalDismissed(true);
  }, [suggestion.reminderTime]);

  if (hidden) return null;

  if (accepted) {
    return (
      <p
        className="text-xs text-muted-foreground"
        role="status"
        data-testid="smart-reminder-accepted"
      >
        Gentle reminder set for {suggestion.displayTime}.
      </p>
    );
  }

  function accept() {
    setError(null);
    startTransition(async () => {
      const result = await acceptSmartReminderTime(suggestion.reminderTime);
      if ("error" in result) {
        setError(result.error);
        return;
      }
      persistDismiss();
      setAccepted(true);
    });
  }

  return (
    <div
      className={
        variant === "home"
          ? "space-y-2 rounded-md border border-dashed border-border p-3"
          : "space-y-2 rounded-md border border-dashed border-border bg-muted/20 p-3"
      }
      data-testid="smart-reminder-suggestion"
    >
      <p className="text-sm text-foreground">{suggestion.promptLine}</p>
      <div className="flex flex-wrap gap-2">
        <Button
          type="button"
          size="sm"
          disabled={isPending}
          onClick={accept}
          data-testid="smart-reminder-accept"
        >
          Yes, remind me then
        </Button>
        <Button
          type="button"
          size="sm"
          variant="ghost"
          disabled={isPending}
          onClick={persistDismiss}
          data-testid="smart-reminder-dismiss"
        >
          Not now
        </Button>
      </div>
      {error && <p className="text-xs text-destructive">{error}</p>}
    </div>
  );
}
