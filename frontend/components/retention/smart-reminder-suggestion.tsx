"use client";

import { useCallback, useState, useSyncExternalStore, useTransition } from "react";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/button";
import { acceptSmartReminderTime } from "@/app/(app)/settings/smart-reminder-actions";
import {
  getPushNotificationOptIn,
  hasActivePushToken,
} from "@/app/(app)/settings/push-token-actions";
import {
  canScheduleDeviceNotifications,
  ensureNotificationPermission,
  syncDeviceNotifications,
  type ReminderRow,
} from "@/lib/notifications";
import type { SmartReminderSuggestion } from "@/lib/retention/smart-reminder";

const DISMISS_KEY = "mindmap.smart-reminder.dismissed";

type Props = {
  suggestion: SmartReminderSuggestion;
  /** Compact strip for Home; default is Settings card layout. */
  variant?: "settings" | "home";
  /** Settings uses this to refresh its reminder list after accept. */
  onAccepted?: (reminders: ReminderRow[]) => void;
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

async function syncDeviceAfterAccept(reminders: ReminderRow[]): Promise<void> {
  if (!canScheduleDeviceNotifications()) return;
  const granted = await ensureNotificationPermission();
  if (!granted) return;
  const pushOptIn = await getPushNotificationOptIn();
  const hasToken = await hasActivePushToken();
  await syncDeviceNotifications(reminders, {
    pushOptIn,
    hasActivePushToken: hasToken,
  });
}

export function SmartReminderSuggestionCard({
  suggestion,
  variant = "settings",
  onAccepted,
}: Props) {
  const router = useRouter();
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
    !accepted &&
    (localDismissed || dismissedTime === suggestion.reminderTime);

  const persistDismiss = useCallback(() => {
    try {
      window.localStorage.setItem(DISMISS_KEY, suggestion.reminderTime);
    } catch {
      // ignore quota / private mode
    }
    setLocalDismissed(true);
  }, [suggestion.reminderTime]);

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

  if (hidden) return null;

  function accept() {
    setError(null);
    startTransition(async () => {
      const result = await acceptSmartReminderTime(suggestion.reminderTime);
      if ("error" in result) {
        setError(result.error);
        return;
      }
      try {
        await syncDeviceAfterAccept(result.reminders);
      } catch {
        // Device schedule sync must not undo a saved reminder.
      }
      persistDismiss();
      setAccepted(true);
      onAccepted?.(result.reminders);
      router.refresh();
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
