"use client";

import { useCallback, useState, useSyncExternalStore } from "react";
import { Button } from "@/components/ui/button";
import type { WelcomeBackState } from "@/lib/retention/welcome-back";

const DISMISS_KEY = "mindmap.welcome-back.dismissed-for";

type Props = {
  welcome: WelcomeBackState;
  /** YYYY-MM-DD — dismiss is scoped to this calendar day. */
  today: string;
};

function subscribeStorage(onStoreChange: () => void) {
  window.addEventListener("storage", onStoreChange);
  return () => window.removeEventListener("storage", onStoreChange);
}

function readDismissedFor(): string | null {
  try {
    return window.localStorage.getItem(DISMISS_KEY);
  } catch {
    return null;
  }
}

/**
 * Warm, non-guilt welcome after ≥3 days away.
 * Dismiss persists for the current calendar day only.
 */
export function WelcomeBackCard({ welcome, today }: Props) {
  const dismissedFor = useSyncExternalStore(
    subscribeStorage,
    readDismissedFor,
    () => null,
  );
  const [localDismissed, setLocalDismissed] = useState(false);

  const dismiss = useCallback(() => {
    try {
      window.localStorage.setItem(DISMISS_KEY, today);
    } catch {
      // ignore
    }
    setLocalDismissed(true);
  }, [today]);

  if (!welcome.show || localDismissed || dismissedFor === today) return null;

  return (
    <div
      className="space-y-2 rounded-md border border-primary/20 bg-primary/5 p-4"
      data-testid="welcome-back-card"
      role="status"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-1">
          <p className="text-sm font-medium text-foreground">
            {welcome.headline}
          </p>
          <p className="text-xs text-muted-foreground">{welcome.body}</p>
        </div>
        <Button
          type="button"
          size="sm"
          variant="ghost"
          className="shrink-0"
          onClick={dismiss}
          data-testid="welcome-back-dismiss"
        >
          Dismiss
        </Button>
      </div>
    </div>
  );
}
