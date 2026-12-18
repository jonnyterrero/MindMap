"use client";

import { useState, useTransition } from "react";
import { setEmailNotificationsOptIn } from "@/app/(app)/settings/reminder-actions";
import { Button } from "@/components/ui/button";

/**
 * Day-1 optional prompt. Privacy promise stays in copy — never PHI in email.
 */
export function EmailOptInPrompt() {
  const [dismissed, setDismissed] = useState(false);
  const [optedIn, setOptedIn] = useState(false);
  const [isPending, startTransition] = useTransition();
  const [error, setError] = useState<string | null>(null);

  if (dismissed || optedIn) {
    return optedIn ? (
      <p className="text-xs text-muted-foreground" role="status">
        Email reminders on — we never include how you&apos;re feeling.
      </p>
    ) : null;
  }

  function choose(enabled: boolean) {
    setError(null);
    if (!enabled) {
      setDismissed(true);
      return;
    }
    startTransition(async () => {
      const result = await setEmailNotificationsOptIn(true);
      if ("error" in result) {
        setError(result.error);
        return;
      }
      setOptedIn(true);
    });
  }

  return (
    <div
      className="space-y-2 rounded-md border border-dashed border-border p-3"
      data-testid="email-opt-in-prompt"
    >
      <p className="text-xs text-muted-foreground">
        Want a gentle reminder by email? We never include how you&apos;re feeling.
      </p>
      <div className="flex gap-2">
        <Button
          type="button"
          size="sm"
          disabled={isPending}
          onClick={() => choose(true)}
        >
          Yes
        </Button>
        <Button
          type="button"
          size="sm"
          variant="ghost"
          disabled={isPending}
          onClick={() => choose(false)}
        >
          Not now
        </Button>
      </div>
      {error && <p className="text-xs text-destructive">{error}</p>}
    </div>
  );
}
