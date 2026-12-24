"use client";

import { useState, useTransition } from "react";
import { logMedAdherence } from "@/app/(app)/medications/actions";
import { calendarDate } from "@/lib/local-date";
import {
  enqueueMedLog,
  isOfflineOrNetworkFailure,
  OfflineQueuePersistError,
} from "@/lib/offline-queue";
import { Checkbox } from "@/components/ui/checkbox";
import { hapticSelection } from "@/lib/native-feedback";
import { Label } from "@/components/ui/label";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Pill, Clock } from "lucide-react";

type MedWithStatus = {
  id: string;
  name: string;
  dosage: string | null;
  reminder_time: string | null;
  was_taken: boolean;
  was_skipped: boolean;
};

export function MedChecklist({
  meds: initialMeds,
  timeZone,
}: {
  meds: MedWithStatus[];
  timeZone: string;
}) {
  const [isPending, startTransition] = useTransition();
  const [meds, setMeds] = useState(initialMeds);
  const [queuedHint, setQueuedHint] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const takenCount = meds.filter((m) => m.was_taken).length;

  function handleToggle(scheduleId: string, currentlyTaken: boolean) {
    const nextTaken = !currentlyTaken;
    hapticSelection();
    setError(null);
    setMeds((prev) =>
      prev.map((m) =>
        m.id === scheduleId ? { ...m, was_taken: nextTaken } : m,
      ),
    );

    const entryDate = calendarDate(timeZone);
    const revert = () => {
      setMeds((prev) =>
        prev.map((m) =>
          m.id === scheduleId ? { ...m, was_taken: currentlyTaken } : m,
        ),
      );
    };
    const enqueue = () => {
      try {
        enqueueMedLog({
          scheduleId,
          wasTaken: nextTaken,
          wasSkipped: false,
          entryDate,
        });
        setQueuedHint(true);
      } catch (err) {
        revert();
        setError(
          err instanceof OfflineQueuePersistError
            ? "Could not save this medication log on this device."
            : "Could not save this medication log on this device.",
        );
      }
    };

    if (typeof navigator !== "undefined" && !navigator.onLine) {
      enqueue();
      return;
    }

    startTransition(async () => {
      try {
        // Online path: server resolves "today" from the profile timezone.
        const res = await logMedAdherence(scheduleId, nextTaken, false);
        if (res && "error" in res && res.error) {
          if (isOfflineOrNetworkFailure(res.error)) {
            enqueue();
            return;
          }
          revert();
        }
      } catch (err) {
        if (isOfflineOrNetworkFailure(err)) {
          enqueue();
          return;
        }
        revert();
      }
    });
  }

  return (
    <Card className="glass-card">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Pill className="h-5 w-5 text-primary" /> Medications
        </CardTitle>
        <CardDescription>
          {takenCount}/{meds.length} taken today
          {queuedHint ? " · saved offline until sync" : ""}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {error && (
          <p className="text-sm text-destructive" role="alert">
            {error}
          </p>
        )}
        {meds.map((med) => (
          <div key={med.id} className="flex items-center gap-3">
            <Checkbox
              id={`med-${med.id}`}
              checked={med.was_taken}
              onCheckedChange={() => handleToggle(med.id, med.was_taken)}
              disabled={isPending}
            />
            <Label
              htmlFor={`med-${med.id}`}
              className={`cursor-pointer flex-1 ${
                med.was_taken ? "line-through text-muted-foreground" : ""
              }`}
            >
              {med.name}
              {med.dosage && (
                <span className="text-muted-foreground ml-1">{med.dosage}</span>
              )}
            </Label>
            {med.reminder_time && (
              <span className="text-xs text-muted-foreground flex items-center gap-1">
                <Clock className="h-3 w-3" />
                {med.reminder_time}
              </span>
            )}
          </div>
        ))}
      </CardContent>
    </Card>
  );
}
