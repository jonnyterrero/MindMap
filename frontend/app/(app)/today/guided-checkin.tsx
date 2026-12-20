"use client";

import { useEffect, useMemo, useState, useTransition } from "react";
import Link from "next/link";
import { getWeekSleepSnapshot, saveCheckIn, type EntryPayload } from "./actions";
import { RoutineChecklist } from "./routine-checklist";
import { MedChecklist } from "./med-checklist";
import { MedicalDisclaimer } from "@/components/medical-disclaimer";
import { MilestonePath } from "@/components/retention/milestone-path";
import { BASELINE_DAYS, getPlanProgress } from "@/lib/guided-plan";
import { calendarDate } from "@/lib/local-date";
import { computeConsistency } from "@/lib/retention/consistency";
import {
  checkInCardLabel,
  foldTodayIntoDay7Snapshot,
  getMilestonePathState,
  milestoneContent,
  type Day7Snapshot,
} from "@/lib/retention/milestones";
import {
  enqueueCheckIn,
  isOfflineOrNetworkFailure,
  OfflineQueuePersistError,
} from "@/lib/offline-queue";
import { calculateMindMapScore } from "@/lib/mindmap-score";
import { hapticSelection, hapticSuccess } from "@/lib/native-feedback";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { cn } from "@/lib/utils";
import {
  Brain,
  CheckCircle2,
  Loader2,
  Moon,
  NotebookPen,
  Sparkles,
  Target,
  Zap,
} from "lucide-react";

type RoutineWithStatus = { id: string; name: string; completed: boolean };
type MedWithStatus = {
  id: string;
  name: string;
  dosage: string | null;
  reminder_time: string | null;
  was_taken: boolean;
  was_skipped: boolean;
};

type Props = {
  initialEntry: Record<string, unknown> | null;
  routines: RoutineWithStatus[];
  meds: MedWithStatus[];
  cards: string[];
  checkInsCompleted: number;
  /** Recent entry dates (YYYY-MM-DD) for the gentle 7-day consistency line. */
  recentEntryDates: string[];
  emailOptIn: boolean;
  day7Snapshot: Day7Snapshot;
  /** Profile timezone so queued dates match the day loaded by TodayPage. */
  timeZone: string;
};

const HOURS_OPTIONS = [
  { label: "<4", h: 3.5 },
  { label: "5", h: 5 },
  { label: "6", h: 6 },
  { label: "7", h: 7 },
  { label: "8", h: 8 },
  { label: "9+", h: 9.5 },
];

const ENCOURAGEMENTS = [
  "Nice work showing up today.",
  "Every check-in builds your baseline.",
  "Small, steady tracking adds up.",
  "You're getting to know your patterns.",
  "Consistency is the whole game — well done.",
];

function num(v: unknown): number | null {
  return typeof v === "number" ? v : null;
}

/** A row of quick-select buttons. */
function QuickPick<T extends string | number>({
  options,
  value,
  onChange,
  ariaLabel,
}: {
  options: { label: string; value: T }[];
  value: T | null;
  onChange: (v: T) => void;
  ariaLabel: string;
}) {
  return (
    <div className="flex flex-wrap gap-2" role="group" aria-label={ariaLabel}>
      {options.map((o) => {
        const active = value === o.value;
        return (
          <button
            key={String(o.value)}
            type="button"
            aria-pressed={active}
            onClick={() => {
              hapticSelection();
              onChange(o.value);
            }}
            className={cn(
              "min-w-10 rounded-md border px-3 py-2 text-sm font-medium transition-colors",
              active ? "border-primary bg-primary text-primary-foreground" : "border-border hover:bg-muted/60",
            )}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

/** A Yes / No toggle pair. */
function YesNo({
  value,
  onChange,
}: {
  value: boolean | null;
  onChange: (v: boolean) => void;
}) {
  return (
    <div className="flex gap-2" role="group">
      {[
        { label: "Yes", v: true },
        { label: "No", v: false },
      ].map(({ label, v }) => {
        const active = value === v;
        return (
          <button
            key={label}
            type="button"
            aria-pressed={active}
            onClick={() => {
              hapticSelection();
              onChange(v);
            }}
            className={cn(
              "flex-1 rounded-md border px-4 py-2.5 text-sm font-medium transition-colors",
              active ? "border-primary bg-primary text-primary-foreground" : "border-border hover:bg-muted/60",
            )}
          >
            {label}
          </button>
        );
      })}
    </div>
  );
}

function Question({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="space-y-2">
      <p className="text-sm font-medium">{label}</p>
      {children}
    </div>
  );
}

export function GuidedCheckin({
  initialEntry,
  routines,
  meds,
  cards,
  checkInsCompleted,
  recentEntryDates,
  emailOptIn,
  day7Snapshot,
  timeZone,
}: Props) {
  const d = initialEntry;
  const has = (c: string) => cards.includes(c);

  // Sleep
  const [sleepHours, setSleepHours] = useState<number | null>(
    d?.sleep_minutes != null ? (d.sleep_minutes as number) / 60 : null,
  );
  const [sleepQuality, setSleepQuality] = useState<number | null>(num(d?.sleep_quality));
  // Mood
  const [moodLow, setMoodLow] = useState<boolean | null>(
    d?.mood_valence != null ? (d.mood_valence as number) < 0 : null,
  );
  const [moodValence, setMoodValence] = useState<number | null>(num(d?.mood_valence));
  const [anxietyHigh, setAnxietyHigh] = useState<boolean | null>(
    d?.anxiety != null ? (d.anxiety as number) >= 6 : null,
  );
  const [anxiety, setAnxiety] = useState<number | null>(num(d?.anxiety));
  // Focus
  const [focusGood, setFocusGood] = useState<boolean | null>(
    d?.focus != null ? (d.focus as number) >= 6 : null,
  );
  const [focus, setFocus] = useState<number | null>(num(d?.focus));
  const [productivity, setProductivity] = useState<number | null>(num(d?.productivity));
  // Migraine
  const [migraine, setMigraine] = useState<boolean | null>(
    d?.migraine != null ? (d.migraine as boolean) : null,
  );
  const [migraineAura, setMigraineAura] = useState<boolean | null>(
    d?.migraine_aura != null ? (d.migraine_aura as boolean) : null,
  );
  const [migraineIntensity, setMigraineIntensity] = useState<number | null>(num(d?.migraine_intensity));
  // Journal
  const [reflection, setReflection] = useState<string>((d?.notes as string) ?? "");

  const [isPending, startTransition] = useTransition();
  const [error, setError] = useState<string | null>(null);
  const [queuedOffline, setQueuedOffline] = useState(false);
  const [result, setResult] = useState<{ score: number; completed: number } | null>(null);
  const [payoffSnapshot, setPayoffSnapshot] = useState<Day7Snapshot>(day7Snapshot);

  // Native shell: success buzz when a check-in completes (online or queued).
  useEffect(() => {
    if (result) hapticSuccess();
  }, [result]);

  const encouragement = useMemo(
    () => ENCOURAGEMENTS[Math.floor(Math.random() * ENCOURAGEMENTS.length)],
    [],
  );

  const planBefore = getPlanProgress(checkInsCompleted);

  function handleComplete() {
    setError(null);

    const payload: EntryPayload = {
      // Sleep
      sleep_minutes: has("sleep") && sleepHours != null ? Math.round(sleepHours * 60) : num(d?.sleep_minutes),
      sleep_quality: has("sleep") ? sleepQuality : num(d?.sleep_quality),
      bed_time: (d?.bed_time as string) ?? null,
      wake_time: (d?.wake_time as string) ?? null,
      // Mood
      mood_valence: has("mood") ? moodValence : num(d?.mood_valence),
      anxiety: has("mood") ? anxiety : num(d?.anxiety),
      depression: num(d?.depression),
      mania: num(d?.mania),
      // Focus
      focus: has("focus") ? focus : num(d?.focus),
      productivity: has("focus") ? productivity : num(d?.productivity),
      // Migraine
      migraine: has("migraine") ? migraine === true : (d?.migraine as boolean) ?? false,
      migraine_intensity:
        has("migraine") && migraine ? migraineIntensity : num(d?.migraine_intensity),
      migraine_aura: has("migraine") && migraine ? migraineAura : ((d?.migraine_aura as boolean) ?? null),
      // Journal
      notes: has("journal") ? reflection.trim() || null : ((d?.notes as string) ?? null),
    };

    const entryDate = calendarDate(timeZone);
    const finishOffline = () => {
      try {
        enqueueCheckIn(payload, entryDate);
      } catch (err) {
        setError(
          err instanceof OfflineQueuePersistError
            ? "Could not save this check-in on this device. Your answers are still on screen — try again when storage is available."
            : "Could not save this check-in on this device.",
        );
        return;
      }
      setQueuedOffline(true);
      const localScore = calculateMindMapScore(payload, {
        routineLogged: false,
        medicationLogged: false,
        bodySymptomLogged: false,
        journalLogged: Boolean(payload.notes && payload.notes.trim().length > 0),
      });
      // Count this day toward baseline locally; server will confirm on sync.
      const completed = checkInsCompleted + (initialEntry ? 0 : 1);
      setPayoffSnapshot(
        foldTodayIntoDay7Snapshot(day7Snapshot, {
          alreadyIncluded: Boolean(initialEntry),
          sleepHours,
          sleepQuality,
        }),
      );
      setResult({ score: localScore, completed });
    };

    if (typeof navigator !== "undefined" && !navigator.onLine) {
      finishOffline();
      return;
    }

    startTransition(async () => {
      try {
        // Online path: let the server resolve "today" from the profile timezone.
        const res = await saveCheckIn(payload);
        if (res?.error) {
          if (isOfflineOrNetworkFailure(res.error)) {
            finishOffline();
            return;
          }
          setError(res.error);
          return;
        }
        const completed = checkInsCompleted + (res?.created ? 1 : 0);
        setQueuedOffline(false);
        try {
          setPayoffSnapshot(await getWeekSleepSnapshot());
        } catch {
          setPayoffSnapshot(
            foldTodayIntoDay7Snapshot(day7Snapshot, {
              alreadyIncluded: Boolean(initialEntry),
              sleepHours,
              sleepQuality,
            }),
          );
        }
        setResult({ score: res!.score!, completed });
      } catch (err) {
        if (isOfflineOrNetworkFailure(err)) {
          finishOffline();
          return;
        }
        setError(err instanceof Error ? err.message : "Could not save check-in");
      }
    });
  }

  // ---- Completion screen ----
  if (result) {
    const progress = getPlanProgress(result.completed);
    const path = getMilestonePathState(result.completed);
    const today = calendarDate(timeZone);
    const datesForConsistency = Array.from(
      new Set([...recentEntryDates, today]),
    );
    const consistency = computeConsistency(datesForConsistency, today);
    const cardNames = cards.map(checkInCardLabel);
    const justReached = path.justReached;
    const reachedContent =
      justReached != null
        ? milestoneContent(
            justReached,
            justReached === 7 ? payoffSnapshot : null,
          )
        : null;

    return (
      <Card data-testid="checkin-complete">
        <CardHeader className="text-center">
          <div className="mb-3 flex justify-center">
            <div className="rounded-full bg-primary/10 p-3">
              <CheckCircle2 className="h-8 w-8 text-primary" />
            </div>
          </div>
          <CardTitle className="text-2xl">Check-in complete</CardTitle>
          <CardDescription>{encouragement}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          {queuedOffline && (
            <p
              className="rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-center text-sm text-muted-foreground"
              role="status"
            >
              Saved on this device — we&apos;ll sync automatically when you&apos;re back online.
            </p>
          )}

          {/* Instant payoff: milestone if reached, else cards + 7-day line.
              Offline: milestone text only. */}
          <div
            className="space-y-2 rounded-md border border-primary/20 bg-primary/5 px-3 py-3 text-center"
            data-testid="checkin-payoff"
          >
            {queuedOffline ? (
              reachedContent ? (
                <>
                  <p className="text-sm font-medium">{reachedContent.title}</p>
                  <p className="text-xs text-muted-foreground">{reachedContent.body}</p>
                </>
              ) : (
                <p className="text-sm text-muted-foreground">
                  Check-in saved on this device.
                </p>
              )
            ) : reachedContent ? (
              <>
                <p className="text-sm font-medium">{reachedContent.title}</p>
                <p className="text-xs text-muted-foreground">{reachedContent.body}</p>
              </>
            ) : (
              <>
                <p className="text-sm font-medium">
                  Today: {cardNames.join(", ") || "Check-in"}
                </p>
                <p className="text-xs text-muted-foreground">
                  {consistency.countLine}
                </p>
              </>
            )}
          </div>

          {!queuedOffline && (
            <MilestonePath
              checkInsCompleted={result.completed}
              day7Snapshot={payoffSnapshot}
              showEmailOptIn={result.completed === 1}
              emailOptIn={emailOptIn}
              compact
            />
          )}

          <div className="text-center">
            <p className="text-2xl font-semibold text-muted-foreground">
              {result.score}
            </p>
            <p className="text-xs text-muted-foreground">MindMap Score</p>
          </div>

          {!progress.isBaselineUnlocked && (
            <div className="space-y-2">
              <Progress
                value={(result.completed / BASELINE_DAYS) * 100}
                className="h-1.5"
                aria-label={`Baseline progress: ${result.completed} of ${BASELINE_DAYS}`}
              />
              <p className="text-center text-sm text-muted-foreground">
                {progress.baselineRemaining} more{" "}
                {progress.baselineRemaining === 1 ? "day" : "days"} to unlock your Baseline Report.
              </p>
            </div>
          )}
          {progress.isBaselineUnlocked && justReached === 10 && (
            <p className="text-center text-sm font-medium text-primary">
              Your Baseline Report is ready.
            </p>
          )}
          <MedicalDisclaimer variant="compact" className="text-center" />
          <div className="flex gap-3">
            <Button variant="outline" className="flex-1" onClick={() => setResult(null)}>
              Edit check-in
            </Button>
            <Button className="flex-1" asChild>
              <Link href="/home">Go home</Link>
            </Button>
          </div>
          {progress.isBaselineUnlocked && (
            <Button variant="secondary" className="w-full" asChild>
              <Link href="/baseline">Open Baseline Report</Link>
            </Button>
          )}
        </CardContent>
      </Card>
    );
  }

  // ---- Guided form ----
  return (
    <div className="space-y-5">
      {/* Day N / 10 baseline progress — visible while checking in */}
      {!planBefore.isBaselineUnlocked && (
        <div className="rounded-lg border border-primary/20 bg-primary/5 px-4 py-3">
          <div className="mb-1.5 flex items-center justify-between gap-2 text-sm">
            <span className="font-medium text-foreground">
              {planBefore.checkInsCompleted === 0
                ? "Day 1 of 10 · start your baseline"
                : `Day ${planBefore.checkInsCompleted} of ${BASELINE_DAYS} · baseline`}
            </span>
            <span className="text-xs text-muted-foreground">
              {planBefore.checkInsCompleted === 0
                ? "Under ~90 seconds"
                : `${planBefore.baselineRemaining} left`}
            </span>
          </div>
          <Progress
            value={(planBefore.checkInsCompleted / BASELINE_DAYS) * 100}
            className="h-1.5"
            aria-label={`Baseline progress: ${planBefore.checkInsCompleted} of ${BASELINE_DAYS}`}
          />
        </div>
      )}

      {has("sleep") && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-lg">
              <Moon className="h-5 w-5 text-primary" /> Sleep
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <Question label="Hours of sleep?">
              <QuickPick
                ariaLabel="Hours of sleep"
                options={HOURS_OPTIONS.map((o) => ({ label: o.label, value: o.h }))}
                value={sleepHours}
                onChange={setSleepHours}
              />
            </Question>
            <Question label="Sleep quality?">
              <QuickPick
                ariaLabel="Sleep quality"
                options={[1, 2, 3, 4, 5].map((n) => ({ label: String(n), value: n }))}
                value={sleepQuality}
                onChange={setSleepQuality}
              />
            </Question>
          </CardContent>
        </Card>
      )}

      {has("mood") && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-lg">
              <Brain className="h-5 w-5 text-primary" /> Mood
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <Question label="Anxiety high today?">
              <YesNo value={anxietyHigh} onChange={(v) => { setAnxietyHigh(v); setAnxiety(v ? 7 : 2); }} />
              {anxietyHigh !== null && (
                <div className="pt-1">
                  <p className="mb-1 text-xs text-muted-foreground">Optional: rate it (0–10)</p>
                  <QuickPick
                    ariaLabel="Anxiety level"
                    options={Array.from({ length: 11 }, (_, i) => ({ label: String(i), value: i }))}
                    value={anxiety}
                    onChange={setAnxiety}
                  />
                </div>
              )}
            </Question>
            <Question label="Mood low today?">
              <YesNo value={moodLow} onChange={(v) => { setMoodLow(v); setMoodValence(v ? -2 : 1); }} />
              {moodLow !== null && (
                <div className="pt-1">
                  <p className="mb-1 text-xs text-muted-foreground">Optional: where's your mood? (−3 low → +3 high)</p>
                  <QuickPick
                    ariaLabel="Mood level"
                    options={[-3, -2, -1, 0, 1, 2, 3].map((n) => ({ label: n > 0 ? `+${n}` : String(n), value: n }))}
                    value={moodValence}
                    onChange={setMoodValence}
                  />
                </div>
              )}
            </Question>
          </CardContent>
        </Card>
      )}

      {has("focus") && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-lg">
              <Target className="h-5 w-5 text-primary" /> Focus
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <Question label="Focus good today?">
              <YesNo value={focusGood} onChange={(v) => { setFocusGood(v); setFocus(v ? 7 : 3); }} />
              {focusGood !== null && (
                <div className="pt-1">
                  <p className="mb-1 text-xs text-muted-foreground">Optional: rate it (0–10)</p>
                  <QuickPick
                    ariaLabel="Focus level"
                    options={Array.from({ length: 11 }, (_, i) => ({ label: String(i), value: i }))}
                    value={focus}
                    onChange={setFocus}
                  />
                </div>
              )}
            </Question>
            <Question label="Productivity today?">
              <QuickPick
                ariaLabel="Productivity"
                options={[0, 25, 50, 75, 100].map((n) => ({ label: `${n}%`, value: n }))}
                value={productivity}
                onChange={setProductivity}
              />
            </Question>
          </CardContent>
        </Card>
      )}

      {has("migraine") && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-lg">
              <Zap className="h-5 w-5 text-primary" /> Migraine / symptoms
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <Question label="Migraine today?">
              <YesNo value={migraine} onChange={setMigraine} />
            </Question>
            {migraine && (
              <>
                <Question label="Aura?">
                  <YesNo value={migraineAura} onChange={setMigraineAura} />
                </Question>
                <Question label="Intensity? (0–10)">
                  <QuickPick
                    ariaLabel="Migraine intensity"
                    options={Array.from({ length: 11 }, (_, i) => ({ label: String(i), value: i }))}
                    value={migraineIntensity}
                    onChange={setMigraineIntensity}
                  />
                </Question>
              </>
            )}
          </CardContent>
        </Card>
      )}

      {has("medication") && meds.length > 0 && (
        <MedChecklist meds={meds} timeZone={timeZone} />
      )}
      {has("routines") && routines.length > 0 && <RoutineChecklist routines={routines} />}

      {has("journal") && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-lg">
              <NotebookPen className="h-5 w-5 text-primary" /> Reflection
            </CardTitle>
            <CardDescription>Optional — a quick note to yourself.</CardDescription>
          </CardHeader>
          <CardContent>
            <Textarea
              placeholder="Anything on your mind — triggers, wins, observations…"
              value={reflection}
              onChange={(e) => setReflection(e.target.value)}
              rows={3}
            />
          </CardContent>
        </Card>
      )}

      <div className="sticky bottom-[calc(6.75rem+env(safe-area-inset-bottom,0px))] z-20 md:bottom-4">
        <Button
          data-testid="complete-checkin"
          onClick={handleComplete}
          disabled={isPending}
          size="lg"
          className="w-full shadow-lg"
        >
          {isPending ? <Loader2 className="animate-spin" /> : <Sparkles />}
          {isPending ? "Saving…" : "Complete check-in"}
        </Button>
        {error && <p className="mt-2 text-center text-sm text-destructive">{error}</p>}
      </div>

      <MedicalDisclaimer variant="compact" className="text-center" />
    </div>
  );
}
