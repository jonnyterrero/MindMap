"use client";

import { useState, useTransition } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { MedicalDisclaimer } from "@/components/medical-disclaimer";
import {
  AlertTriangle,
  CalendarCheck,
  FileText,
  Minus,
  Quote,
  ThumbsDown,
  ThumbsUp,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import { buildSummaryViewModel } from "./clinician-summary-model";
import {
  personalPatternItemKey,
  shiftItemKey,
  type ClinicianSummaryRow,
  type SummaryCrisis,
  type SummaryPersonalPattern,
  type SummaryShift,
} from "./summary-types";

function DirectionIcon({ direction }: { direction: string }) {
  if (direction === "rising") return <TrendingUp className="h-4 w-4 text-amber-500" />;
  if (direction === "falling") return <TrendingDown className="h-4 w-4 text-amber-500" />;
  return <Minus className="h-4 w-4 text-muted-foreground" />;
}

function CrisisBanner({ crisis }: { crisis: SummaryCrisis }) {
  return (
    <div className="rounded-lg border border-destructive/50 bg-destructive/5 p-4">
      <div className="flex items-center gap-2 font-medium text-destructive">
        <AlertTriangle className="h-5 w-5" /> {crisis.title}
      </div>
      <p className="mt-1 text-sm text-muted-foreground">{crisis.body}</p>
      <ul className="mt-2 space-y-1 text-sm">
        {crisis.resources.map((r) => (
          <li key={r.label}>
            {r.href ? (
              <a href={r.href} className="font-medium underline">
                {r.label}
              </a>
            ) : (
              <span className="font-medium">{r.label}</span>
            )}
            <span className="text-muted-foreground"> — {r.detail}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function ItemFeedback({
  itemKey,
  initialVote,
  onFeedback,
}: {
  itemKey: string;
  initialVote: boolean | null;
  onFeedback: (itemKey: string, helpful: boolean) => void | Promise<void>;
}) {
  const [vote, setVote] = useState<boolean | null>(initialVote);
  const [, startVote] = useTransition();

  function handleVote(helpful: boolean) {
    setVote(helpful);
    startVote(async () => {
      await onFeedback(itemKey, helpful);
    });
  }

  return (
    <div className="mt-2 flex items-center justify-end gap-1.5 border-t pt-2">
      <span className="mr-1 text-xs text-muted-foreground">
        {vote === null ? "Was this useful?" : "Thanks for the feedback"}
      </span>
      <Button
        variant={vote === true ? "secondary" : "ghost"}
        size="icon"
        className="h-7 w-7"
        aria-label="Mark helpful"
        aria-pressed={vote === true}
        onClick={() => handleVote(true)}
      >
        <ThumbsUp className="h-3.5 w-3.5" />
      </Button>
      <Button
        variant={vote === false ? "secondary" : "ghost"}
        size="icon"
        className="h-7 w-7"
        aria-label="Mark not helpful"
        aria-pressed={vote === false}
        onClick={() => handleVote(false)}
      >
        <ThumbsDown className="h-3.5 w-3.5" />
      </Button>
    </div>
  );
}

function BaselineCountdown({
  loggedDays,
  recommended,
  daysRemaining,
}: {
  loggedDays: number;
  recommended: number;
  daysRemaining: number;
}) {
  return (
    <div
      className="rounded-lg border border-dashed p-4 text-sm"
      data-testid="baseline-countdown"
    >
      <p className="font-medium">
        Day {Math.min(loggedDays, recommended)} of {recommended} — building your baseline
      </p>
      <p className="mt-1 text-muted-foreground">
        Personal patterns and recent shifts appear after about {recommended} logged days
        {daysRemaining > 0
          ? ` (${daysRemaining} more day${daysRemaining === 1 ? "" : "s"} to go)`
          : ""}
        . Keep check-ins short and consistent — this is not a diagnosis.
      </p>
    </div>
  );
}

function PersonalPatternsSection({
  patterns,
  feedback,
  showCountdown,
  crisis,
  ready,
  onFeedback,
}: {
  patterns: SummaryPersonalPattern[];
  feedback: Record<string, boolean>;
  showCountdown: boolean;
  crisis: boolean;
  ready: boolean;
  onFeedback: (itemKey: string, helpful: boolean) => void | Promise<void>;
}) {
  if (crisis) {
    return (
      <section data-testid="personal-patterns-section">
        <h3 className="mb-2 text-sm font-semibold">Personal patterns</h3>
        <p className="text-sm text-muted-foreground">
          Pattern details are paused while support resources are shown above.
        </p>
      </section>
    );
  }
  if (showCountdown) {
    return null;
  }
  if (!ready || patterns.length === 0) {
    return (
      <section data-testid="personal-patterns-section">
        <h3 className="mb-2 text-sm font-semibold">Personal patterns</h3>
        <p className="text-sm text-muted-foreground">
          No personal associations to show right now. When enough paired days line up,
          up to three neutral patterns from your own check-ins can appear here.
        </p>
      </section>
    );
  }
  return (
    <section data-testid="personal-patterns-section">
      <h3 className="mb-2 text-sm font-semibold">Personal patterns</h3>
      <ul className="space-y-2 text-sm">
        {patterns.map((d) => {
          const key = personalPatternItemKey(d);
          return (
            <li key={key} className="rounded-lg border p-3" data-testid="personal-pattern-item">
              <p>{d.statement}</p>
              <p className="mt-1 text-xs text-muted-foreground">
                Evidence across {d.n} paired day{d.n === 1 ? "" : "s"}
                {d.lag > 0 ? ` · lag ${d.lag} day${d.lag === 1 ? "" : "s"}` : ""}
              </p>
              {d.evidence_citations.length > 0 && (
                <p className="mt-1 flex items-start gap-1 text-xs text-muted-foreground">
                  <Quote className="mt-0.5 h-3 w-3 shrink-0" />
                  {d.evidence_citations.join("; ")}
                </p>
              )}
              <ItemFeedback
                itemKey={key}
                initialVote={feedback[key] ?? null}
                onFeedback={onFeedback}
              />
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function ShiftsSection({
  shifts,
  feedback,
  showCountdown,
  crisis,
  ready,
  onFeedback,
}: {
  shifts: SummaryShift[];
  feedback: Record<string, boolean>;
  showCountdown: boolean;
  crisis: boolean;
  ready: boolean;
  onFeedback: (itemKey: string, helpful: boolean) => void | Promise<void>;
}) {
  if (crisis) {
    return (
      <section data-testid="shifts-section">
        <h3 className="mb-2 text-sm font-semibold">Recent shifts</h3>
        <p className="text-sm text-muted-foreground">
          Shift notes are paused while support resources are shown above.
        </p>
      </section>
    );
  }
  if (showCountdown) {
    return null;
  }
  if (!ready || shifts.length === 0) {
    return (
      <section data-testid="shifts-section">
        <h3 className="mb-2 text-sm font-semibold">Recent shifts</h3>
        <p className="text-sm text-muted-foreground">
          No calm shift notes right now. After your baseline, up to two gentle comparisons
          of recent days versus earlier ones can appear here — never an alarm.
        </p>
      </section>
    );
  }
  return (
    <section data-testid="shifts-section">
      <h3 className="mb-2 text-sm font-semibold">Recent shifts</h3>
      <ul className="space-y-2 text-sm">
        {shifts.map((s) => {
          const key = shiftItemKey(s);
          return (
            <li key={key} className="rounded-lg border p-3" data-testid="shift-item">
              <p>{s.statement}</p>
              <ItemFeedback
                itemKey={key}
                initialVote={feedback[key] ?? null}
                onFeedback={onFeedback}
              />
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/**
 * Presentational clinician summary (no server actions).
 * Branching decisions come from {@link buildSummaryViewModel} so the synthetic
 * fixture test stays in lockstep with this UI.
 */
export function ClinicianSummaryView({
  summary,
  initialFeedback = {},
  onItemFeedback,
}: {
  summary: ClinicianSummaryRow | null;
  initialFeedback?: Record<string, boolean>;
  onItemFeedback: (itemKey: string, helpful: boolean) => void | Promise<void>;
}) {
  const vm = buildSummaryViewModel(summary);

  if (vm.empty || !summary) {
    return (
      <Card data-testid="clinician-summary">
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-lg">
            <FileText className="h-5 w-5 text-primary" /> Patterns &amp; Clinician Summary
          </CardTitle>
          <CardDescription>A shareable, evidence-based summary of your own data. Not a diagnosis.</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
            Your summary will appear here once the daily analysis has run on a few days of check-ins.
          </div>
        </CardContent>
      </Card>
    );
  }

  const p = summary.payload;

  return (
    <Card data-testid="clinician-summary">
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2 text-lg">
          <FileText className="h-5 w-5 text-primary" /> Patterns &amp; Clinician Summary
        </CardTitle>
        <CardDescription>
          {vm.dateRangeLabel}
          A shareable summary of your own data. Not a diagnosis.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {p.crisis && <CrisisBanner crisis={p.crisis} />}

        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <CalendarCheck className="h-4 w-4" />
          {vm.loggedDays} days logged · {vm.adherencePct}% adherence ·
          longest streak {vm.longestStreak}
        </div>

        {vm.showThinAbstain ? (
          <div className="rounded-lg border border-dashed p-6 text-center">
            <p className="text-sm font-medium">Not enough data yet to surface reliable patterns.</p>
            <p className="mt-1 text-sm text-muted-foreground">
              Keep logging — about {vm.daysRemaining} more day
              {vm.daysRemaining === 1 ? "" : "s"} (target {vm.recommended}).
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            {vm.showCountdown && (
              <BaselineCountdown
                loggedDays={vm.loggedDays}
                recommended={vm.recommended}
                daysRemaining={vm.daysRemaining}
              />
            )}

            {vm.trajectories.length > 0 && (
              <section>
                <h3 className="mb-2 text-sm font-semibold">Trajectories</h3>
                <ul className="space-y-1 text-sm">
                  {vm.trajectories.map((t) => (
                    <li key={t.metric} className="flex items-center gap-2">
                      <DirectionIcon direction={t.direction} />
                      <span>{t.statement}</span>
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {vm.detectedPatterns.length > 0 && (
              <section>
                <h3 className="mb-2 text-sm font-semibold">Detected patterns</h3>
                <ul className="space-y-2 text-sm">
                  {vm.detectedPatterns.map((d, i) => (
                    <li key={i} className="rounded-lg border p-3">
                      <p>{d.statement}</p>
                      {d.citations.length > 0 && (
                        <p className="mt-1 flex items-start gap-1 text-xs text-muted-foreground">
                          <Quote className="mt-0.5 h-3 w-3 shrink-0" />
                          {d.citations.join("; ")}
                        </p>
                      )}
                    </li>
                  ))}
                </ul>
              </section>
            )}

            <PersonalPatternsSection
              patterns={vm.patterns}
              feedback={initialFeedback}
              showCountdown={vm.showCountdown}
              crisis={vm.crisis}
              ready={vm.ready}
              onFeedback={onItemFeedback}
            />

            <ShiftsSection
              shifts={vm.shifts}
              feedback={initialFeedback}
              showCountdown={vm.showCountdown}
              crisis={vm.crisis}
              ready={vm.ready}
              onFeedback={onItemFeedback}
            />

            {vm.watchItems.length > 0 && (
              <section>
                <h3 className="mb-2 text-sm font-semibold">Worth watching</h3>
                <ul className="space-y-1 text-sm">
                  {vm.watchItems.map((w, i) => (
                    <li key={i}>{w.statement}</li>
                  ))}
                </ul>
              </section>
            )}

            {(p.instruments.phq9 || p.instruments.gad7) && (
              <section>
                <h3 className="mb-2 text-sm font-semibold">Screening (not a diagnosis)</h3>
                <ul className="space-y-1 text-sm">
                  {p.instruments.phq9 && (
                    <li>PHQ-9: {p.instruments.phq9.total} ({p.instruments.phq9.severity})</li>
                  )}
                  {p.instruments.gad7 && (
                    <li>GAD-7: {p.instruments.gad7.total} ({p.instruments.gad7.severity})</li>
                  )}
                </ul>
              </section>
            )}
          </div>
        )}

        <MedicalDisclaimer variant="compact" />
      </CardContent>
    </Card>
  );
}
