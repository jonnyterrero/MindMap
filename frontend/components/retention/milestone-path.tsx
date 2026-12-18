import Link from "next/link";
import {
  getMilestonePathState,
  milestoneContent,
  upcomingMilestoneContent,
  type Day7Snapshot,
} from "@/lib/retention/milestones";
import { cn } from "@/lib/utils";
import { ArrowRight, Check } from "lucide-react";
import { EmailOptInPrompt } from "./email-opt-in-prompt";

type Props = {
  checkInsCompleted: number;
  /** Optional Day-7 sleep snapshot from the user's own logs. */
  day7Snapshot?: Day7Snapshot | null;
  /** Show Day-1 email opt-in when day 1 is current / just reached. */
  showEmailOptIn?: boolean;
  emailOptIn?: boolean;
  /** Compact variant for post-check-in payoff. */
  compact?: boolean;
  className?: string;
};

export function MilestonePath({
  checkInsCompleted,
  day7Snapshot = null,
  showEmailOptIn = false,
  emailOptIn = false,
  compact = false,
  className,
}: Props) {
  const state = getMilestonePathState(checkInsCompleted);
  const focus =
    state.justReached != null
      ? milestoneContent(
          state.justReached,
          state.justReached === 7 ? day7Snapshot : null,
        )
      : state.nextMilestone != null
        ? upcomingMilestoneContent(state.nextMilestone)
        : null;

  const baselineSteps = state.steps.filter((s) => s.kind === "baseline");
  const postSteps = state.steps.filter((s) => s.kind === "post_baseline");

  return (
    <div
      className={cn("space-y-3", className)}
      data-testid="milestone-path"
    >
      {!compact && (
        <div className="flex items-center justify-between gap-2">
          <p className="text-sm font-medium text-foreground">
            Baseline path
          </p>
          <p className="text-xs text-muted-foreground">
            {state.nextMilestoneLabel}
          </p>
        </div>
      )}

      <ol
        className="flex items-center gap-1"
        aria-label="Baseline milestones Day 1, 3, 7, 10"
      >
        {baselineSteps.map((step, i) => (
          <li key={step.day} className="flex flex-1 items-center gap-1">
            <div
              className={cn(
                "flex h-8 w-full flex-col items-center justify-center rounded-md border text-[10px] font-medium sm:text-xs",
                step.reached
                  ? "border-primary/40 bg-primary/10 text-primary"
                  : step.current
                    ? "border-primary bg-primary/5 text-foreground"
                    : "border-border text-muted-foreground",
              )}
              aria-current={step.current ? "step" : undefined}
            >
              <span className="flex items-center gap-0.5">
                {step.reached && <Check className="h-3 w-3" aria-hidden />}
                {step.pathLabel}
              </span>
            </div>
            {i < baselineSteps.length - 1 && (
              <span
                className="hidden h-px w-2 shrink-0 bg-border sm:block"
                aria-hidden
              />
            )}
          </li>
        ))}
      </ol>

      {state.baselineUnlocked && (
        <div className="flex flex-wrap gap-1.5">
          {postSteps.map((step) => (
            <span
              key={step.day}
              className={cn(
                "rounded-md border px-2 py-0.5 text-[10px] font-medium",
                step.reached
                  ? "border-primary/30 bg-primary/5 text-primary"
                  : step.current
                    ? "border-primary/50 text-foreground"
                    : "border-border text-muted-foreground",
              )}
            >
              {step.pathLabel}
            </span>
          ))}
        </div>
      )}

      {focus && (
        <div className="space-y-2 rounded-md border border-border/80 bg-muted/30 px-3 py-2.5">
          <p className="text-sm font-medium">{focus.title}</p>
          <p className="text-xs text-muted-foreground">{focus.body}</p>
          {focus.day === 10 && state.baselineUnlocked && (
            <Link
              href="/baseline"
              className="inline-flex items-center gap-1 text-sm font-medium text-primary"
            >
              Open Baseline Report <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          )}
          {showEmailOptIn &&
            focus.day === 1 &&
            checkInsCompleted >= 1 &&
            !emailOptIn && (
              <EmailOptInPrompt />
            )}
        </div>
      )}
    </div>
  );
}
