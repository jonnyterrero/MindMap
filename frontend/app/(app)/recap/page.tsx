import Link from "next/link";
import { getRecapData } from "./actions";
import { RecapViewedTracker } from "@/components/retention/recap-viewed-tracker";
import { MedicalDisclaimer } from "@/components/medical-disclaimer";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { ArrowLeft, Check, Sparkles } from "lucide-react";

export default async function RecapPage() {
  const data = await getRecapData();
  const { consistency, plan, phase, intentionPrompt } = data;

  return (
    <div className="space-y-5">
      <RecapViewedTracker />

      <div className="space-y-1">
        <Link
          href="/home"
          className="inline-flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Home
        </Link>
        <h1 className="text-2xl font-bold tracking-tight">Weekly rhythm</h1>
        <p className="text-sm text-muted-foreground">
          A calm look at your week — no scores, no judgment.
        </p>
      </div>

      <Card data-testid="recap-consistency-card">
        <CardHeader className="pb-3">
          <CardDescription>Last 7 days</CardDescription>
          <CardTitle className="text-lg" data-testid="recap-count-line">
            {consistency.countLine}
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-2">
          <p
            className="text-sm text-muted-foreground"
            data-testid="recap-status-line"
          >
            {consistency.statusLine}
          </p>
          {consistency.graceUsed && (
            <p className="text-xs text-muted-foreground" data-testid="recap-grace">
              One flexible weekday this week — weekends stay buffer days.
            </p>
          )}
          {!consistency.graceUsed && consistency.gentleRunActive && (
            <p className="text-xs text-muted-foreground" data-testid="recap-grace">
              Weekend gaps never use your flexible day.
            </p>
          )}
        </CardContent>
      </Card>

      <Card data-testid="recap-phase-card">
        <CardHeader className="pb-3">
          <CardDescription>{plan.phaseLabel}</CardDescription>
          <CardTitle className="text-lg">
            {plan.checkInsCompleted === 0
              ? "Ready for Day 1"
              : `Day ${plan.displayDay} of ${plan.totalPlanDays}`}
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm text-muted-foreground" data-testid="recap-phase-line">
            {phase.progressLine}
          </p>
          <ol
            className="flex flex-wrap gap-2"
            aria-label="Phase milestones Day 14, 21, 30"
            data-testid="recap-phase-milestones"
          >
            {phase.milestones.map((step) => (
              <li key={step.day}>
                <span
                  className={cn(
                    "inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs font-medium",
                    step.reached
                      ? "border-primary/40 bg-primary/10 text-primary"
                      : step.current
                        ? "border-primary bg-primary/5 text-foreground"
                        : "border-border text-muted-foreground",
                  )}
                >
                  {step.reached && <Check className="h-3 w-3" aria-hidden />}
                  {step.label}
                </span>
              </li>
            ))}
          </ol>
        </CardContent>
      </Card>

      <Card data-testid="recap-intention-card">
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <Sparkles className="h-4 w-4 text-primary" />
            Next week
          </CardTitle>
          <CardDescription>{intentionPrompt}</CardDescription>
        </CardHeader>
        <CardContent>
          <p className="text-xs text-muted-foreground">
            No need to write anything here — a quiet intention is enough if you want one.
          </p>
        </CardContent>
      </Card>

      <Button asChild className="w-full" size="lg">
        <Link href="/today">Continue to check-in</Link>
      </Button>

      <MedicalDisclaimer variant="compact" />
    </div>
  );
}
