import Link from "next/link";
import { getHomeData } from "./actions";
import { getTodayWeather } from "@/app/(app)/settings/actions";
import { BASELINE_DAYS, getPlanProgress } from "@/lib/guided-plan";
import { MilestonePath } from "@/components/retention/milestone-path";
import { WelcomeBackCard } from "@/components/retention/welcome-back-card";
import { SmartReminderSuggestionCard } from "@/components/retention/smart-reminder-suggestion";
import { RetentionDayTracker } from "@/components/retention/retention-day-tracker";
import { AirQualityCard } from "@/components/air-quality-card";
import { MedicalDisclaimer } from "@/components/medical-disclaimer";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  ArrowRight,
  BarChart3,
  BookOpen,
  CalendarDays,
  CheckCircle2,
  Lightbulb,
  ListChecks,
  Pill,
  Settings,
  Sparkles,
} from "lucide-react";

const SECONDARY_LINKS = [
  { href: "/dashboard", label: "Dashboard", icon: BarChart3 },
  { href: "/recap", label: "Recap", icon: CalendarDays },
  { href: "/journal", label: "Journal", icon: BookOpen },
  { href: "/medications", label: "Meds", icon: Pill },
  { href: "/routines", label: "Routines", icon: ListChecks },
  { href: "/insights", label: "Insights", icon: Lightbulb },
  { href: "/settings", label: "Settings", icon: Settings },
];

export default async function HomePage() {
  const [
    {
      todayScore,
      todayDone,
      today,
      checkInsCompleted,
      consistency,
      day7Snapshot,
      emailOptIn,
      latestInsight,
      welcomeBack,
      daysSinceFirst,
      smartReminder,
      showSmartReminderOnHome,
    },
    weather,
  ] = await Promise.all([getHomeData(), getTodayWeather()]);
  const plan = getPlanProgress(checkInsCompleted);
  const phaseLength = plan.phaseRange[1] - plan.phaseRange[0] + 1;

  return (
    <div className="space-y-5">
      <RetentionDayTracker todayDone={todayDone} daysSinceFirst={daysSinceFirst} />

      <WelcomeBackCard welcome={welcomeBack} today={today} />

      {/* 1. Today's check-in — the one thing to do */}
      <Card className="border-primary/30" data-testid="home-checkin-card">
        <CardHeader>
          <CardTitle
            className="flex items-center gap-2 text-lg"
            data-testid={todayDone ? "home-checkin-done" : "home-checkin-pending"}
          >
            {todayDone ? (
              <CheckCircle2 className="h-5 w-5 text-primary" />
            ) : (
              <Sparkles className="h-5 w-5 text-primary" />
            )}
            {todayDone ? "Today's check-in is done" : "Today's check-in"}
          </CardTitle>
          <CardDescription>
            {todayDone
              ? "You can update it any time before the day ends."
              : "A guided check-in takes under 90 seconds."}
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Button asChild size="lg" className="w-full">
            <Link href="/today">
              {todayDone ? "Update check-in" : "Start check-in"}
              <ArrowRight />
            </Link>
          </Button>
        </CardContent>
      </Card>

      {/* 2 + 3. Plan progress and MindMap Score side by side */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <Card>
          <CardHeader className="pb-3">
            <CardDescription>
              {plan.isBaselineUnlocked ? plan.phaseLabel : "10-day baseline"}
            </CardDescription>
            <CardTitle className="text-lg">
              {plan.checkInsCompleted === 0
                ? "Ready for Day 1"
                : plan.isBaselineUnlocked
                  ? `Day ${plan.displayDay} of ${plan.phaseTotalDays}`
                  : `Day ${plan.checkInsCompleted} of ${BASELINE_DAYS}`}
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            <Progress
              value={
                plan.isBaselineUnlocked
                  ? (plan.daysIntoPhase / phaseLength) * 100
                  : (plan.checkInsCompleted / BASELINE_DAYS) * 100
              }
              className="h-1.5"
              aria-label={
                plan.isBaselineUnlocked
                  ? `Plan progress day ${plan.displayDay}`
                  : `Baseline progress: ${plan.checkInsCompleted} of ${BASELINE_DAYS}`
              }
            />
            {plan.isBaselineUnlocked ? (
              <Link href="/baseline" className="inline-flex items-center gap-1 text-sm font-medium text-primary">
                View Baseline Report <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            ) : plan.checkInsCompleted === 0 ? (
              <p className="text-xs text-muted-foreground">
                Complete today&apos;s check-in to start your {BASELINE_DAYS}-day baseline.
              </p>
            ) : (
              <p className="text-xs text-muted-foreground">
                {plan.baselineRemaining} more {plan.baselineRemaining === 1 ? "day" : "days"} to unlock your Baseline Report.
              </p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardDescription>MindMap Score</CardDescription>
            <CardTitle className="text-lg">
              {todayScore != null ? `${todayScore} today` : "Not yet today"}
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-1">
            <p className="text-sm text-foreground" data-testid="home-consistency-count">
              {consistency.countLine}
            </p>
            <p className="text-xs text-muted-foreground" data-testid="home-consistency-status">
              {consistency.statusLine}
            </p>
            <Link
              href="/recap"
              className="inline-flex items-center gap-1 text-sm font-medium text-primary"
              data-testid="home-recap-link"
            >
              Weekly rhythm recap <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </CardContent>
        </Card>
      </div>

      {showSmartReminderOnHome && smartReminder && (
        <SmartReminderSuggestionCard suggestion={smartReminder} variant="home" />
      )}

      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-base">Your path</CardTitle>
          <CardDescription>Day 1 · 3 · 7 · 10 baseline milestones</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <MilestonePath
            checkInsCompleted={checkInsCompleted}
            day7Snapshot={day7Snapshot}
            showEmailOptIn
            emailOptIn={emailOptIn}
          />
          {plan.isBaselineUnlocked && (
            <Link
              href="/reports"
              className="inline-flex items-center gap-1 text-sm font-medium text-primary"
              data-testid="home-reports-link"
            >
              View your reports <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          )}
        </CardContent>
      </Card>

      <AirQualityCard weather={weather} />

      {/* 4. One insight card — cautious, non-diagnostic */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <Lightbulb className="h-4 w-4 text-primary" /> What MindMap noticed
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          {latestInsight && (latestInsight.summary || latestInsight.recommendation) ? (
            <p className="text-sm">
              {latestInsight.summary || latestInsight.recommendation}
            </p>
          ) : (
            <p className="text-sm text-muted-foreground">
              {plan.isBaselineUnlocked
                ? "Keep checking in — fresh patterns appear as you log more days."
                : "Patterns appear once you've built a 10-day baseline. Keep going!"}
            </p>
          )}
          <MedicalDisclaimer variant="compact" />
        </CardContent>
      </Card>

      {/* Secondary — accessible, not primary */}
      <div className="grid grid-cols-3 gap-2">
        {SECONDARY_LINKS.map(({ href, label, icon: Icon }) => (
          <Link
            key={href}
            href={href}
            className="flex flex-col items-center gap-1 rounded-lg border border-border p-3 text-xs text-muted-foreground transition-colors hover:bg-muted/60"
          >
            <Icon className="h-4 w-4" />
            {label}
          </Link>
        ))}
      </div>
    </div>
  );
}
