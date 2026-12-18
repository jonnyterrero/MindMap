"use client";

import { useState } from "react";
import { ArrowRight, Sparkles } from "lucide-react";
import { GlassButton, GlassPanel } from "@/components/glass";
import { TrackCtaLink } from "@/components/landing/track-cta-link";
import { cn } from "@/lib/utils";

const MOOD_OPTIONS = [
  { id: "low", label: "Low" },
  { id: "okay", label: "Okay" },
  { id: "good", label: "Good" },
  { id: "great", label: "Great" },
] as const;

const SLEEP_OPTIONS = [
  { id: "short", label: "<6h" },
  { id: "fair", label: "6–7h" },
  { id: "solid", label: "7–8h" },
  { id: "long", label: "8h+" },
] as const;

const ENERGY_OPTIONS = [
  { id: "drained", label: "Drained" },
  { id: "steady", label: "Steady" },
  { id: "up", label: "Up" },
] as const;

type PillSet<T extends readonly { id: string; label: string }[]> = {
  options: T;
  value: T[number]["id"] | null;
  onChange: (id: T[number]["id"]) => void;
  label: string;
};

function PillRow<T extends readonly { id: string; label: string }[]>({
  options,
  value,
  onChange,
  label,
}: PillSet<T>) {
  return (
    <fieldset className="space-y-2">
      <legend className="text-xs font-medium text-muted-foreground">{label}</legend>
      <div className="flex flex-wrap gap-2">
        {options.map((opt) => {
          const selected = value === opt.id;
          return (
            <button
              key={opt.id}
              type="button"
              aria-pressed={selected}
              onClick={() => onChange(opt.id)}
              className={cn(
                "min-h-10 rounded-full border px-3 py-1.5 text-xs font-medium transition-all",
                "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                selected
                  ? "border-primary/40 bg-primary text-primary-foreground shadow-sm"
                  : "border-white/40 bg-white/45 text-muted-foreground hover:bg-white/70",
              )}
            >
              {opt.label}
            </button>
          );
        })}
      </div>
    </fieldset>
  );
}

/**
 * Client-only demo of a ~90-second check-in. Selections stay in local state —
 * nothing is persisted. CTA points visitors at open-beta signup.
 */
export function CheckInPreview({
  primaryCtaLabel = "Start free beta",
  primaryCtaHref = "/signup",
}: {
  primaryCtaLabel?: string;
  primaryCtaHref?: string;
}) {
  const [mood, setMood] = useState<(typeof MOOD_OPTIONS)[number]["id"] | null>(
    null,
  );
  const [sleep, setSleep] = useState<
    (typeof SLEEP_OPTIONS)[number]["id"] | null
  >(null);
  const [energy, setEnergy] = useState<
    (typeof ENERGY_OPTIONS)[number]["id"] | null
  >(null);

  const taps = [mood, sleep, energy].filter(Boolean).length;
  // Sample baseline: pretend the visitor already has a few days logged.
  const sampleDays = Math.min(10, 3 + taps * 2);
  const unlocked = sampleDays >= 10;

  return (
    <GlassPanel className="p-5" aria-label="Sample 90-second check-in preview">
      <div className="flex items-center justify-between gap-2">
        <div>
          <p className="text-sm font-semibold">Try a check-in</p>
          <p className="text-xs text-muted-foreground">
            Demo only — nothing is saved
          </p>
        </div>
        <span className="inline-flex items-center gap-1 rounded-full bg-primary/15 px-2.5 py-0.5 text-xs font-medium text-primary">
          <Sparkles className="h-3 w-3" aria-hidden="true" />
          ~90 sec
        </span>
      </div>

      <div className="mt-4 space-y-4">
        <PillRow
          label="Mood"
          options={MOOD_OPTIONS}
          value={mood}
          onChange={setMood}
        />
        <PillRow
          label="Sleep"
          options={SLEEP_OPTIONS}
          value={sleep}
          onChange={setSleep}
        />
        <PillRow
          label="Energy"
          options={ENERGY_OPTIONS}
          value={energy}
          onChange={setEnergy}
        />
      </div>

      <GlassPanel className="mt-4 space-y-2 p-4">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-muted-foreground">
            Sample baseline progress
          </span>
          <span className="font-semibold tabular-nums">
            {sampleDays}/10 days
          </span>
        </div>
        <div
          className="h-2 overflow-hidden rounded-full bg-white/50"
          role="progressbar"
          aria-valuenow={sampleDays}
          aria-valuemin={0}
          aria-valuemax={10}
          aria-label="Sample baseline days logged"
        >
          <div
            className="h-full rounded-full bg-gradient-to-r from-primary/70 to-primary transition-[width] duration-300"
            style={{ width: `${(sampleDays / 10) * 100}%` }}
          />
        </div>
        <p className="text-xs leading-relaxed text-muted-foreground">
          {unlocked
            ? "After 10 days, personal pattern insights unlock from your own check-ins — not medical advice."
            : "Insights unlock after a 10-day baseline of your own check-ins."}
        </p>
      </GlassPanel>

      <GlassButton asChild glow className="mt-4 w-full">
        <TrackCtaLink
          href={primaryCtaHref === "/waitlist" ? "/waitlist" : "/signup"}
          cta="preview"
        >
          {primaryCtaLabel}
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </TrackCtaLink>
      </GlassButton>
    </GlassPanel>
  );
}
