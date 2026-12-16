"use client";

import { useState } from "react";
import Link from "next/link";
import { Brain, CheckCircle2 } from "lucide-react";
import { submitWaitlist } from "@/app/waitlist/actions";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

export default function WaitlistPage() {
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [done, setDone] = useState<string | null>(null);

  async function handleSubmit(formData: FormData) {
    setError(null);
    setLoading(true);
    const result = await submitWaitlist(formData);
    setLoading(false);
    if (result.ok) {
      setDone(result.message);
    } else {
      setError(result.message);
    }
  }

  if (done) {
    return (
      <div className="min-h-screen flex items-center justify-center px-4">
        <Card className="w-full max-w-md glass-card">
          <CardHeader className="text-center">
            <div className="mx-auto mb-2 flex h-12 w-12 items-center justify-center rounded-full bg-primary/20">
              <CheckCircle2 className="h-6 w-6 text-primary" />
            </div>
            <CardTitle className="text-2xl">You&apos;re on the list</CardTitle>
            <CardDescription>{done}</CardDescription>
          </CardHeader>
          <CardFooter className="flex flex-col gap-3">
            <Button asChild variant="outline" className="w-full">
              <Link href="/">Back to home</Link>
            </Button>
            <p className="text-xs text-muted-foreground text-center">
              Already have an invite?{" "}
              <Link href="/signup" className="text-primary font-medium">
                Create an account
              </Link>
            </p>
          </CardFooter>
        </Card>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex items-center justify-center px-4">
      <Card className="w-full max-w-md glass-card">
        <CardHeader className="text-center">
          <div className="mx-auto mb-2 flex h-12 w-12 items-center justify-center rounded-full bg-primary/20">
            <Brain className="h-6 w-6 text-primary" />
          </div>
          <CardTitle className="text-2xl">Join the private beta</CardTitle>
          <CardDescription>
            MindMap is invite-only while we keep the experience calm and
            private. Leave your email and we&apos;ll send an invite when a spot
            opens.
            <span className="mt-2 block text-xs text-muted-foreground">
              MindMap is a self-tracking tool, not medical advice.
            </span>
          </CardDescription>
        </CardHeader>

        <form action={handleSubmit}>
          <CardContent className="space-y-4">
            {error && (
              <div className="rounded-md bg-destructive/10 border border-destructive/20 px-4 py-3 text-sm text-destructive">
                {error}
              </div>
            )}

            <div className="space-y-2">
              <Label htmlFor="email">Email</Label>
              <Input
                id="email"
                name="email"
                type="email"
                placeholder="you@example.com"
                required
                autoComplete="email"
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="conditionInterest">
                What are you hoping to track?{" "}
                <span className="text-muted-foreground font-normal">(optional)</span>
              </Label>
              <Input
                id="conditionInterest"
                name="conditionInterest"
                type="text"
                placeholder="e.g. mood, sleep, migraines"
                maxLength={200}
              />
            </div>

            <label className="flex items-start gap-2 text-sm text-muted-foreground">
              <input
                type="checkbox"
                name="consentContact"
                value="on"
                required
                className="mt-1"
              />
              <span>
                I agree to be contacted by email about MindMap private beta
                access. See our{" "}
                <Link href="/privacy" className="underline hover:text-foreground">
                  Privacy Policy
                </Link>
                .
              </span>
            </label>
          </CardContent>

          <CardFooter className="flex flex-col gap-3">
            <Button type="submit" className="w-full" disabled={loading}>
              {loading ? "Submitting…" : "Join waitlist"}
            </Button>
            <p className="text-xs text-muted-foreground text-center">
              Have an invite code?{" "}
              <Link href="/signup" className="text-primary font-medium">
                Create an account
              </Link>
            </p>
          </CardFooter>
        </form>
      </Card>
    </div>
  );
}
