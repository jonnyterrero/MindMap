import type React from "react";
import { createClient } from "@/lib/supabase-server";
import { redirect } from "next/navigation";
import { AppShell } from "@/components/app-shell";
import { NotificationsBootstrap } from "@/components/notifications-bootstrap";
import { isInviteGateEnabled } from "@/lib/invite-gate-flag";

export default async function AppLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) {
    redirect("/login");
  }

  // M1.1: when the invite gate is on, require a beta admission row. Direct
  // supabase.auth.signUp with the anon key cannot create this row, so bypass
  // accounts are signed out and sent to the waitlist.
  if (isInviteGateEnabled()) {
    const { data: admission, error: admissionErr } = await supabase
      .from("mindmap_beta_admissions")
      .select("user_id")
      .eq("user_id", user.id)
      .maybeSingle();
    // Missing table (migration 033 not applied) or no row → block when gate on.
    if (admissionErr || !admission) {
      if (admissionErr) {
        console.error(
          "[invite-gate] admission lookup failed:",
          admissionErr.message,
        );
      }
      await supabase.auth.signOut();
      redirect("/waitlist?reason=invite-required");
    }
  }

  // /consent lives outside this route group, so there's no risk of looping
  // here. If the user hasn't consented, send them there once.
  const { data: consent } = await supabase
    .from("consent_records")
    .select("id")
    .eq("user_id", user.id)
    .eq("consent_type", "terms_of_service")
    .eq("consent_given", true)
    .limit(1)
    .maybeSingle();

  if (!consent) {
    redirect("/consent");
  }

  // Onboarding gate: new users build their check-in before entering the app.
  // /onboarding lives outside this route group, so there's no redirect loop.
  const { data: profile } = await supabase
    .from("profiles")
    .select("onboarding_complete, app_theme")
    .eq("id", user.id)
    .maybeSingle();

  if (!profile?.onboarding_complete) {
    redirect("/onboarding");
  }

  return (
    <AppShell user={user} initialTheme={profile?.app_theme ?? null}>
      <NotificationsBootstrap />
      {children}
    </AppShell>
  );
}
