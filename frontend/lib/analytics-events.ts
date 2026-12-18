/**
 * Product-analytics event names. Keep payloads free of PHI:
 * no journal text, mood/symptom scores, medication names, emails, or focus areas.
 *
 * Beta funnel (M1.6): activation → D1/D7 retention → 10-day baseline.
 * Prefer these typed helpers over ad-hoc property bags.
 */
export const AnalyticsEvent = {
  SignedIn: "user_signed_in",
  SignedUp: "user_signed_up",
  SignedOut: "user_signed_out",
  ConsentGranted: "consent_granted",
  OnboardingCompleted: "onboarding_completed",
  /** First-ever daily check-in saved (activation half of the beta funnel). */
  ActivationFirstCheckin: "activation_first_checkin",
  CheckinSaved: "checkin_saved",
  /** Check-in on calendar day +1 after the user's first check-in date. */
  CheckinRetainedD1: "checkin_retained_d1",
  /** Check-in on calendar day +7 after the user's first check-in date. */
  CheckinRetainedD7: "checkin_retained_d7",
  /** Distinct check-in count reached 10 (baseline unlock). */
  BaselineCompleted: "baseline_completed",
  JournalCreated: "journal_created",
  CompanionStarted: "companion_started",
  InsightsGenerated: "insights_generated",
  InsightFeedback: "insight_feedback",
  ReportGenerated: "report_generated",
  PwaInstallAccepted: "pwa_install_accepted",
  PwaInstallDismissed: "pwa_install_dismissed",
  /** Baseline / post-baseline path day reached — day number only in props. */
  MilestoneReached: "milestone_reached",
  /** User toggled email_notifications_opt_in. */
  EmailOptInChanged: "email_opt_in_changed",
  /** Cron sent a retention email — kind only (no PHI). */
  RetentionEmailSent: "retention_email_sent",
  /** Landing primary/secondary CTA clicked (anonymous flags only). */
  LandingCtaClicked: "landing_cta_clicked",
  /** Signup form viewed / interaction started. */
  SignupStarted: "signup_started",
  /** Account created (client confirmation of funnel step). */
  SignupCompleted: "signup_completed",
  /** User copied their personal referral link. */
  ReferralLinkCopied: "referral_link_copied",
} as const

export type AnalyticsEventName =
  (typeof AnalyticsEvent)[keyof typeof AnalyticsEvent]

export type AnalyticsProps = Record<string, string | number | boolean>

/** Empty props for activation — never attach focus, cards, or free text. */
export function activationFirstCheckinProps(): AnalyticsProps {
  return {}
}

/** Empty props for D1/D7 retention milestones — day offset is in the event name. */
export function checkinRetentionProps(_day: 1 | 7): AnalyticsProps {
  return {}
}

/** Empty props for baseline completion — count threshold is fixed at 10. */
export function baselineCompletedProps(): AnalyticsProps {
  return {}
}

/** Milestone day number only — never scores, notes, or symptoms. */
export function milestoneReachedProps(day: number): AnalyticsProps {
  return { day: Math.min(Math.max(0, Math.floor(day)), 10_000) }
}

/** Email reminder opt-in toggle — boolean only. */
export function emailOptInChangedProps(enabled: boolean): AnalyticsProps {
  return { enabled: Boolean(enabled) }
}

/** Retention email kind only — never subjects with PHI or body excerpts. */
export function retentionEmailSentProps(
  kind: "lapse_nudge" | "weekly_recap",
): AnalyticsProps {
  return { kind }
}

/**
 * Safe props for a generic check-in save.
 * Only booleans / small integers — never scores, notes, or med names.
 */
export function checkinSavedProps(input: {
  isNew: boolean
  checkInCount?: number
}): AnalyticsProps {
  const props: AnalyticsProps = { is_new: input.isNew }
  if (
    typeof input.checkInCount === "number" &&
    Number.isFinite(input.checkInCount) &&
    input.checkInCount >= 0
  ) {
    // Cap reported count so we never leak long history shape accidentally.
    props.check_in_count = Math.min(Math.floor(input.checkInCount), 10_000)
  }
  return props
}

/** Anonymous marketing flags only — never raw UTM strings, emails, or health data. */
export type FunnelAttributionFlags = {
  has_utm_source?: boolean
  has_utm_medium?: boolean
  has_utm_campaign?: boolean
  has_ref?: boolean
  has_referrer?: boolean
}

function attributionFlagProps(
  flags: FunnelAttributionFlags | null | undefined,
): AnalyticsProps {
  if (!flags) return {}
  const props: AnalyticsProps = {}
  if (flags.has_utm_source) props.has_utm_source = true
  if (flags.has_utm_medium) props.has_utm_medium = true
  if (flags.has_utm_campaign) props.has_utm_campaign = true
  if (flags.has_ref) props.has_ref = true
  if (flags.has_referrer) props.has_referrer = true
  return props
}

/** Landing CTA — location + destination kind + anonymous attribution flags. */
export function landingCtaClickedProps(input: {
  cta: "primary" | "secondary" | "nav" | "closing" | "preview"
  href: "/signup" | "/waitlist" | string
  attribution?: FunnelAttributionFlags | null
}): AnalyticsProps {
  const href =
    input.href === "/signup" || input.href === "/waitlist"
      ? input.href
      : "other"
  return {
    cta: input.cta,
    href,
    ...attributionFlagProps(input.attribution),
  }
}

/** Signup started — invited flag + anonymous attribution flags only. */
export function signupStartedProps(input: {
  invited?: boolean
  attribution?: FunnelAttributionFlags | null
}): AnalyticsProps {
  return {
    invited: Boolean(input.invited),
    ...attributionFlagProps(input.attribution),
  }
}

/** Signup completed — same anonymous surface as started. */
export function signupCompletedProps(input: {
  invited?: boolean
  attribution?: FunnelAttributionFlags | null
}): AnalyticsProps {
  return {
    invited: Boolean(input.invited),
    ...attributionFlagProps(input.attribution),
  }
}

/** Referral link copied — boolean only, never the code itself. */
export function referralLinkCopiedProps(input?: {
  has_code?: boolean
}): AnalyticsProps {
  return { has_code: Boolean(input?.has_code) }
}

/** Derive anonymous flags from a stored attribution snapshot. */
export function attributionFlagsFromSnapshot(snap: {
  utm_source?: string | null
  utm_medium?: string | null
  utm_campaign?: string | null
  ref?: string | null
  referrer_host?: string | null
} | null): FunnelAttributionFlags {
  if (!snap) return {}
  return {
    has_utm_source: Boolean(snap.utm_source),
    has_utm_medium: Boolean(snap.utm_medium),
    has_utm_campaign: Boolean(snap.utm_campaign),
    has_ref: Boolean(snap.ref),
    has_referrer: Boolean(snap.referrer_host),
  }
}
