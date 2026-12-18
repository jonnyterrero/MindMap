-- ============================================================
-- Migration 039: retention email send-once log
-- ============================================================
-- Tracks lapse nudges and weekly recap emails so cron retries cannot
-- double-send. RLS enabled with no user policies (service-role only).
-- Does not mutate existing production data beyond creating this table.
-- ============================================================

BEGIN;

CREATE TABLE IF NOT EXISTS public.retention_email_log (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  kind text NOT NULL CHECK (kind = ANY (ARRAY['lapse_nudge'::text, 'weekly_recap'::text])),
  lapse_anchor_date date,
  period_start date,
  status text NOT NULL DEFAULT 'pending',
  sent_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT retention_email_log_lapse_anchor_chk CHECK (
    kind <> 'lapse_nudge' OR lapse_anchor_date IS NOT NULL
  ),
  CONSTRAINT retention_email_log_period_start_chk CHECK (
    kind <> 'weekly_recap' OR period_start IS NOT NULL
  )
);

COMMENT ON TABLE public.retention_email_log IS
  'Send-once log for privacy-safe retention emails (lapse nudge, weekly recap). Service-role only.';

-- One lapse nudge per user per last-check-in anchor date.
CREATE UNIQUE INDEX IF NOT EXISTS uq_retention_email_log_lapse
  ON public.retention_email_log (user_id, kind, lapse_anchor_date)
  WHERE kind = 'lapse_nudge' AND lapse_anchor_date IS NOT NULL;

-- One weekly recap per user per week (period_start = Monday).
CREATE UNIQUE INDEX IF NOT EXISTS uq_retention_email_log_weekly
  ON public.retention_email_log (user_id, kind, period_start)
  WHERE kind = 'weekly_recap' AND period_start IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_retention_email_log_user_created
  ON public.retention_email_log (user_id, created_at DESC);

ALTER TABLE public.retention_email_log ENABLE ROW LEVEL SECURITY;

-- No policies for authenticated/anon: service_role bypasses RLS.
-- Explicitly revoke direct table grants from client roles if present.
REVOKE ALL ON TABLE public.retention_email_log FROM anon, authenticated;
GRANT ALL ON TABLE public.retention_email_log TO service_role;

COMMIT;
