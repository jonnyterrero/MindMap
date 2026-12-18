-- ============================================================
-- Migration 035: Beta analytics views (M1.6)
-- ============================================================
-- Read-only, privacy-safe aggregate views for private-beta retention:
--   * activation (onboarding + first check-in)
--   * D1 / D7 check-in retention (calendar days after first check-in)
--   * 10-day baseline completion
--
-- No journal text, notes, mood scores, medication names, or other PHI.
-- Outputs are weekly cohort counts / rates only (no user ids).
--
-- Access: service_role (and postgres) only. anon / authenticated cannot
-- SELECT cross-user aggregates. Views use security_invoker = true so that
-- if grants are ever widened, underlying RLS still applies.
--
-- Apply AFTER migration 034 (owned by the server-reminders PR). This file
-- deliberately skips 034 to avoid merge conflicts.
-- ============================================================

BEGIN;

-- ------------------------------------------------------------
-- 1) Activation: weekly onboarded vs first-check-in cohorts
-- ------------------------------------------------------------
CREATE OR REPLACE VIEW public.v_beta_activation
WITH (security_invoker = true)
AS
SELECT
  date_trunc('week', p.onboarding_completed_at)::date AS cohort_week,
  count(*)::integer AS onboarded_users,
  count(f.first_entry_date)::integer AS activated_users,
  CASE
    WHEN count(*) = 0 THEN 0::numeric
    ELSE round(100.0 * count(f.first_entry_date) / count(*), 1)
  END AS activation_rate_pct
FROM public.profiles p
LEFT JOIN (
  SELECT
    e.user_id,
    min(e.entry_date)::date AS first_entry_date
  FROM public.mindmap_entries e
  GROUP BY e.user_id
) f ON f.user_id = p.id
WHERE p.onboarding_complete = true
  AND p.onboarding_completed_at IS NOT NULL
GROUP BY 1
ORDER BY 1;

COMMENT ON VIEW public.v_beta_activation IS
  'Beta M1.6: weekly onboarding → first-check-in activation. Aggregate counts only; no PHI.';

-- ------------------------------------------------------------
-- 2) D1 / D7 retention from first check-in calendar date
-- ------------------------------------------------------------
CREATE OR REPLACE VIEW public.v_beta_retention_d1_d7
WITH (security_invoker = true)
AS
WITH first_checkin AS (
  SELECT
    e.user_id,
    min(e.entry_date)::date AS first_entry_date
  FROM public.mindmap_entries e
  GROUP BY e.user_id
),
flags AS (
  SELECT
    f.user_id,
    f.first_entry_date,
    date_trunc('week', f.first_entry_date::timestamptz)::date AS cohort_week,
    EXISTS (
      SELECT 1
      FROM public.mindmap_entries e1
      WHERE e1.user_id = f.user_id
        AND e1.entry_date = (f.first_entry_date + 1)
    ) AS retained_d1,
    EXISTS (
      SELECT 1
      FROM public.mindmap_entries e7
      WHERE e7.user_id = f.user_id
        AND e7.entry_date = (f.first_entry_date + 7)
    ) AS retained_d7
  FROM first_checkin f
)
SELECT
  cohort_week,
  count(*)::integer AS activated_users,
  count(*) FILTER (WHERE retained_d1)::integer AS retained_d1_users,
  count(*) FILTER (WHERE retained_d7)::integer AS retained_d7_users,
  CASE
    WHEN count(*) = 0 THEN 0::numeric
    ELSE round(100.0 * count(*) FILTER (WHERE retained_d1) / count(*), 1)
  END AS d1_rate_pct,
  CASE
    WHEN count(*) = 0 THEN 0::numeric
    ELSE round(100.0 * count(*) FILTER (WHERE retained_d7) / count(*), 1)
  END AS d7_rate_pct
FROM flags
GROUP BY cohort_week
ORDER BY cohort_week;

COMMENT ON VIEW public.v_beta_retention_d1_d7 IS
  'Beta M1.6: D1/D7 check-in retention by first-check-in week. Aggregate rates only; no PHI.';

-- ------------------------------------------------------------
-- 3) Baseline completion (≥10 distinct check-in days)
-- ------------------------------------------------------------
CREATE OR REPLACE VIEW public.v_beta_baseline_completion
WITH (security_invoker = true)
AS
WITH per_user AS (
  SELECT
    e.user_id,
    count(*)::integer AS check_in_days,
    min(e.entry_date)::date AS first_entry_date,
    (array_agg(e.entry_date ORDER BY e.entry_date))[10]::date AS baseline_completed_on
  FROM public.mindmap_entries e
  GROUP BY e.user_id
)
SELECT
  date_trunc('week', first_entry_date::timestamptz)::date AS cohort_week,
  count(*)::integer AS activated_users,
  count(*) FILTER (WHERE check_in_days >= 10)::integer AS baseline_completed_users,
  CASE
    WHEN count(*) = 0 THEN 0::numeric
    ELSE round(100.0 * count(*) FILTER (WHERE check_in_days >= 10) / count(*), 1)
  END AS baseline_completion_rate_pct,
  -- Median days from first check-in to 10th (only among completers); no user ids.
  percentile_cont(0.5) WITHIN GROUP (
    ORDER BY (baseline_completed_on - first_entry_date)
  ) FILTER (WHERE check_in_days >= 10) AS median_days_to_baseline
FROM per_user
GROUP BY 1
ORDER BY 1;

COMMENT ON VIEW public.v_beta_baseline_completion IS
  'Beta M1.6: 10-day baseline completion by first-check-in week. Aggregate rates only; no PHI.';

-- ------------------------------------------------------------
-- Grants: lock down to service_role (ops / SQL editor as admin)
-- ------------------------------------------------------------
REVOKE ALL ON public.v_beta_activation FROM PUBLIC;
REVOKE ALL ON public.v_beta_activation FROM anon, authenticated;
GRANT SELECT ON public.v_beta_activation TO service_role;

REVOKE ALL ON public.v_beta_retention_d1_d7 FROM PUBLIC;
REVOKE ALL ON public.v_beta_retention_d1_d7 FROM anon, authenticated;
GRANT SELECT ON public.v_beta_retention_d1_d7 TO service_role;

REVOKE ALL ON public.v_beta_baseline_completion FROM PUBLIC;
REVOKE ALL ON public.v_beta_baseline_completion FROM anon, authenticated;
GRANT SELECT ON public.v_beta_baseline_completion TO service_role;

COMMIT;
