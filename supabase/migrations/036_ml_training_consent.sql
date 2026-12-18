-- ============================================================
-- Migration 036: ML training opt-in consent (M2.1)
-- ============================================================
-- Adds `ml_training` as an explicit, optional consent_type and a mutable
-- privacy-settings toggle (default OFF). Population-level ML training /
-- research exports must filter on this; core app features and medical
-- disclaimers are unaffected.
--
-- Idempotent: safe to re-run.
-- ============================================================

BEGIN;

-- ------------------------------------------------------------
-- 1) Expand consent_records.consent_type CHECK to include ml_training
-- ------------------------------------------------------------
DO $$
DECLARE
  existing text;
BEGIN
  SELECT c.conname INTO existing
  FROM pg_constraint c
  JOIN pg_class t ON t.oid = c.conrelid
  JOIN pg_namespace n ON n.oid = t.relnamespace
  WHERE n.nspname = 'public'
    AND t.relname = 'consent_records'
    AND c.contype = 'c'
    AND pg_get_constraintdef(c.oid) ILIKE '%consent_type%';

  IF existing IS NOT NULL THEN
    EXECUTE format('ALTER TABLE public.consent_records DROP CONSTRAINT %I', existing);
  END IF;
END $$;

ALTER TABLE public.consent_records
  DROP CONSTRAINT IF EXISTS consent_records_consent_type_check;

ALTER TABLE public.consent_records
  ADD CONSTRAINT consent_records_consent_type_check
  CHECK (consent_type = ANY (ARRAY[
    'terms_of_service',
    'privacy_policy',
    'data_sharing',
    'analytics_collection',
    'email_notifications',
    'push_notifications',
    'ml_training'
  ]));

COMMENT ON CONSTRAINT consent_records_consent_type_check ON public.consent_records IS
  'Allowed consent types. ml_training is opt-in only (default off); never required for core app use.';

-- ------------------------------------------------------------
-- 2) Mutable settings toggle (default false = not opted in)
-- ------------------------------------------------------------
ALTER TABLE public.user_privacy_settings
  ADD COLUMN IF NOT EXISTS ml_training_opt_in boolean NOT NULL DEFAULT false;

COMMENT ON COLUMN public.user_privacy_settings.ml_training_opt_in IS
  'Optional opt-in for de-identified population ML training / research exports. Default false. Revocable anytime. Does not gate check-ins, insights, or medical-disclaimer flows.';

COMMIT;
