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

-- ------------------------------------------------------------
-- 3) Atomic opt-in / revoke: privacy toggle + append-only audit row
--    A single plpgsql function runs in one transaction, so a failed
--    consent insert cannot leave ml_training_opt_in ahead of the log.
-- ------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.rpc_set_ml_training_consent(p_opt_in boolean)
RETURNS boolean
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_uid uuid := (SELECT auth.uid());
  v_version text;
BEGIN
  IF v_uid IS NULL THEN
    RAISE EXCEPTION 'Not authenticated' USING ERRCODE = '42501';
  END IF;
  IF p_opt_in IS NULL THEN
    RAISE EXCEPTION 'p_opt_in is required' USING ERRCODE = '22004';
  END IF;

  INSERT INTO public.user_privacy_settings (user_id, ml_training_opt_in)
  VALUES (v_uid, p_opt_in)
  ON CONFLICT (user_id) DO UPDATE
    SET ml_training_opt_in = EXCLUDED.ml_training_opt_in;

  v_version := '1.0/' || to_char(
    clock_timestamp() AT TIME ZONE 'utc',
    'YYYY-MM-DD"T"HH24:MI:SS.US"Z"'
  );

  INSERT INTO public.consent_records (
    user_id,
    consent_type,
    consent_given,
    consent_version,
    ip_address
  ) VALUES (
    v_uid,
    'ml_training',
    p_opt_in,
    v_version,
    NULL
  );

  RETURN p_opt_in;
END;
$$;

COMMENT ON FUNCTION public.rpc_set_ml_training_consent(boolean) IS
  'Atomically upserts ml_training_opt_in and appends a consent_records audit row for the caller.';

REVOKE ALL ON FUNCTION public.rpc_set_ml_training_consent(boolean) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION public.rpc_set_ml_training_consent(boolean) FROM anon;
GRANT EXECUTE ON FUNCTION public.rpc_set_ml_training_consent(boolean) TO authenticated;
GRANT EXECUTE ON FUNCTION public.rpc_set_ml_training_consent(boolean) TO service_role;

COMMIT;
