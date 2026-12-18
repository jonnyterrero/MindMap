-- ============================================================
-- Migration 041: Signup attribution + referral codes
-- ============================================================
-- Captures privacy-safe marketing attribution at signup (UTM + ref +
-- referrer host only — no journal/health/email in the attribution row).
-- Gives each profile a shareable referral_code and referral_count.
--
-- Idempotent: IF NOT EXISTS / CREATE OR REPLACE / DROP POLICY IF EXISTS.
-- Explicitly numbered 041 (do not renumber to 040).
-- ============================================================

BEGIN;

-- Digest helpers for email hashing (Supabase ships pgcrypto in extensions).
CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA extensions;

-- ── Referral columns on profiles ──────────────────────────────────────────
ALTER TABLE public.profiles
  ADD COLUMN IF NOT EXISTS referral_code text,
  ADD COLUMN IF NOT EXISTS referral_count integer NOT NULL DEFAULT 0;

DO $$ BEGIN
  ALTER TABLE public.profiles
    ADD CONSTRAINT chk_profiles_referral_count_nonneg
    CHECK (referral_count >= 0);
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

CREATE UNIQUE INDEX IF NOT EXISTS uq_profiles_referral_code
  ON public.profiles (referral_code)
  WHERE referral_code IS NOT NULL;

COMMENT ON COLUMN public.profiles.referral_code IS
  'Opaque share code for /signup?ref=CODE. Readable by the owning user only.';
COMMENT ON COLUMN public.profiles.referral_count IS
  'How many signups attributed to this user''s referral_code. Owner-readable.';

-- ── Permanent attribution (one row per user) ──────────────────────────────
CREATE TABLE IF NOT EXISTS public.signup_attribution (
  user_id uuid PRIMARY KEY REFERENCES auth.users (id) ON DELETE CASCADE,
  utm_source text,
  utm_medium text,
  utm_campaign text,
  ref_code text,
  referrer_host text,
  captured_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT signup_attribution_utm_source_len
    CHECK (utm_source IS NULL OR char_length(utm_source) <= 64),
  CONSTRAINT signup_attribution_utm_medium_len
    CHECK (utm_medium IS NULL OR char_length(utm_medium) <= 64),
  CONSTRAINT signup_attribution_utm_campaign_len
    CHECK (utm_campaign IS NULL OR char_length(utm_campaign) <= 64),
  CONSTRAINT signup_attribution_ref_code_len
    CHECK (ref_code IS NULL OR char_length(ref_code) <= 64),
  CONSTRAINT signup_attribution_referrer_host_len
    CHECK (referrer_host IS NULL OR char_length(referrer_host) <= 253)
);

COMMENT ON TABLE public.signup_attribution IS
  'First-touch marketing attribution at signup. No email/name/PHI columns.';

CREATE INDEX IF NOT EXISTS idx_signup_attribution_ref_code
  ON public.signup_attribution (ref_code)
  WHERE ref_code IS NOT NULL;

ALTER TABLE public.signup_attribution ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS signup_attribution_owner_select ON public.signup_attribution;
CREATE POLICY signup_attribution_owner_select
  ON public.signup_attribution
  FOR SELECT
  TO authenticated
  USING (auth.uid() = user_id);

DROP POLICY IF EXISTS signup_attribution_owner_insert ON public.signup_attribution;
CREATE POLICY signup_attribution_owner_insert
  ON public.signup_attribution
  FOR INSERT
  TO authenticated
  WITH CHECK (auth.uid() = user_id);

-- No UPDATE/DELETE for clients — attribution is write-once via insert or RPC.
REVOKE ALL ON TABLE public.signup_attribution FROM anon;
GRANT SELECT, INSERT ON TABLE public.signup_attribution TO authenticated;
GRANT ALL ON TABLE public.signup_attribution TO service_role;

-- ── Pending attribution (email-hash keyed, short-lived) ───────────────────
CREATE TABLE IF NOT EXISTS public.pending_signup_attribution (
  email_hash text PRIMARY KEY,
  utm_source text,
  utm_medium text,
  utm_campaign text,
  ref_code text,
  referrer_host text,
  captured_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL DEFAULT (now() + interval '7 days')
);

COMMENT ON TABLE public.pending_signup_attribution IS
  'Staging for attribution before Auth user exists. Keyed by sha256(email), never plaintext email. Service-role / SECURITY DEFINER only.';

ALTER TABLE public.pending_signup_attribution ENABLE ROW LEVEL SECURITY;
-- No policies for anon/authenticated — default deny.
REVOKE ALL ON TABLE public.pending_signup_attribution FROM anon, authenticated;
GRANT ALL ON TABLE public.pending_signup_attribution TO service_role;

-- ── Helpers ───────────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION public._email_sha256(p_email text)
RETURNS text
LANGUAGE sql
IMMUTABLE
SET search_path = public, extensions, pg_temp
AS $$
  SELECT encode(extensions.digest(lower(trim(p_email)), 'sha256'), 'hex');
$$;

REVOKE ALL ON FUNCTION public._email_sha256(text) FROM public;
REVOKE ALL ON FUNCTION public._email_sha256(text) FROM anon, authenticated;

CREATE OR REPLACE FUNCTION public._generate_referral_code()
RETURNS text
LANGUAGE plpgsql
VOLATILE
SET search_path = public, pg_temp
AS $$
DECLARE
  alphabet text := 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  result text := '';
  i integer;
BEGIN
  FOR i IN 1..8 LOOP
    result := result || substr(alphabet, 1 + floor(random() * length(alphabet))::int, 1);
  END LOOP;
  RETURN result;
END;
$$;

REVOKE ALL ON FUNCTION public._generate_referral_code() FROM public;
REVOKE ALL ON FUNCTION public._generate_referral_code() FROM anon, authenticated;

CREATE OR REPLACE FUNCTION public._allocate_referral_code()
RETURNS text
LANGUAGE plpgsql
VOLATILE
SET search_path = public, pg_temp
AS $$
DECLARE
  v_code text;
  v_attempts integer := 0;
BEGIN
  LOOP
    v_code := public._generate_referral_code();
    v_attempts := v_attempts + 1;
    EXIT WHEN NOT EXISTS (
      SELECT 1 FROM public.profiles WHERE referral_code = v_code
    );
    IF v_attempts > 20 THEN
      RAISE EXCEPTION 'referral_code_alloc_failed';
    END IF;
  END LOOP;
  RETURN v_code;
END;
$$;

REVOKE ALL ON FUNCTION public._allocate_referral_code() FROM public;
REVOKE ALL ON FUNCTION public._allocate_referral_code() FROM anon, authenticated;

-- ── handle_new_user: keep privacy_settings + mint referral_code ───────────
CREATE OR REPLACE FUNCTION public.handle_new_user()
  RETURNS trigger
  LANGUAGE plpgsql
  SECURITY DEFINER
  SET search_path = public, pg_temp
AS $$
BEGIN
  INSERT INTO public.profiles (id, display_name, referral_code)
  VALUES (
    NEW.id,
    COALESCE(NEW.raw_user_meta_data ->> 'display_name', split_part(NEW.email, '@', 1)),
    public._allocate_referral_code()
  );

  INSERT INTO public.user_privacy_settings (user_id)
  VALUES (NEW.id)
  ON CONFLICT (user_id) DO NOTHING;

  RETURN NEW;
END;
$$;

ALTER FUNCTION public.handle_new_user() SET search_path = public, pg_temp;
REVOKE EXECUTE ON FUNCTION public.handle_new_user() FROM anon, authenticated;

-- Backfill referral codes for existing profiles (idempotent).
DO $$
DECLARE
  r record;
BEGIN
  FOR r IN
    SELECT id FROM public.profiles WHERE referral_code IS NULL
  LOOP
    UPDATE public.profiles
       SET referral_code = public._allocate_referral_code()
     WHERE id = r.id AND referral_code IS NULL;
  END LOOP;
END $$;

-- ── Promote pending → signup_attribution + bump referral_count ────────────
CREATE OR REPLACE FUNCTION public._promote_pending_signup_attribution(
  p_user_id uuid,
  p_email text
)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_hash text;
  v_pending public.pending_signup_attribution%ROWTYPE;
  v_ref text;
BEGIN
  IF p_user_id IS NULL OR p_email IS NULL OR length(trim(p_email)) = 0 THEN
    RETURN;
  END IF;

  v_hash := public._email_sha256(p_email);

  SELECT * INTO v_pending
  FROM public.pending_signup_attribution
  WHERE email_hash = v_hash
    AND expires_at > now();

  IF NOT FOUND THEN
    RETURN;
  END IF;

  INSERT INTO public.signup_attribution (
    user_id,
    utm_source,
    utm_medium,
    utm_campaign,
    ref_code,
    referrer_host,
    captured_at
  ) VALUES (
    p_user_id,
    v_pending.utm_source,
    v_pending.utm_medium,
    v_pending.utm_campaign,
    v_pending.ref_code,
    v_pending.referrer_host,
    v_pending.captured_at
  )
  ON CONFLICT (user_id) DO NOTHING;

  v_ref := upper(nullif(trim(v_pending.ref_code), ''));
  IF v_ref IS NOT NULL THEN
    UPDATE public.profiles
       SET referral_count = referral_count + 1
     WHERE referral_code = v_ref
       AND id <> p_user_id;
  END IF;

  DELETE FROM public.pending_signup_attribution WHERE email_hash = v_hash;
END;
$$;

REVOKE ALL ON FUNCTION public._promote_pending_signup_attribution(uuid, text) FROM public;
REVOKE ALL ON FUNCTION public._promote_pending_signup_attribution(uuid, text) FROM anon, authenticated;

-- Auto-promote when a profile is created (covers confirm-email + open signup).
CREATE OR REPLACE FUNCTION public.trg_profiles_promote_attribution()
RETURNS trigger
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_email text;
BEGIN
  SELECT email INTO v_email FROM auth.users WHERE id = NEW.id;
  IF v_email IS NOT NULL THEN
    PERFORM public._promote_pending_signup_attribution(NEW.id, v_email);
  END IF;
  RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS profiles_promote_signup_attribution ON public.profiles;
CREATE TRIGGER profiles_promote_signup_attribution
  AFTER INSERT ON public.profiles
  FOR EACH ROW
  EXECUTE FUNCTION public.trg_profiles_promote_attribution();

-- ── Service / server RPCs ─────────────────────────────────────────────────
-- Stash attribution before Auth signup completes (called from Next.js).
CREATE OR REPLACE FUNCTION public.admin_stash_pending_signup_attribution(
  p_email text,
  p_utm_source text DEFAULT NULL,
  p_utm_medium text DEFAULT NULL,
  p_utm_campaign text DEFAULT NULL,
  p_ref_code text DEFAULT NULL,
  p_referrer_host text DEFAULT NULL,
  p_captured_at timestamptz DEFAULT NULL
)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_hash text;
BEGIN
  IF current_user NOT IN ('postgres', 'supabase_admin', 'service_role')
     AND coalesce(auth.role(), '') <> 'service_role' THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  IF p_email IS NULL OR length(trim(p_email)) = 0 THEN
    RETURN;
  END IF;

  -- Bound storage: drop expired pending rows on each successful stash.
  DELETE FROM public.pending_signup_attribution WHERE expires_at <= now();

  v_hash := public._email_sha256(p_email);

  INSERT INTO public.pending_signup_attribution (
    email_hash,
    utm_source,
    utm_medium,
    utm_campaign,
    ref_code,
    referrer_host,
    captured_at,
    expires_at
  ) VALUES (
    v_hash,
    nullif(left(trim(p_utm_source), 64), ''),
    nullif(left(trim(p_utm_medium), 64), ''),
    nullif(left(trim(p_utm_campaign), 64), ''),
    nullif(left(upper(trim(p_ref_code)), 64), ''),
    nullif(left(lower(trim(p_referrer_host)), 253), ''),
    coalesce(p_captured_at, now()),
    now() + interval '7 days'
  )
  ON CONFLICT (email_hash) DO UPDATE SET
    utm_source = COALESCE(public.pending_signup_attribution.utm_source, EXCLUDED.utm_source),
    utm_medium = COALESCE(public.pending_signup_attribution.utm_medium, EXCLUDED.utm_medium),
    utm_campaign = COALESCE(public.pending_signup_attribution.utm_campaign, EXCLUDED.utm_campaign),
    ref_code = COALESCE(public.pending_signup_attribution.ref_code, EXCLUDED.ref_code),
    referrer_host = COALESCE(public.pending_signup_attribution.referrer_host, EXCLUDED.referrer_host),
    captured_at = COALESCE(public.pending_signup_attribution.captured_at, EXCLUDED.captured_at),
    expires_at = now() + interval '7 days';
END;
$$;

REVOKE ALL ON FUNCTION public.admin_stash_pending_signup_attribution(
  text, text, text, text, text, text, timestamptz
) FROM public;
REVOKE ALL ON FUNCTION public.admin_stash_pending_signup_attribution(
  text, text, text, text, text, text, timestamptz
) FROM anon, authenticated;
GRANT EXECUTE ON FUNCTION public.admin_stash_pending_signup_attribution(
  text, text, text, text, text, text, timestamptz
) TO service_role;

-- Authenticated user can insert their own attribution if pending promote missed.
CREATE OR REPLACE FUNCTION public.rpc_save_own_signup_attribution(
  p_utm_source text DEFAULT NULL,
  p_utm_medium text DEFAULT NULL,
  p_utm_campaign text DEFAULT NULL,
  p_ref_code text DEFAULT NULL,
  p_referrer_host text DEFAULT NULL,
  p_captured_at timestamptz DEFAULT NULL
)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_uid uuid := auth.uid();
BEGIN
  IF v_uid IS NULL THEN
    RAISE EXCEPTION 'Not authenticated' USING ERRCODE = '42501';
  END IF;

  INSERT INTO public.signup_attribution (
    user_id,
    utm_source,
    utm_medium,
    utm_campaign,
    ref_code,
    referrer_host,
    captured_at
  ) VALUES (
    v_uid,
    nullif(left(trim(p_utm_source), 64), ''),
    nullif(left(trim(p_utm_medium), 64), ''),
    nullif(left(trim(p_utm_campaign), 64), ''),
    nullif(left(upper(trim(p_ref_code)), 64), ''),
    nullif(left(lower(trim(p_referrer_host)), 253), ''),
    coalesce(p_captured_at, now())
  )
  ON CONFLICT (user_id) DO NOTHING;
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_save_own_signup_attribution(
  text, text, text, text, text, timestamptz
) FROM public;
REVOKE EXECUTE ON FUNCTION public.rpc_save_own_signup_attribution(
  text, text, text, text, text, timestamptz
) FROM anon;
GRANT EXECUTE ON FUNCTION public.rpc_save_own_signup_attribution(
  text, text, text, text, text, timestamptz
) TO authenticated;
GRANT EXECUTE ON FUNCTION public.rpc_save_own_signup_attribution(
  text, text, text, text, text, timestamptz
) TO service_role;

-- Owner-readable referral summary (code + count only).
CREATE OR REPLACE FUNCTION public.rpc_get_own_referral()
RETURNS TABLE (referral_code text, referral_count integer)
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_uid uuid := auth.uid();
BEGIN
  IF v_uid IS NULL THEN
    RAISE EXCEPTION 'Not authenticated' USING ERRCODE = '42501';
  END IF;

  RETURN QUERY
  SELECT p.referral_code, p.referral_count
  FROM public.profiles p
  WHERE p.id = v_uid;
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_get_own_referral() FROM public;
REVOKE EXECUTE ON FUNCTION public.rpc_get_own_referral() FROM anon;
GRANT EXECUTE ON FUNCTION public.rpc_get_own_referral() TO authenticated;

COMMIT;
