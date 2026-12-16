-- ============================================================
-- Migration 032: Waitlist + invite codes for private beta (M1.1)
-- ============================================================
-- Public landing captures waitlist interest; account signup is gated
-- behind a valid invite code OR an approved waitlist email when the
-- app sets INVITE_GATE_ENABLED=true (enforced in Next.js, not DB).
--
-- Tables:
--   mindmap_waitlist      — email + optional condition interest + consent
--   mindmap_invite_codes  — opaque codes (one-shot or multi-use)
--
-- Rate limiting: rpc_join_waitlist refuses >5 inserts / hour / email
-- (normalized) and >20 inserts / hour / client IP fingerprint.
--
-- Admin helpers (service-role EXECUTE only):
--   admin_approve_waitlist(email) → creates/returns invite code
--   admin_create_invite_code(email?, max_uses, expires_at)
--
-- Idempotent: IF NOT EXISTS / CREATE OR REPLACE / DROP POLICY IF EXISTS.
-- ============================================================

BEGIN;

-- ── Waitlist ──────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS public.mindmap_waitlist (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  email text NOT NULL,
  email_normalized text NOT NULL,
  condition_interest text,
  consent_contact boolean NOT NULL DEFAULT false,
  status text NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending', 'approved', 'rejected')),
  invite_code_id uuid,
  client_fingerprint text,
  created_at timestamptz NOT NULL DEFAULT now(),
  approved_at timestamptz,
  notes text
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_mindmap_waitlist_email_normalized
  ON public.mindmap_waitlist (email_normalized);

CREATE INDEX IF NOT EXISTS idx_mindmap_waitlist_status
  ON public.mindmap_waitlist (status);

CREATE INDEX IF NOT EXISTS idx_mindmap_waitlist_created
  ON public.mindmap_waitlist (created_at DESC);

COMMENT ON TABLE public.mindmap_waitlist IS
  'Private-beta waitlist. Public insert via rpc_join_waitlist only.';

-- ── Invite codes ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS public.mindmap_invite_codes (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  code text NOT NULL,
  code_normalized text NOT NULL,
  email_normalized text,                 -- optional: bind code to one email
  max_uses integer NOT NULL DEFAULT 1 CHECK (max_uses >= 1),
  use_count integer NOT NULL DEFAULT 0 CHECK (use_count >= 0),
  expires_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  revoked_at timestamptz,
  created_by text DEFAULT 'admin',
  CONSTRAINT invite_code_uses_ok CHECK (use_count <= max_uses)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_mindmap_invite_codes_normalized
  ON public.mindmap_invite_codes (code_normalized);

CREATE INDEX IF NOT EXISTS idx_mindmap_invite_codes_email
  ON public.mindmap_invite_codes (email_normalized)
  WHERE email_normalized IS NOT NULL;

COMMENT ON TABLE public.mindmap_invite_codes IS
  'Invite codes for gated signup. Consumed via rpc_consume_invite_code.';

-- FK from waitlist → invite (added after invite table exists)
DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint WHERE conname = 'mindmap_waitlist_invite_code_id_fkey'
  ) THEN
    ALTER TABLE public.mindmap_waitlist
      ADD CONSTRAINT mindmap_waitlist_invite_code_id_fkey
      FOREIGN KEY (invite_code_id) REFERENCES public.mindmap_invite_codes (id)
      ON DELETE SET NULL;
  END IF;
END $$;

-- ── RLS ───────────────────────────────────────────────────────────────────
ALTER TABLE public.mindmap_waitlist ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mindmap_invite_codes ENABLE ROW LEVEL SECURITY;

-- No direct client policies: all public writes go through SECURITY DEFINER
-- RPCs. Authenticated users cannot browse the waitlist or mint codes.
DROP POLICY IF EXISTS mindmap_waitlist_no_direct ON public.mindmap_waitlist;
DROP POLICY IF EXISTS mindmap_invite_codes_no_direct ON public.mindmap_invite_codes;

-- Explicit deny-all for authenticated (defense in depth; RLS default deny
-- already blocks, but documenting intent).
-- (No SELECT/INSERT/UPDATE/DELETE policies = no access for anon/auth.)

-- ── Helpers ───────────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION public._normalize_email(p_email text)
RETURNS text
LANGUAGE sql
IMMUTABLE
SET search_path = public, pg_temp
AS $$
  SELECT lower(trim(p_email));
$$;

REVOKE ALL ON FUNCTION public._normalize_email(text) FROM public;
REVOKE ALL ON FUNCTION public._normalize_email(text) FROM anon, authenticated;

CREATE OR REPLACE FUNCTION public._generate_invite_code()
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

REVOKE ALL ON FUNCTION public._generate_invite_code() FROM public;
REVOKE ALL ON FUNCTION public._generate_invite_code() FROM anon, authenticated;

-- ── Public: join waitlist (rate-limited) ──────────────────────────────────
CREATE OR REPLACE FUNCTION public.rpc_join_waitlist(
  p_email text,
  p_condition_interest text DEFAULT NULL,
  p_consent_contact boolean DEFAULT false,
  p_client_fingerprint text DEFAULT NULL
)
RETURNS TABLE (ok boolean, message text)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_email text;
  v_norm text;
  v_fp text;
  v_email_count integer;
  v_fp_count integer;
  v_interest text;
BEGIN
  v_email := trim(p_email);
  v_norm := public._normalize_email(v_email);
  v_fp := nullif(trim(coalesce(p_client_fingerprint, '')), '');
  v_interest := nullif(trim(coalesce(p_condition_interest, '')), '');

  IF v_norm IS NULL OR v_norm = '' OR position('@' in v_norm) = 0 THEN
    RETURN QUERY SELECT false, 'Enter a valid email address.';
    RETURN;
  END IF;

  IF p_consent_contact IS NOT TRUE THEN
    RETURN QUERY SELECT false, 'Consent to be contacted is required.';
    RETURN;
  END IF;

  -- Per-email rate: 5 submissions / rolling hour (including duplicates).
  SELECT count(*) INTO v_email_count
  FROM public.mindmap_waitlist w
  WHERE w.email_normalized = v_norm
    AND w.created_at > now() - interval '1 hour';

  -- Soft: unique email means re-submit of same address updates, so count
  -- pending rows created recently is usually 0 or 1. Also rate by IP/fp.
  IF v_fp IS NOT NULL THEN
    SELECT count(*) INTO v_fp_count
    FROM public.mindmap_waitlist w
    WHERE w.client_fingerprint = v_fp
      AND w.created_at > now() - interval '1 hour';
    IF v_fp_count >= 20 THEN
      RETURN QUERY SELECT false, 'Too many requests. Try again later.';
      RETURN;
    END IF;
  END IF;

  -- If already on the list, acknowledge without leaking status details.
  IF EXISTS (
    SELECT 1 FROM public.mindmap_waitlist w WHERE w.email_normalized = v_norm
  ) THEN
    -- Still count as a "touch" for abuse if they hammer; reject floods.
    IF v_email_count >= 5 THEN
      RETURN QUERY SELECT false, 'Too many requests. Try again later.';
      RETURN;
    END IF;
    -- Touch updated_at equivalent: insert a no-op by refreshing consent only
    UPDATE public.mindmap_waitlist
       SET consent_contact = true,
           condition_interest = COALESCE(v_interest, condition_interest)
     WHERE email_normalized = v_norm;
    RETURN QUERY SELECT true, 'You are already on the waitlist. We will email you when a spot opens.';
    RETURN;
  END IF;

  INSERT INTO public.mindmap_waitlist (
    email, email_normalized, condition_interest, consent_contact, client_fingerprint
  ) VALUES (
    v_email, v_norm, v_interest, true, v_fp
  );

  RETURN QUERY SELECT true, 'Thanks — you are on the waitlist. We will email you when a spot opens.';
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_join_waitlist(text, text, boolean, text) FROM public;
GRANT EXECUTE ON FUNCTION public.rpc_join_waitlist(text, text, boolean, text) TO anon, authenticated;

-- ── Public/authenticated: validate + consume invite at signup ─────────────
CREATE OR REPLACE FUNCTION public.rpc_consume_invite_code(
  p_code text,
  p_email text DEFAULT NULL
)
RETURNS TABLE (ok boolean, message text, invite_id uuid)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_code text;
  v_norm text;
  v_email_norm text;
  v_row public.mindmap_invite_codes%ROWTYPE;
BEGIN
  v_code := upper(trim(coalesce(p_code, '')));
  v_norm := v_code;
  v_email_norm := CASE
    WHEN p_email IS NULL OR trim(p_email) = '' THEN NULL
    ELSE public._normalize_email(p_email)
  END;

  IF v_norm = '' THEN
    RETURN QUERY SELECT false, 'Invite code is required.', NULL::uuid;
    RETURN;
  END IF;

  SELECT * INTO v_row
  FROM public.mindmap_invite_codes c
  WHERE c.code_normalized = v_norm
  FOR UPDATE;

  IF NOT FOUND THEN
    RETURN QUERY SELECT false, 'That invite code is not valid.', NULL::uuid;
    RETURN;
  END IF;

  IF v_row.revoked_at IS NOT NULL THEN
    RETURN QUERY SELECT false, 'That invite code has been revoked.', NULL::uuid;
    RETURN;
  END IF;

  IF v_row.expires_at IS NOT NULL AND v_row.expires_at < now() THEN
    RETURN QUERY SELECT false, 'That invite code has expired.', NULL::uuid;
    RETURN;
  END IF;

  IF v_row.use_count >= v_row.max_uses THEN
    RETURN QUERY SELECT false, 'That invite code has already been used.', NULL::uuid;
    RETURN;
  END IF;

  IF v_row.email_normalized IS NOT NULL
     AND v_email_norm IS NOT NULL
     AND v_row.email_normalized <> v_email_norm THEN
    RETURN QUERY SELECT false, 'That invite code is not valid for this email.', NULL::uuid;
    RETURN;
  END IF;

  -- Also allow approved waitlist emails without a separate code row consumption
  -- when the code is bound to them — already handled by email_normalized check.

  UPDATE public.mindmap_invite_codes
     SET use_count = use_count + 1
   WHERE id = v_row.id;

  RETURN QUERY SELECT true, 'Invite accepted.', v_row.id;
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_consume_invite_code(text, text) FROM public;
GRANT EXECUTE ON FUNCTION public.rpc_consume_invite_code(text, text) TO anon, authenticated;

-- Check without consuming (signup UI pre-validation). Does not increment use_count.
CREATE OR REPLACE FUNCTION public.rpc_validate_invite_code(
  p_code text,
  p_email text DEFAULT NULL
)
RETURNS TABLE (ok boolean, message text)
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_norm text;
  v_email_norm text;
  v_row public.mindmap_invite_codes%ROWTYPE;
BEGIN
  v_norm := upper(trim(coalesce(p_code, '')));
  v_email_norm := CASE
    WHEN p_email IS NULL OR trim(p_email) = '' THEN NULL
    ELSE public._normalize_email(p_email)
  END;

  IF v_norm = '' THEN
    RETURN QUERY SELECT false, 'Invite code is required.';
    RETURN;
  END IF;

  SELECT * INTO v_row
  FROM public.mindmap_invite_codes c
  WHERE c.code_normalized = v_norm;

  IF NOT FOUND
     OR v_row.revoked_at IS NOT NULL
     OR (v_row.expires_at IS NOT NULL AND v_row.expires_at < now())
     OR v_row.use_count >= v_row.max_uses THEN
    RETURN QUERY SELECT false, 'That invite code is not valid.';
    RETURN;
  END IF;

  IF v_row.email_normalized IS NOT NULL
     AND v_email_norm IS NOT NULL
     AND v_row.email_normalized <> v_email_norm THEN
    RETURN QUERY SELECT false, 'That invite code is not valid for this email.';
    RETURN;
  END IF;

  RETURN QUERY SELECT true, 'Invite code looks good.';
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_validate_invite_code(text, text) FROM public;
GRANT EXECUTE ON FUNCTION public.rpc_validate_invite_code(text, text) TO anon, authenticated;

-- Allow approved waitlist email to sign up without a separate code (optional path).
CREATE OR REPLACE FUNCTION public.rpc_waitlist_email_approved(p_email text)
RETURNS boolean
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_norm text;
BEGIN
  v_norm := public._normalize_email(p_email);
  IF v_norm IS NULL OR v_norm = '' THEN
    RETURN false;
  END IF;
  RETURN EXISTS (
    SELECT 1 FROM public.mindmap_waitlist w
    WHERE w.email_normalized = v_norm AND w.status = 'approved'
  );
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_waitlist_email_approved(text) FROM public;
GRANT EXECUTE ON FUNCTION public.rpc_waitlist_email_approved(text) TO anon, authenticated;

-- ── Admin (service role only) ─────────────────────────────────────────────
CREATE OR REPLACE FUNCTION public.admin_create_invite_code(
  p_email text DEFAULT NULL,
  p_max_uses integer DEFAULT 1,
  p_expires_at timestamptz DEFAULT NULL
)
RETURNS text
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_code text;
  v_norm text;
  v_email_norm text;
  v_tries integer := 0;
BEGIN
  -- Defense: only the service_role JWT (or postgres) should call this.
  -- PostgREST sets request.jwt.claim.role; SQL Editor runs as postgres.
  IF current_user NOT IN ('postgres', 'supabase_admin', 'service_role')
     AND coalesce(auth.role(), '') <> 'service_role' THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  v_email_norm := CASE
    WHEN p_email IS NULL OR trim(p_email) = '' THEN NULL
    ELSE public._normalize_email(p_email)
  END;

  LOOP
    v_code := public._generate_invite_code();
    v_norm := v_code;
    BEGIN
      INSERT INTO public.mindmap_invite_codes (
        code, code_normalized, email_normalized, max_uses, expires_at
      ) VALUES (
        v_code, v_norm, v_email_norm, GREATEST(1, coalesce(p_max_uses, 1)), p_expires_at
      );
      RETURN v_code;
    EXCEPTION WHEN unique_violation THEN
      v_tries := v_tries + 1;
      IF v_tries > 10 THEN
        RAISE EXCEPTION 'could_not_mint_unique_invite_code';
      END IF;
    END;
  END LOOP;
END;
$$;

REVOKE ALL ON FUNCTION public.admin_create_invite_code(text, integer, timestamptz) FROM public;
REVOKE ALL ON FUNCTION public.admin_create_invite_code(text, integer, timestamptz) FROM anon, authenticated;
-- service_role inherits from postgres-style grants on managed Supabase;
-- explicit grant for clarity when using the service key via RPC:
GRANT EXECUTE ON FUNCTION public.admin_create_invite_code(text, integer, timestamptz) TO service_role;

CREATE OR REPLACE FUNCTION public.admin_approve_waitlist(p_email text)
RETURNS text
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_norm text;
  v_code text;
  v_invite_id uuid;
  v_row public.mindmap_waitlist%ROWTYPE;
BEGIN
  IF current_user NOT IN ('postgres', 'supabase_admin', 'service_role')
     AND coalesce(auth.role(), '') <> 'service_role' THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  v_norm := public._normalize_email(p_email);
  IF v_norm IS NULL OR v_norm = '' THEN
    RAISE EXCEPTION 'invalid_email';
  END IF;

  SELECT * INTO v_row
  FROM public.mindmap_waitlist w
  WHERE w.email_normalized = v_norm
  FOR UPDATE;

  IF NOT FOUND THEN
    INSERT INTO public.mindmap_waitlist (
      email, email_normalized, consent_contact, status, approved_at
    ) VALUES (
      trim(p_email), v_norm, true, 'approved', now()
    )
    RETURNING * INTO v_row;
  END IF;

  v_code := public.admin_create_invite_code(v_row.email, 1, now() + interval '30 days');

  SELECT id INTO v_invite_id
  FROM public.mindmap_invite_codes
  WHERE code_normalized = upper(v_code);

  UPDATE public.mindmap_waitlist
     SET status = 'approved',
         approved_at = now(),
         invite_code_id = v_invite_id
   WHERE id = v_row.id;

  RETURN v_code;
END;
$$;

REVOKE ALL ON FUNCTION public.admin_approve_waitlist(text) FROM public;
REVOKE ALL ON FUNCTION public.admin_approve_waitlist(text) FROM anon, authenticated;
GRANT EXECUTE ON FUNCTION public.admin_approve_waitlist(text) TO service_role;

COMMIT;
