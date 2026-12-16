-- ============================================================
-- Migration 033: Beta admissions (close Auth signup bypass)
-- ============================================================
-- M1.1 invite gate is enforced in Next.js, but the public anon key can
-- still call supabase.auth.signUp directly. This table records who was
-- admitted through our gated path (or grandfathered). When
-- INVITE_GATE_ENABLED=true, the (app) layout requires an admissions row.
--
-- Idempotent. Backfills every existing auth.users row as 'legacy'.
-- ============================================================

BEGIN;

CREATE TABLE IF NOT EXISTS public.mindmap_beta_admissions (
  user_id uuid PRIMARY KEY REFERENCES auth.users (id) ON DELETE CASCADE,
  via text NOT NULL
    CHECK (via IN ('invite', 'waitlist_approved', 'gate_off', 'legacy')),
  invite_code_id uuid REFERENCES public.mindmap_invite_codes (id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

COMMENT ON TABLE public.mindmap_beta_admissions IS
  'Private-beta admission record. Required for (app) access when INVITE_GATE_ENABLED.';

CREATE INDEX IF NOT EXISTS idx_mindmap_beta_admissions_via
  ON public.mindmap_beta_admissions (via);

ALTER TABLE public.mindmap_beta_admissions ENABLE ROW LEVEL SECURITY;

-- Users may read their own admission (UI messaging); writes are service-role only.
DROP POLICY IF EXISTS beta_admissions_owner_read ON public.mindmap_beta_admissions;
CREATE POLICY beta_admissions_owner_read
  ON public.mindmap_beta_admissions
  FOR SELECT
  USING (auth.uid() = user_id);

-- Grandfather everyone already in Auth so flipping the gate on does not lock
-- existing testers out.
INSERT INTO public.mindmap_beta_admissions (user_id, via)
SELECT u.id, 'legacy'
FROM auth.users u
ON CONFLICT (user_id) DO NOTHING;

-- Service-role helper used by the Next.js signup action after a successful
-- gated (or open) signup.
CREATE OR REPLACE FUNCTION public.admin_record_beta_admission(
  p_user_id uuid,
  p_via text,
  p_invite_code_id uuid DEFAULT NULL
)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
BEGIN
  IF current_user NOT IN ('postgres', 'supabase_admin', 'service_role')
     AND coalesce(auth.role(), '') <> 'service_role' THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  IF p_via NOT IN ('invite', 'waitlist_approved', 'gate_off', 'legacy') THEN
    RAISE EXCEPTION 'invalid_via';
  END IF;

  INSERT INTO public.mindmap_beta_admissions (user_id, via, invite_code_id)
  VALUES (p_user_id, p_via, p_invite_code_id)
  ON CONFLICT (user_id) DO NOTHING;
END;
$$;

REVOKE ALL ON FUNCTION public.admin_record_beta_admission(uuid, text, uuid) FROM public;
REVOKE ALL ON FUNCTION public.admin_record_beta_admission(uuid, text, uuid) FROM anon, authenticated;
GRANT EXECUTE ON FUNCTION public.admin_record_beta_admission(uuid, text, uuid) TO service_role;

COMMIT;
