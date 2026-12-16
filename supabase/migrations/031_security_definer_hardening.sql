-- ============================================================
-- Migration 031: Harden SECURITY DEFINER RPCs (advisor lint 0029)
-- ============================================================
-- The seven DEFINER functions callable by `authenticated` already enforce
-- access via auth.uid() or role filters, but several used
-- `SET search_path = public` without `pg_temp`, and fn_provider_detail_level
-- / lookup_provider accepted calls without requiring a signed-in uid.
--
-- This migration:
--   1. Pins search_path = public, pg_temp on all seven.
--   2. Requires auth.uid() IS NOT NULL (and, for detail_level, that the
--      caller is the provider being queried).
--   3. Restates EXECUTE grants (authenticated only; anon revoked).
--
-- Idempotent: CREATE OR REPLACE / DROP+CREATE with same signatures.
-- Does NOT change return shapes used by the app.
-- ============================================================

BEGIN;

-- 1) fn_provider_detail_level — must be called as the provider named in
--    p_provider_user_id (matches how rpc_provider_get_* invoke it with
--    auth.uid()). Prevents authenticated users from probing other
--    providers' share detail levels.
CREATE OR REPLACE FUNCTION public.fn_provider_detail_level(
  p_provider_user_id uuid,
  p_patient_user_id uuid,
  p_resource_type text,
  p_date_from date,
  p_date_to date
) RETURNS text
LANGUAGE plpgsql STABLE SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
BEGIN
  IF auth.uid() IS NULL OR auth.uid() <> p_provider_user_id THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  RETURN (
    SELECT ds.detail_level
    FROM data_shares ds
    JOIN provider_clients pc ON pc.id = ds.provider_client_id
    JOIN provider_profiles pp ON pp.org_id = pc.org_id
    WHERE pp.user_id = p_provider_user_id
      AND pc.patient_user_id = p_patient_user_id
      AND pc.status = 'active'
      AND ds.is_active = true
      AND ds.resource_type = p_resource_type
      AND (ds.date_range_start IS NULL OR ds.date_range_start <= COALESCE(p_date_to, current_date))
      AND (ds.date_range_end IS NULL OR ds.date_range_end >= COALESCE(p_date_from, current_date))
    ORDER BY CASE ds.detail_level
               WHEN 'full' THEN 3
               WHEN 'no_notes' THEN 2
               ELSE 1
             END DESC
    LIMIT 1
  );
END;
$$;

REVOKE ALL ON FUNCTION public.fn_provider_detail_level(uuid, uuid, text, date, date) FROM public;
REVOKE ALL ON FUNCTION public.fn_provider_detail_level(uuid, uuid, text, date, date) FROM anon;
GRANT EXECUTE ON FUNCTION public.fn_provider_detail_level(uuid, uuid, text, date, date) TO authenticated;

-- 2) lookup_provider — require a signed-in caller; still returns only
--    id + display_name for role = provider.
CREATE OR REPLACE FUNCTION public.lookup_provider(p_code uuid)
RETURNS TABLE (id uuid, display_name text)
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
BEGIN
  IF auth.uid() IS NULL THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  RETURN QUERY
    SELECT p.id, p.display_name
    FROM public.profiles p
    WHERE p.id = p_code AND p.role = 'provider';
END;
$$;

REVOKE ALL ON FUNCTION public.lookup_provider(uuid) FROM public;
REVOKE ALL ON FUNCTION public.lookup_provider(uuid) FROM anon;
GRANT EXECUTE ON FUNCTION public.lookup_provider(uuid) TO authenticated;

-- 3) rpc_consume_ai_quota — already uses auth.uid(); pin search_path.
CREATE OR REPLACE FUNCTION public.rpc_consume_ai_quota(
  p_endpoint text,
  p_limit integer
)
RETURNS TABLE (allowed boolean, used integer, quota integer)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_user uuid := auth.uid();
  v_today date := ((now() at time zone 'utc'))::date;
  v_used integer;
BEGIN
  IF v_user IS NULL THEN
    RETURN QUERY SELECT false, 0, p_limit;
    RETURN;
  END IF;

  INSERT INTO public.mindmap_ai_usage AS u (user_id, endpoint, usage_date, used)
  VALUES (v_user, p_endpoint, v_today, 1)
  ON CONFLICT (user_id, endpoint, usage_date)
  DO UPDATE SET used = u.used + 1, updated_at = now()
    WHERE u.used < p_limit
  RETURNING u.used INTO v_used;

  IF v_used IS NULL THEN
    SELECT u.used INTO v_used
    FROM public.mindmap_ai_usage u
    WHERE u.user_id = v_user AND u.endpoint = p_endpoint AND u.usage_date = v_today;
    RETURN QUERY SELECT false, coalesce(v_used, p_limit), p_limit;
  ELSE
    RETURN QUERY SELECT true, v_used, p_limit;
  END IF;
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_consume_ai_quota(text, integer) FROM public;
REVOKE ALL ON FUNCTION public.rpc_consume_ai_quota(text, integer) FROM anon;
GRANT EXECUTE ON FUNCTION public.rpc_consume_ai_quota(text, integer) TO authenticated;

-- 4) rpc_provider_get_entries — pin search_path; keep auth via fn_provider_can_read.
DROP FUNCTION IF EXISTS public.rpc_provider_get_entries(uuid, date, date);

CREATE FUNCTION public.rpc_provider_get_entries(
  p_patient_user_id uuid,
  p_date_from date,
  p_date_to date
) RETURNS TABLE (
  entry_date date,
  sleep_minutes integer,
  sleep_quality integer,
  bed_time time,
  wake_time time,
  hrv integer,
  mood_valence integer,
  anxiety integer,
  depression integer,
  mania integer,
  focus integer,
  productivity integer,
  therapy_minutes integer,
  outside_minutes integer,
  migraine boolean,
  migraine_intensity integer,
  migraine_aura boolean,
  mindmap_score smallint,
  notes text
)
LANGUAGE plpgsql STABLE SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_count  integer;
  v_detail text;
BEGIN
  IF auth.uid() IS NULL THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  IF NOT fn_provider_can_read(auth.uid(), p_patient_user_id, 'entries', p_date_from, p_date_to) THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  v_detail := fn_provider_detail_level(auth.uid(), p_patient_user_id, 'entries', p_date_from, p_date_to);

  IF v_detail IS NULL OR v_detail = 'summary' THEN
    RAISE EXCEPTION 'access_denied_detail_level' USING ERRCODE = '42501';
  END IF;

  RETURN QUERY
    SELECT
      e.entry_date,
      e.sleep_minutes,
      e.sleep_quality,
      e.bed_time,
      e.wake_time,
      e.hrv,
      e.mood_valence,
      e.anxiety,
      e.depression,
      e.mania,
      e.focus,
      e.productivity,
      e.therapy_minutes,
      e.outside_minutes,
      e.migraine,
      e.migraine_intensity,
      e.migraine_aura,
      e.mindmap_score,
      CASE WHEN v_detail = 'full' THEN e.notes ELSE NULL::text END
    FROM mindmap_entries e
    WHERE e.user_id = p_patient_user_id
      AND e.entry_date BETWEEN p_date_from AND p_date_to
      AND e.deleted_at IS NULL
    ORDER BY e.entry_date DESC;

  GET DIAGNOSTICS v_count = ROW_COUNT;
  PERFORM fn_log_provider_access(auth.uid(), p_patient_user_id, 'entries', v_count);
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_provider_get_entries(uuid, date, date) FROM public;
REVOKE ALL ON FUNCTION public.rpc_provider_get_entries(uuid, date, date) FROM anon;
GRANT EXECUTE ON FUNCTION public.rpc_provider_get_entries(uuid, date, date) TO authenticated;

-- 5) rpc_provider_get_insights
DROP FUNCTION IF EXISTS public.rpc_provider_get_insights(uuid, date, date);

CREATE FUNCTION public.rpc_provider_get_insights(
  p_patient_user_id uuid,
  p_date_from date,
  p_date_to date
) RETURNS TABLE (
  insight_type text,
  risk_level text,
  score integer,
  reasons text[],
  signals jsonb,
  summary text,
  computed_at timestamptz
)
LANGUAGE plpgsql STABLE SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_count integer;
BEGIN
  IF auth.uid() IS NULL THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  IF NOT fn_provider_can_read(auth.uid(), p_patient_user_id, 'insights', p_date_from, p_date_to) THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  RETURN QUERY
    SELECT
      i.insight_type,
      i.risk_level,
      i.score,
      i.reasons,
      i.signals,
      i.summary,
      i.computed_at
    FROM mindmap_insights i
    WHERE i.user_id = p_patient_user_id
      AND i.computed_at::date BETWEEN p_date_from AND p_date_to
    ORDER BY i.computed_at DESC;

  GET DIAGNOSTICS v_count = ROW_COUNT;
  PERFORM fn_log_provider_access(auth.uid(), p_patient_user_id, 'insights', v_count);
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_provider_get_insights(uuid, date, date) FROM public;
REVOKE ALL ON FUNCTION public.rpc_provider_get_insights(uuid, date, date) FROM anon;
GRANT EXECUTE ON FUNCTION public.rpc_provider_get_insights(uuid, date, date) TO authenticated;

-- 6) rpc_provider_get_journal_metadata — metadata only, never content
CREATE OR REPLACE FUNCTION public.rpc_provider_get_journal_metadata(
  p_patient_user_id uuid,
  p_date_from date,
  p_date_to date
) RETURNS TABLE (
  id uuid,
  entry_date date,
  entry_time time,
  title text,
  mood_tags text[],
  created_at timestamptz
)
LANGUAGE plpgsql STABLE SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  v_count integer;
BEGIN
  IF auth.uid() IS NULL THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  IF NOT fn_provider_can_read(auth.uid(), p_patient_user_id, 'journal', p_date_from, p_date_to) THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  RETURN QUERY
    SELECT
      j.id,
      j.entry_date,
      j.entry_time,
      j.title,
      j.mood_tags,
      j.created_at
    FROM mindmap_journal_entries j
    WHERE j.user_id = p_patient_user_id
      AND j.entry_date BETWEEN p_date_from AND p_date_to
      AND j.deleted_at IS NULL
    ORDER BY j.entry_date DESC, j.entry_time DESC;

  GET DIAGNOSTICS v_count = ROW_COUNT;
  PERFORM fn_log_provider_access(auth.uid(), p_patient_user_id, 'journal', v_count);
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_provider_get_journal_metadata(uuid, date, date) FROM public;
REVOKE ALL ON FUNCTION public.rpc_provider_get_journal_metadata(uuid, date, date) FROM anon;
GRANT EXECUTE ON FUNCTION public.rpc_provider_get_journal_metadata(uuid, date, date) TO authenticated;

-- 7) rpc_provider_get_patient_profiles
CREATE OR REPLACE FUNCTION public.rpc_provider_get_patient_profiles(
  p_patient_ids uuid[]
) RETURNS TABLE (id uuid, display_name text)
LANGUAGE plpgsql STABLE SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
BEGIN
  IF auth.uid() IS NULL THEN
    RAISE EXCEPTION 'access_denied' USING ERRCODE = '42501';
  END IF;

  RETURN QUERY
    SELECT p.id, p.display_name
    FROM profiles p
    WHERE p.id = ANY(p_patient_ids)
      AND EXISTS (
        SELECT 1
        FROM mindmap_provider_access pa
        WHERE pa.provider_user_id = auth.uid()
          AND pa.patient_user_id = p.id
          AND pa.revoked_at IS NULL
      );
END;
$$;

REVOKE ALL ON FUNCTION public.rpc_provider_get_patient_profiles(uuid[]) FROM public;
REVOKE ALL ON FUNCTION public.rpc_provider_get_patient_profiles(uuid[]) FROM anon;
GRANT EXECUTE ON FUNCTION public.rpc_provider_get_patient_profiles(uuid[]) TO authenticated;

COMMIT;
