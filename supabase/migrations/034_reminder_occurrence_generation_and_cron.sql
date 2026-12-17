-- ============================================================
-- Migration 034: reminder occurrence generation + Vault cron
-- ============================================================
-- NOT YET APPLIED TO PRODUCTION.
-- Owner applies this after creating Vault secret `cron_secret`
-- and deploying the improved send-reminder edge function.
--
-- Never hardcode bearer tokens. Cron Authorization is always:
--   'Bearer ' || (select decrypted_secret from vault.decrypted_secrets
--                 where name = 'cron_secret')
--
-- Also removes legacy production cron jobs `send-reminder-job` and
-- `generate-insight-job` (hardcoded bearers) before scheduling replacements.
--
-- Defines public.cron_secret_matches(text) so edge functions can accept a
-- Vault-matched bearer when Edge env CRON_SECRET is out of sync (idempotent
-- CREATE OR REPLACE if the function already exists in production).
-- ============================================================

BEGIN;

-- ─── 1) Occurrence retry / claim columns ───────────────────────────────────

ALTER TABLE public.reminder_occurrences
  DROP CONSTRAINT IF EXISTS reminder_occurrences_status_check;

ALTER TABLE public.reminder_occurrences
  ADD CONSTRAINT reminder_occurrences_status_check
  CHECK (status IN (
    'pending',
    'processing',
    'triggered',
    'completed',
    'skipped',
    'missed',
    'failed',
    'cancelled'
  ));

ALTER TABLE public.reminder_occurrences
  ADD COLUMN IF NOT EXISTS attempt_count integer NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS last_attempt_at timestamptz,
  ADD COLUMN IF NOT EXISTS processing_started_at timestamptz,
  ADD COLUMN IF NOT EXISTS last_error text;

COMMENT ON COLUMN public.reminder_occurrences.processing_started_at IS
  'Set when a worker claims the row; stale claims older than ~5 minutes are reclaimable.';

-- ─── 2) Timezone-aware occurrence generator ────────────────────────────────
-- days_of_week convention matches Capacitor / the app: 1=Sunday … 7=Saturday.
-- NULL days_of_week means every day.
-- Wall-clock local times are converted with AT TIME ZONE so DST is correct.

CREATE OR REPLACE FUNCTION public.generate_reminder_occurrences(
  horizon_hours integer DEFAULT 48
)
RETURNS integer
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
  r RECORD;
  tz text;
  horizon interval;
  local_today date;
  d date;
  dow int;          -- 1=Sun … 7=Sat
  local_ts timestamp;
  scheduled timestamptz;
  inserted int := 0;
  next_at timestamptz;
  time_parts text[];
  hh int;
  mm int;
  ss int;
BEGIN
  IF horizon_hours IS NULL OR horizon_hours < 1 OR horizon_hours > 168 THEN
    RAISE EXCEPTION 'horizon_hours must be between 1 and 168';
  END IF;

  horizon := make_interval(hours => horizon_hours);

  -- Drop pending/processing rows for inactive reminders (schedule edits are
  -- cancelled from the app; this catches deactivate-without-app and drift).
  UPDATE public.reminder_occurrences ro
  SET status = 'cancelled',
      processing_started_at = NULL,
      last_error = coalesce(ro.last_error, 'reminder inactive')
  FROM public.mindmap_reminders mr
  WHERE ro.reminder_id = mr.id
    AND mr.is_active = false
    AND ro.status IN ('pending', 'processing');

  FOR r IN
    SELECT
      mr.id AS reminder_id,
      mr.user_id,
      mr.reminder_time,
      mr.days_of_week,
      coalesce(nullif(trim(p.timezone), ''), 'America/New_York') AS timezone
    FROM public.mindmap_reminders mr
    LEFT JOIN public.profiles p ON p.id = mr.user_id
    WHERE mr.is_active = true
  LOOP
    tz := r.timezone;
    -- Validate timezone; fall back if invalid.
    BEGIN
      PERFORM now() AT TIME ZONE tz;
    EXCEPTION WHEN others THEN
      tz := 'America/New_York';
    END;

    time_parts := string_to_array(r.reminder_time::text, ':');
    hh := coalesce(time_parts[1]::int, 0);
    mm := coalesce(time_parts[2]::int, 0);
    ss := coalesce(split_part(coalesce(time_parts[3], '0'), '.', 1)::int, 0);

    local_today := (now() AT TIME ZONE tz)::date;
    next_at := NULL;

    -- Cover yesterday (late cron) through horizon+1 days of local calendar.
    FOR d IN
      SELECT generate_series(
        local_today - 1,
        local_today + ((horizon_hours / 24) + 2),
        interval '1 day'
      )::date
    LOOP
      -- PostgreSQL DOW: 0=Sunday … 6=Saturday → our 1…7
      dow := extract(dow FROM d)::int + 1;

      IF r.days_of_week IS NOT NULL
         AND cardinality(r.days_of_week) > 0
         AND NOT (dow = ANY (r.days_of_week)) THEN
        CONTINUE;
      END IF;

      local_ts := d + make_time(hh, mm, ss);
      -- Interpret wall time in the user's zone → absolute timestamptz.
      scheduled := local_ts AT TIME ZONE tz;

      IF scheduled < now() - interval '15 minutes' THEN
        CONTINUE;
      END IF;
      IF scheduled > now() + horizon THEN
        CONTINUE;
      END IF;

      INSERT INTO public.reminder_occurrences (
        reminder_id, user_id, scheduled_for, status
      ) VALUES (
        r.reminder_id, r.user_id, scheduled, 'pending'
      )
      ON CONFLICT (reminder_id, scheduled_for) DO NOTHING;

      IF FOUND THEN
        inserted := inserted + 1;
      END IF;

      IF scheduled >= now() AND (next_at IS NULL OR scheduled < next_at) THEN
        next_at := scheduled;
      END IF;
    END LOOP;

    -- Also compute the next future trigger beyond the horizon for next_trigger_at.
    IF next_at IS NULL THEN
      FOR d IN
        SELECT generate_series(
          local_today,
          local_today + 14,
          interval '1 day'
        )::date
      LOOP
        dow := extract(dow FROM d)::int + 1;
        IF r.days_of_week IS NOT NULL
           AND cardinality(r.days_of_week) > 0
           AND NOT (dow = ANY (r.days_of_week)) THEN
          CONTINUE;
        END IF;
        local_ts := d + make_time(hh, mm, ss);
        scheduled := local_ts AT TIME ZONE tz;
        IF scheduled >= now() THEN
          next_at := scheduled;
          EXIT;
        END IF;
      END LOOP;
    END IF;

    UPDATE public.mindmap_reminders
    SET next_trigger_at = next_at,
        updated_at = now()
    WHERE id = r.reminder_id;
  END LOOP;

  RETURN inserted;
END;
$$;

-- SECURITY DEFINER: pin search_path; callable only by service_role (and
-- owners/superusers). Not executable by anon or authenticated.
REVOKE ALL ON FUNCTION public.generate_reminder_occurrences(integer) FROM PUBLIC;
REVOKE ALL ON FUNCTION public.generate_reminder_occurrences(integer) FROM anon, authenticated;
GRANT EXECUTE ON FUNCTION public.generate_reminder_occurrences(integer) TO service_role;

COMMENT ON FUNCTION public.generate_reminder_occurrences(integer) IS
  'Idempotently inserts pending reminder_occurrences for active reminders over a horizon; updates next_trigger_at. DST-safe via AT TIME ZONE. SECURITY DEFINER; service_role only.';

-- ─── 2b) Vault cron secret matcher (edge function auth fallback) ────────────
-- Idempotent: CREATE OR REPLACE. Safe if production already has this function
-- (deployed ahead of 034 so cron keep working when Edge CRON_SECRET drifts).

CREATE OR REPLACE FUNCTION public.cron_secret_matches(candidate text)
RETURNS boolean
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
  SELECT
    candidate IS NOT NULL
    AND length(candidate) > 0
    AND EXISTS (
      SELECT 1
      FROM vault.decrypted_secrets
      WHERE name = 'cron_secret'
        AND decrypted_secret = candidate
    );
$$;

REVOKE ALL ON FUNCTION public.cron_secret_matches(text) FROM PUBLIC;
REVOKE ALL ON FUNCTION public.cron_secret_matches(text) FROM anon, authenticated;
GRANT EXECUTE ON FUNCTION public.cron_secret_matches(text) TO service_role;

COMMENT ON FUNCTION public.cron_secret_matches(text) IS
  'True when candidate is non-empty and equals vault.decrypted_secrets cron_secret. SECURITY DEFINER; service_role only. Used by edge cron auth when env CRON_SECRET is out of sync.';

-- ─── 3) pg_cron jobs (Vault bearer — no hardcoded secrets) ─────────────────
-- Project ref zunpccwjghwpiljwwjpv matches production MindMap+_Backend.
-- If the project URL changes, edit the URLs below before applying.
--
-- Production already has legacy jobs under different names with hardcoded
-- bearers: `send-reminder-job` (every minute) and `generate-insight-job`
-- (daily 06:00 UTC). Those MUST be removed before scheduling replacements
-- or invocations (and the old bearer) will double.
--
-- When vault `cron_secret` is missing: still remove legacy/URL-matching HTTP
-- jobs (leaving hardcoded-bearer crons running is worse), skip scheduling the
-- new Vault HTTP jobs, and still schedule the SQL occurrence generator.
-- Re-run this DO block after creating `cron_secret` to attach HTTP crons.

DO $$
DECLARE
  project_url text := 'https://zunpccwjghwpiljwwjpv.supabase.co';
  cron_bearer text;
  job record;
  removed int := 0;
BEGIN
  -- Always clean up first: legacy names, this migration's names (re-apply),
  -- and any job whose command hits the reminder/insight function URLs.
  FOR job IN
    SELECT jobid, jobname, command
    FROM cron.job
    WHERE jobname IN (
        -- Legacy production names (hardcoded bearer)
        'send-reminder-job',
        'generate-insight-job',
        -- Names introduced by this migration
        'send-reminder-every-minute',
        'generate-insight-daily',
        'generate-reminder-occurrences-hourly'
      )
      OR command ILIKE '%/functions/v1/send-reminder%'
      OR command ILIKE '%/functions/v1/generate-insight%'
  LOOP
    PERFORM cron.unschedule(job.jobid);
    removed := removed + 1;
    RAISE NOTICE '034: unscheduled cron job % (id=%)', job.jobname, job.jobid;
  END LOOP;

  IF removed > 0 THEN
    RAISE NOTICE '034: removed % prior reminder/insight cron job(s)', removed;
  END IF;

  SELECT decrypted_secret INTO cron_bearer
  FROM vault.decrypted_secrets
  WHERE name = 'cron_secret'
  LIMIT 1;

  IF cron_bearer IS NULL OR length(trim(cron_bearer)) = 0 THEN
    RAISE NOTICE
      '034: vault secret cron_secret is missing — legacy HTTP crons were removed; new Vault HTTP jobs NOT scheduled. Create cron_secret, then re-run the cron section of this migration (or re-apply 034). SQL occurrence generator will still be scheduled.';
  ELSE
    PERFORM cron.schedule(
      'send-reminder-every-minute',
      '* * * * *',
      format(
        $cmd$
        SELECT net.http_post(
          url := %L,
          headers := jsonb_build_object(
            'Content-Type', 'application/json',
            'Authorization', 'Bearer ' || (
              SELECT decrypted_secret FROM vault.decrypted_secrets WHERE name = 'cron_secret' LIMIT 1
            )
          ),
          body := '{}'::jsonb
        );
        $cmd$,
        project_url || '/functions/v1/send-reminder'
      )
    );

    PERFORM cron.schedule(
      'generate-insight-daily',
      '0 6 * * *',
      format(
        $cmd$
        SELECT net.http_post(
          url := %L,
          headers := jsonb_build_object(
            'Content-Type', 'application/json',
            'Authorization', 'Bearer ' || (
              SELECT decrypted_secret FROM vault.decrypted_secrets WHERE name = 'cron_secret' LIMIT 1
            )
          ),
          body := '{}'::jsonb
        );
        $cmd$,
        project_url || '/functions/v1/generate-insight'
      )
    );
  END IF;

  -- Occurrence generation is SQL-only (no HTTP secret needed).
  PERFORM cron.schedule(
    'generate-reminder-occurrences-hourly',
    '5 * * * *',
    $cmd$SELECT public.generate_reminder_occurrences(48);$cmd$
  );
END;
$$;

COMMIT;
