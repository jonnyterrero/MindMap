-- ============================================================
-- Migration 037: mindmap_entries index cleanup + hot RLS wrap (M2.6)
-- ============================================================
-- 1) Drop duplicate unique constraints / redundant indexes on
--    mindmap_entries(user_id, entry_date*). Keep a single UNIQUE constraint.
-- 2) Re-create hot owner RLS policies with `(select auth.uid())` so Postgres
--    evaluates auth.uid() once per query instead of per row. Access control
--    semantics are unchanged.
--
-- Fully idempotent (IF EXISTS / DROP POLICY IF EXISTS).
-- ============================================================

BEGIN;

-- ------------------------------------------------------------
-- 1) Duplicate index / unique-constraint cleanup on mindmap_entries
-- ------------------------------------------------------------
-- Historical duplicates (advisor: ~4 overlapping indexes on user+date):
--   * uq_entries_user_date           (001_production_hardening)
--   * mindmap_entries_user_date_uq   (003_rls_indexes_triggers)
--   * idx_entries_user_date_desc     (001)
--   * idx_entries_user_date          (003)
-- Prefer the 003 constraint name; drop the rest. The UNIQUE constraint's
-- backing index is enough for equality lookups and ORDER BY entry_date DESC
-- (Postgres can backward-scan).

DO $$
BEGIN
  IF EXISTS (
    SELECT 1
    FROM pg_constraint
    WHERE conname = 'mindmap_entries_user_date_uq'
      AND conrelid = 'public.mindmap_entries'::regclass
  ) THEN
    ALTER TABLE public.mindmap_entries
      DROP CONSTRAINT IF EXISTS uq_entries_user_date;
  ELSIF EXISTS (
    SELECT 1
    FROM pg_constraint
    WHERE conname = 'uq_entries_user_date'
      AND conrelid = 'public.mindmap_entries'::regclass
  ) THEN
    ALTER TABLE public.mindmap_entries
      DROP CONSTRAINT uq_entries_user_date;
    ALTER TABLE public.mindmap_entries
      ADD CONSTRAINT mindmap_entries_user_date_uq UNIQUE (user_id, entry_date);
  ELSE
    ALTER TABLE public.mindmap_entries
      ADD CONSTRAINT mindmap_entries_user_date_uq UNIQUE (user_id, entry_date);
  END IF;
END $$;

DROP INDEX IF EXISTS public.idx_entries_user_date;
DROP INDEX IF EXISTS public.idx_entries_user_date_desc;

-- ------------------------------------------------------------
-- 2) Hot RLS policies: wrap auth.uid() as (select auth.uid())
-- ------------------------------------------------------------

-- profiles
DROP POLICY IF EXISTS "Users manage own profile" ON public.profiles;
CREATE POLICY "Users manage own profile"
  ON public.profiles FOR ALL
  USING ((select auth.uid()) = id)
  WITH CHECK ((select auth.uid()) = id);

-- mindmap_entries
DROP POLICY IF EXISTS "Users manage own entries" ON public.mindmap_entries;
CREATE POLICY "Users manage own entries"
  ON public.mindmap_entries FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

DROP POLICY IF EXISTS entries_provider_read ON public.mindmap_entries;
CREATE POLICY entries_provider_read
  ON public.mindmap_entries FOR SELECT
  USING (
    EXISTS (
      SELECT 1 FROM public.mindmap_provider_access pa
      WHERE pa.provider_user_id = (select auth.uid())
        AND pa.patient_user_id = mindmap_entries.user_id
        AND pa.revoked_at IS NULL
        AND (pa.permissions->>'read_entries')::boolean IS TRUE
    )
  );

-- mindmap_body_sensations (via entry ownership)
DROP POLICY IF EXISTS "Users manage own body sensations" ON public.mindmap_body_sensations;
CREATE POLICY "Users manage own body sensations"
  ON public.mindmap_body_sensations FOR ALL
  USING (
    EXISTS (
      SELECT 1 FROM public.mindmap_entries e
      WHERE e.id = mindmap_body_sensations.entry_id
        AND e.user_id = (select auth.uid())
    )
  )
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.mindmap_entries e
      WHERE e.id = mindmap_body_sensations.entry_id
        AND e.user_id = (select auth.uid())
    )
  );

-- mindmap_meds (via entry ownership)
DROP POLICY IF EXISTS "Users manage own meds" ON public.mindmap_meds;
CREATE POLICY "Users manage own meds"
  ON public.mindmap_meds FOR ALL
  USING (
    EXISTS (
      SELECT 1 FROM public.mindmap_entries e
      WHERE e.id = mindmap_meds.entry_id
        AND e.user_id = (select auth.uid())
    )
  )
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.mindmap_entries e
      WHERE e.id = mindmap_meds.entry_id
        AND e.user_id = (select auth.uid())
    )
  );

-- mindmap_medication_schedule
DROP POLICY IF EXISTS "Users manage own med schedule" ON public.mindmap_medication_schedule;
CREATE POLICY "Users manage own med schedule"
  ON public.mindmap_medication_schedule FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_medication_adherence (via schedule ownership)
DROP POLICY IF EXISTS "Users manage own med adherence" ON public.mindmap_medication_adherence;
CREATE POLICY "Users manage own med adherence"
  ON public.mindmap_medication_adherence FOR ALL
  USING (
    EXISTS (
      SELECT 1 FROM public.mindmap_medication_schedule ms
      WHERE ms.id = mindmap_medication_adherence.medication_schedule_id
        AND ms.user_id = (select auth.uid())
    )
  )
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.mindmap_medication_schedule ms
      WHERE ms.id = mindmap_medication_adherence.medication_schedule_id
        AND ms.user_id = (select auth.uid())
    )
  );

-- mindmap_routines
DROP POLICY IF EXISTS "Users manage own routines" ON public.mindmap_routines;
CREATE POLICY "Users manage own routines"
  ON public.mindmap_routines FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_entry_routines (via entry ownership)
DROP POLICY IF EXISTS "Users manage own entry routines" ON public.mindmap_entry_routines;
CREATE POLICY "Users manage own entry routines"
  ON public.mindmap_entry_routines FOR ALL
  USING (
    EXISTS (
      SELECT 1 FROM public.mindmap_entries e
      WHERE e.id = mindmap_entry_routines.entry_id
        AND e.user_id = (select auth.uid())
    )
  )
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.mindmap_entries e
      WHERE e.id = mindmap_entry_routines.entry_id
        AND e.user_id = (select auth.uid())
    )
  );

-- mindmap_journal_entries
DROP POLICY IF EXISTS "Users manage own journal" ON public.mindmap_journal_entries;
CREATE POLICY "Users manage own journal"
  ON public.mindmap_journal_entries FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_therapy_sessions
DROP POLICY IF EXISTS "Users manage own therapy sessions" ON public.mindmap_therapy_sessions;
CREATE POLICY "Users manage own therapy sessions"
  ON public.mindmap_therapy_sessions FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_goals
DROP POLICY IF EXISTS "Users manage own goals" ON public.mindmap_goals;
CREATE POLICY "Users manage own goals"
  ON public.mindmap_goals FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_triggers
DROP POLICY IF EXISTS "Users manage own triggers" ON public.mindmap_triggers;
CREATE POLICY "Users manage own triggers"
  ON public.mindmap_triggers FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_trigger_events (via trigger ownership)
DROP POLICY IF EXISTS "Users manage own trigger events" ON public.mindmap_trigger_events;
CREATE POLICY "Users manage own trigger events"
  ON public.mindmap_trigger_events FOR ALL
  USING (
    EXISTS (
      SELECT 1 FROM public.mindmap_triggers t
      WHERE t.id = mindmap_trigger_events.trigger_id
        AND t.user_id = (select auth.uid())
    )
  )
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.mindmap_triggers t
      WHERE t.id = mindmap_trigger_events.trigger_id
        AND t.user_id = (select auth.uid())
    )
  );

-- mindmap_reminders
DROP POLICY IF EXISTS "Users manage own reminders" ON public.mindmap_reminders;
CREATE POLICY "Users manage own reminders"
  ON public.mindmap_reminders FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_data_exports
DROP POLICY IF EXISTS "Users manage own exports" ON public.mindmap_data_exports;
CREATE POLICY "Users manage own exports"
  ON public.mindmap_data_exports FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- consent_records
DROP POLICY IF EXISTS "Users read own consent" ON public.consent_records;
CREATE POLICY "Users read own consent"
  ON public.consent_records FOR SELECT
  USING ((select auth.uid()) = user_id);

DROP POLICY IF EXISTS "Users insert consent" ON public.consent_records;
CREATE POLICY "Users insert consent"
  ON public.consent_records FOR INSERT
  WITH CHECK ((select auth.uid()) = user_id);

-- user_privacy_settings
DROP POLICY IF EXISTS "Users manage own privacy settings" ON public.user_privacy_settings;
CREATE POLICY "Users manage own privacy settings"
  ON public.user_privacy_settings FOR ALL
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_insights (owner path)
DROP POLICY IF EXISTS "Users read own insights" ON public.mindmap_insights;
CREATE POLICY "Users read own insights"
  ON public.mindmap_insights FOR SELECT
  USING ((select auth.uid()) = user_id);

DROP POLICY IF EXISTS "System inserts insights" ON public.mindmap_insights;
CREATE POLICY "System inserts insights"
  ON public.mindmap_insights FOR INSERT
  WITH CHECK ((select auth.uid()) = user_id);

DROP POLICY IF EXISTS "Users acknowledge insights" ON public.mindmap_insights;
CREATE POLICY "Users acknowledge insights"
  ON public.mindmap_insights FOR UPDATE
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

-- mindmap_predictions provider read (hot when sharing is on)
DROP POLICY IF EXISTS predictions_provider_read ON public.mindmap_predictions;
CREATE POLICY predictions_provider_read
  ON public.mindmap_predictions FOR SELECT
  USING (
    EXISTS (
      SELECT 1 FROM public.mindmap_provider_access pa
      WHERE pa.provider_user_id = (select auth.uid())
        AND pa.patient_user_id = mindmap_predictions.user_id
        AND pa.revoked_at IS NULL
        AND (pa.permissions->>'read_predictions')::boolean IS TRUE
    )
  );

-- mindmap_weather_daily
DROP POLICY IF EXISTS weather_daily_select_own ON public.mindmap_weather_daily;
CREATE POLICY weather_daily_select_own
  ON public.mindmap_weather_daily FOR SELECT
  USING ((select auth.uid()) = user_id);

DROP POLICY IF EXISTS weather_daily_insert_own ON public.mindmap_weather_daily;
CREATE POLICY weather_daily_insert_own
  ON public.mindmap_weather_daily FOR INSERT
  WITH CHECK ((select auth.uid()) = user_id);

DROP POLICY IF EXISTS weather_daily_update_own ON public.mindmap_weather_daily;
CREATE POLICY weather_daily_update_own
  ON public.mindmap_weather_daily FOR UPDATE
  USING ((select auth.uid()) = user_id)
  WITH CHECK ((select auth.uid()) = user_id);

DROP POLICY IF EXISTS weather_daily_delete_own ON public.mindmap_weather_daily;
CREATE POLICY weather_daily_delete_own
  ON public.mindmap_weather_daily FOR DELETE
  USING ((select auth.uid()) = user_id);

-- mindmap_ml_summaries (owner select)
DROP POLICY IF EXISTS ml_summaries_select_own ON public.mindmap_ml_summaries;
CREATE POLICY ml_summaries_select_own
  ON public.mindmap_ml_summaries FOR SELECT
  USING ((select auth.uid()) = user_id);

COMMIT;
