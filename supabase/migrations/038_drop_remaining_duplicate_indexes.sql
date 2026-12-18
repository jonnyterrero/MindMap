-- ============================================================
-- Migration 038: Drop remaining duplicate indexes (M2.6 remainder)
-- ============================================================
-- Supabase performance advisor flagged overlapping unique constraints
-- and redundant non-unique indexes on production. Keep one canonical
-- index/constraint per access path; drop the rest.
--
-- Fully idempotent (DROP CONSTRAINT IF EXISTS / DROP INDEX IF EXISTS).
-- Does NOT touch the athlete schema (isolated, out of scope).
-- ============================================================

BEGIN;

-- ------------------------------------------------------------
-- consent_records: keep uq_consent_user_type_version
-- ------------------------------------------------------------
ALTER TABLE public.consent_records
  DROP CONSTRAINT IF EXISTS consent_records_user_type_version_uq;

-- ------------------------------------------------------------
-- data_shares: keep idx_data_shares_patient_active,
--              idx_data_shares_provider_active,
--              uq_active_share_per_resource
-- ------------------------------------------------------------
DROP INDEX IF EXISTS public.idx_data_shares_patient;
DROP INDEX IF EXISTS public.idx_data_shares_provider_client_active;
DROP INDEX IF EXISTS public.idx_data_shares_active_unique;

-- ------------------------------------------------------------
-- mindmap_body_sensations: keep idx_body_sensations_entry_id
-- ------------------------------------------------------------
DROP INDEX IF EXISTS public.idx_body_sensations_entry;
DROP INDEX IF EXISTS public.idx_mindmap_body_sensations_entry;

-- ------------------------------------------------------------
-- mindmap_entries: keep mindmap_entries_user_date_uq
-- (also drop redundant non-unique idx on the same columns)
-- ------------------------------------------------------------
ALTER TABLE public.mindmap_entries
  DROP CONSTRAINT IF EXISTS mindmap_entries_user_date_unique;
ALTER TABLE public.mindmap_entries
  DROP CONSTRAINT IF EXISTS mindmap_entries_user_day_unique;
DROP INDEX IF EXISTS public.idx_mindmap_entries_user_date;

-- ------------------------------------------------------------
-- mindmap_entry_routines: keep idx_entry_routines_entry_id
-- ------------------------------------------------------------
DROP INDEX IF EXISTS public.idx_entry_routines_entry;

-- ------------------------------------------------------------
-- mindmap_medication_adherence: keep idx_med_adherence_entry,
--                               idx_med_adherence_schedule
-- ------------------------------------------------------------
DROP INDEX IF EXISTS public.idx_mindmap_medication_adherence_entry;
DROP INDEX IF EXISTS public.idx_mindmap_medication_adherence_schedule;

-- ------------------------------------------------------------
-- mindmap_meds: keep idx_meds_entry_id
-- ------------------------------------------------------------
DROP INDEX IF EXISTS public.idx_meds_entry;
DROP INDEX IF EXISTS public.idx_mindmap_meds_entry;

-- ------------------------------------------------------------
-- mindmap_therapy_sessions: keep idx_therapy_user_date
-- ------------------------------------------------------------
DROP INDEX IF EXISTS public.idx_therapy_sessions_user;

-- ------------------------------------------------------------
-- provider_clients: keep provider_clients_org_patient_uq
-- ------------------------------------------------------------
ALTER TABLE public.provider_clients
  DROP CONSTRAINT IF EXISTS uq_provider_clients_org_patient;

-- ------------------------------------------------------------
-- provider_profiles: keep provider_profiles_user_org_uq
-- ------------------------------------------------------------
ALTER TABLE public.provider_profiles
  DROP CONSTRAINT IF EXISTS uq_provider_profiles_user_org;

COMMIT;
