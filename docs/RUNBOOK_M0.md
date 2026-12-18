# Milestone 0 runbook — trust cutover (owner-operated)

**Do not apply anything from an agent session.** This document is the ordered
checklist for the product owner. Everything here is code/docs-ready in the
repo; production Supabase, Vercel env, and key rotation are **manual**.

**Constraint reminder:** never medical advice or diagnosis. Check-ins stay
under ~90 seconds.

---

## 0. Preconditions

- [ ] PR for M0 + M1.1 is reviewed and merged (or you are applying from the
      reviewed branch deliberately).
- [ ] You have Supabase Dashboard access for project `MindMap+_Backend`.
- [ ] You have Vercel project `mind-map` Production + Preview env access.
- [ ] Maintenance window available for migration **029b** (pg_net DROP/CREATE).
- [ ] No production cron that calls `net.http_*` is mid-flight for 029b.

---

## 1. Rotate secrets (ops — do first)

Rotate if there is any chance keys were pasted in chat or shared:

1. **Supabase** — rotate service role + anon keys if uncertain; update Vercel
   `NEXT_PUBLIC_SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, and any GitHub
   Actions secrets that hold them.
2. **Anthropic** — rotate API key; update Vercel `ANTHROPIC_API_KEY` and GH
   Actions if used.
3. **Vercel / GitHub Actions** — confirm `CRON_SECRET`,
   `ML_JOURNAL_DECRYPT_SECRET`, and any other shared secrets match across
   environments after rotation.
4. **Disable old keys** after new ones are confirmed working.

---

## 2. Breached-password protection (free replacement)

Supabase’s built-in **leaked-password protection** requires a paid plan and is
**not** used here. The app instead checks new passwords at signup and password
reset/change against the Have I Been Pwned **Pwned Passwords** range API
(k-anonymity: SHA-1 locally, only the first 5 hex chars leave the server,
`Add-Padding: true`). Implemented in `frontend/lib/pwned-passwords.ts` and
wired into `signUp` / `updatePassword`. If HIBP is unreachable or times out
(~2s), the check **fails open** (logs a warning) so signup is not bricked.

No Vercel/Supabase toggle is required for this control.

---

## 3. Set Vercel environment variables (Production + Preview)

| Variable | Value / notes |
|----------|----------------|
| `NEXT_PUBLIC_APP_URL` | `https://getmindmapplus.app` |
| `NEXT_PUBLIC_SENTRY_DSN` | Your Sentry project DSN (publishable) |
| `JOURNAL_ENCRYPTION_MASTER_KEY` | `openssl rand -hex 32` — store offline backup before setting. Legacy alias `MASTER_JOURNAL_ENCRYPTION_KEY` still works if the canonical name is unset (one-time deprecation warning in server logs; never logs the value). Prefer renaming to the canonical name. |
| Existing keys | Confirm Supabase, Anthropic, `CRON_SECRET`, `ML_JOURNAL_DECRYPT_SECRET` |
| `INVITE_GATE_ENABLED` | `true` to require invite/approved waitlist for signup (M1.1) |

Redeploy Production after env changes so Next.js picks up `NEXT_PUBLIC_*`.

**Fail-safe behavior (already in code):**

- Missing `NEXT_PUBLIC_APP_URL` → auth email redirects fall back to request
  origin; production logs a one-time warning.
- Missing `NEXT_PUBLIC_SENTRY_DSN` → Sentry stays fully inert (no init).
- Missing `JOURNAL_ENCRYPTION_MASTER_KEY` **and** legacy
  `MASTER_JOURNAL_ENCRYPTION_KEY` → journals stay plaintext (legacy).
  Do **not** claim field-level encryption until the key is set and backfill
  succeeds.

---

## 4. Apply pending migrations (prod currently at 027)

Apply in this **exact order**. Prefer Supabase SQL Editor or CLI
`supabase db push` / `supabase migration up` against the linked project.
**Do not** apply from an automated agent.

| Order | File | Risk | Notes |
|-------|------|------|--------|
| 1 | `028_voice_transcript_minimization.sql` | Low | Nulls plaintext voice transcripts; idempotent |
| 2 | `029_anon_graphql_lockdown.sql` | Low | Revokes anon table ACLs; keeps `legal_documents` SELECT |
| 3 | `029b_pg_net_relocate.sql` | **Maintenance window** | DROP+CREATE `pg_net` into `extensions`. Alternative: Dashboard → Extensions → disable/re-enable into `extensions` |
| 4 | `030_privacy_settings_on_signup.sql` | Low | Provisions `user_privacy_settings` on new signup |
| 5 | `031_security_definer_hardening.sql` | Low | Pins `search_path` + auth checks on 7 DEFINER RPCs |
| 6 | `032_waitlist_invite_gate.sql` | Low | Waitlist + invite tables, RLS, rate limit, admin RPCs |
| 7 | `033_beta_admissions.sql` | Low | Admission rows for invite-gate enforcement; backfills existing users |
| 8 | `034_*` (server-reminders PR #13) | Ops | Reminder occurrences / cron — apply from that PR; do not invent a local 034 |
| 9 | `035_beta_analytics_views.sql` | Low | Privacy-safe activation / D1–D7 / baseline SQL views (service_role only). Apply **after** 034 |

### Suggested apply commands (CLI, if linked)

```bash
# From repo root, with supabase CLI linked to the prod project
# Review each file, then apply one at a time:

supabase db execute --file supabase/migrations/028_voice_transcript_minimization.sql
supabase db execute --file supabase/migrations/029_anon_graphql_lockdown.sql
# >>> pause for maintenance window <<<
supabase db execute --file supabase/migrations/029b_pg_net_relocate.sql
supabase db execute --file supabase/migrations/030_privacy_settings_on_signup.sql
supabase db execute --file supabase/migrations/031_security_definer_hardening.sql
supabase db execute --file supabase/migrations/032_waitlist_invite_gate.sql
supabase db execute --file supabase/migrations/033_beta_admissions.sql
# After PR #13 lands / owner applies 034:
# supabase db execute --file supabase/migrations/034_*.sql
supabase db execute --file supabase/migrations/035_beta_analytics_views.sql
```

If your CLI version uses a different subcommand, paste each file into the
SQL Editor instead — same order.

### Verify after each migration

```sql
-- After 028
SELECT count(*) FROM mindmap_voice_notes WHERE transcript IS NOT NULL; -- expect 0

-- After 029
SELECT table_name, privilege_type
FROM information_schema.role_table_grants
WHERE grantee = 'anon' AND table_schema = 'public'
ORDER BY 1, 2;
-- expect only legal_documents / SELECT

-- After 029b
SELECT n.nspname
FROM pg_extension e
JOIN pg_namespace n ON n.oid = e.extnamespace
WHERE e.extname = 'pg_net';
-- expect: extensions
SELECT net.http_get IS NOT NULL; -- callable still present

-- After 030
SELECT proconfig FROM pg_proc WHERE proname = 'handle_new_user';
-- expect search_path = public, pg_temp

-- After 031
SELECT p.proname, p.prosecdef, p.proconfig
FROM pg_proc p
JOIN pg_namespace n ON n.oid = p.pronamespace
WHERE n.nspname = 'public'
  AND p.proname IN (
    'fn_provider_detail_level', 'lookup_provider', 'rpc_consume_ai_quota',
    'rpc_provider_get_entries', 'rpc_provider_get_insights',
    'rpc_provider_get_journal_metadata', 'rpc_provider_get_patient_profiles'
  );
-- each should show search_path including public, pg_temp

-- After 032
SELECT to_regclass('public.mindmap_waitlist');
SELECT to_regclass('public.mindmap_invite_codes');

-- After 033
SELECT to_regclass('public.mindmap_beta_admissions');
SELECT count(*) FROM public.mindmap_beta_admissions; -- existing users grandfathered
```

Also: load `/privacy` and `/terms` **signed out** after 029 (anon must still
read `legal_documents`).

---

## 5. Journal encryption cutover (ADR-001)

Order matters:

1. Generate master key: `openssl rand -hex 32`
2. Store an offline backup (password manager / sealed note). **Key loss =
   unreadable journals.**
3. Set `JOURNAL_ENCRYPTION_MASTER_KEY` on Vercel Production (+ Preview if you
   test there). Redeploy.
4. Create a throwaway account, write a journal entry, confirm in SQL:
   ```sql
   SELECT id, content IS NULL AS content_null,
          body_encrypted IS NOT NULL AS has_cipher,
          encryption_algo
   FROM mindmap_journal_entries
   ORDER BY created_at DESC
   LIMIT 5;
   -- new rows: content_null=true, has_cipher=true, algo=aes-256-gcm
   ```
5. Dry-run backfill from `frontend/`:
   ```bash
   export NEXT_PUBLIC_SUPABASE_URL=...
   export SUPABASE_SERVICE_ROLE_KEY=...
   export JOURNAL_ENCRYPTION_MASTER_KEY=...   # same as Vercel
   node --import ./scripts/ts-resolve-hook.mjs scripts/backfill-journal-encryption.ts
   ```
6. Apply backfill:
   ```bash
   node --import ./scripts/ts-resolve-hook.mjs scripts/backfill-journal-encryption.ts --apply
   ```
7. Re-run dry-run — expect `scanned=0` / no plaintext left.
8. Confirm export still returns plaintext journal bodies to the owning user
   (Settings → export).

Backfill is idempotent: safe to interrupt and resume.

---

## 6. Deletion + export dry-run

Without touching a real stranger account:

```bash
cd frontend
# Unit/dry-run (no live DB required):
pnpm exec node --import ./scripts/register-test-hooks.mjs --test tests/export-deletion-dry-run.test.ts

# Live cascade (optional, needs service role + creates a throwaway user):
pnpm exec node --import ./scripts/register-test-hooks.mjs --test tests/account-deletion-cascade.test.ts
```

Or the script form:

```bash
node --import ./scripts/ts-resolve-hook.mjs scripts/dry-run-export-deletion.ts
# with --live to create/delete a throwaway user against configured Supabase
```

---

## 7. Invite / waitlist gate (M1.1)

1. Apply migrations **032 and 033** first (033 backfills admissions for
   existing users so flipping the gate does not lock them out).
2. Set `INVITE_GATE_ENABLED=true` on Vercel and redeploy.
3. Approve a waitlist email (SQL Editor, service role / postgres):
   ```sql
   SELECT public.admin_approve_waitlist('tester@example.com');
   -- returns invite code; email them the code
   ```
4. Or mint a reusable/one-shot code:
   ```sql
   SELECT public.admin_create_invite_code(NULL, 5, now() + interval '30 days');
   ```
5. Confirm `/signup` rejects without a valid code when the gate is on, and
   `/waitlist` accepts email + consent. Confirm a direct Auth signup without
   an admission row cannot enter `(app)` routes.

Admin RPCs are **service-role only** (EXECUTE revoked from `anon` /
`authenticated`). Use SQL Editor or a locked-down admin path — never expose
them to the browser with the anon key.

---

## 8. Server reminders (App Store push) — not yet applied

Full owner checklist: **`docs/REMINDERS.md`**. Summary:

1. Firebase project + `google-services.json` / `GoogleService-Info.plist`
2. APNs .p8 uploaded to Firebase; Xcode Push capability (when `ios/` exists)
3. Edge secret `FCM_SERVICE_ACCOUNT_JSON` (full service-account JSON)
4. Vault secret `cron_secret` + Edge/Vercel `CRON_SECRET` (same value)
5. Optional: `RESEND_API_KEY` + `REMINDER_EMAIL_FROM` for email fallback
6. Deploy `send-reminder` / `generate-insight` via Supabase CLI
7. Apply **`034_reminder_occurrence_generation_and_cron.sql`** only after Vault
   `cron_secret` exists (HTTP cron reads Vault; never hardcode bearers).
   Applying 034 **removes** legacy jobs `send-reminder-job` /
   `generate-insight-job` (and any cron whose command hits those function
   URLs) before scheduling the Vault replacements.

**Do not** deploy functions or apply 034 from an agent session.

Notification copy is always generic (“Time for your check-in”) — no journal,
mood, or health details.

---

## Rollback notes

| Change | Rollback |
|--------|----------|
| 028 | No-op for product; column already deprecated. Do not restore plaintext transcripts. |
| 029 | See commented GRANT block at bottom of `029_*.sql` — **not recommended** (re-exposes schema). |
| 029b | Commented DROP+CREATE back into `public` at bottom of file — only if cron breaks and you must undo. Prefer fixing forward. |
| 030 | Restore prior `handle_new_user` body from git history if needed. |
| 031 | Re-apply prior function bodies from migrations 011/017/023/024. |
| 032 | `DROP TABLE` waitlist/invite tables only if unused; revoke admin functions. |
| 033 | `DROP TABLE mindmap_beta_admissions`; revoke `admin_record_beta_admission`. |
| 034 | Unschedule `send-reminder-every-minute`, `generate-insight-daily`, `generate-reminder-occurrences-hourly`. Optionally `DROP FUNCTION generate_reminder_occurrences(integer)`; leave occurrence rows. To restore pre-034 cron behavior, recreate legacy jobs `send-reminder-job` / `generate-insight-job` with Vault bearer (never a hardcoded token). Redeploy prior edge functions if needed. See `docs/REMINDERS.md` § Rollback. |
| Journal encryption | Turning off `JOURNAL_ENCRYPTION_MASTER_KEY` does **not** decrypt rows. Keep the key. There is no automatic reverse backfill. |
| `INVITE_GATE_ENABLED` | Set to `false` or unset to open signup again (existing accounts unaffected). |

---

## Exit criteria (comfortable storing a stranger’s journal)

- [ ] Secrets rotated / confirmed
- [ ] HIBP pwned-password check live on signup/reset (no paid Supabase toggle)
- [ ] `NEXT_PUBLIC_APP_URL` + Sentry DSN set; test error visible in Sentry
- [ ] Migrations 028→033 applied and verified
- [ ] New journals encrypted; historical plaintext backfilled
- [ ] `/privacy` matches reality
- [ ] Export + deletion dry-run green
- [ ] Invite gate on for private beta intake (admissions enforced)
