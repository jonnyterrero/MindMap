# Server-side reminders (owner checklist)

MindMap reminders are privacy-first: **notification title/body are always
generic** (e.g. “Time for your check-in”). Never put journal text, mood,
medication names, or medical advice in a push or email.

This doc lists **manual owner steps**. Agents must not deploy edge functions,
apply migrations to production, or change production secrets.

---

## What the code does (after merge)

| Piece | Role |
|-------|------|
| `supabase/functions/send-reminder` | Cron worker: claims due `reminder_occurrences`, honors opt-ins, sends FCM/APNs/Expo (and Resend email fallback), logs `notification_delivery_log`, deactivates dead tokens, retries transient failures |
| `supabase/functions/generate-insight` | Daily insight job; cron auth is env `CRON_SECRET` or Vault `cron_secret` (no service-role bearer) |
| `public.generate_reminder_occurrences(horizon_hours)` | DST-safe occurrence materialization + `next_trigger_at` updates |
| `public.cron_secret_matches(candidate)` | `SECURITY DEFINER` helper: true when candidate equals Vault `cron_secret` (`service_role` only) |
| Migration `034_…` | Columns for claim/retry, SQL generator, `cron_secret_matches`, Vault-backed pg_cron jobs (**not applied yet**) |
| App: `@capacitor/push-notifications` | Registers token → `device_push_tokens` after permission; deactivates on logout; skips local alarms when server push is active |

---

## Owner steps (exact order)

### 1. Firebase project (Android + iOS via FCM)

1. Create (or reuse) a Firebase project for MindMap.
2. Add Android app with package `com.heartwire.mindmap`.
3. Add iOS app with bundle id `com.heartwire.mindmap`.
4. Download **`google-services.json`** (Android) and **`GoogleService-Info.plist`** (iOS).
5. Keep them for the native shell (after `cap add ios/android` on a Mac) — do **not** commit secrets; place them in the native projects per Firebase docs.

### 2. APNs key → Firebase (required for iOS push through FCM)

1. In Apple Developer → Keys, create an APNs **.p8** key.
2. Upload the .p8 to Firebase Console → Project settings → Cloud Messaging → APNs.
3. Enable **Push Notifications** capability in Xcode for the iOS target (when the `ios/` project exists).

Optional direct APNs from the edge function (if Capacitor returns raw APNs tokens): set Edge secrets `APNS_KEY_ID`, `APNS_TEAM_ID`, `APNS_PRIVATE_KEY`, `APNS_BUNDLE_ID=com.heartwire.mindmap`. Prefer Firebase + FCM tokens when possible.

### 3. FCM service account → Supabase Edge Function secret

1. Firebase → Project settings → Service accounts → Generate new private key (JSON).
2. Supabase Dashboard → Edge Functions → Secrets (or CLI):

```bash
supabase secrets set FCM_SERVICE_ACCOUNT_JSON='<paste entire service-account JSON>'
```

If this secret is missing, `send-reminder` **fails clearly** and logs the error — it will not pretend to send.

### 4. Cron secret in Vault + Edge Function env

1. Create a long random secret (`openssl rand -hex 32`).
2. Store it in Supabase **Vault** as name `cron_secret` (Dashboard SQL / Vault UI).
3. Set the same value as Edge Function secret `CRON_SECRET` (and keep Vercel `CRON_SECRET` in sync for Next cron routes).

`send-reminder` / `generate-insight` accept `Authorization: Bearer <token>` when:

1. **Env match** — token equals Edge Function env `CRON_SECRET` (exact), or
2. **Vault fallback** — env is missing/out of sync, and
   `public.cron_secret_matches(candidate)` returns strictly `true` via the
   service-role client (exact non-empty match against Vault `cron_secret`).

Missing, empty, or wrong bearers still return **401**. There is **no**
service-role-key bearer fallback. Keeping env and Vault in sync is still
best practice; the Vault check prevents pg_cron 401s after a function
redeploy when secrets briefly diverge.

### 5. Email fallback (Resend) — optional but recommended

Auth email already uses Resend SMTP. For reminder email fallback:

```bash
supabase secrets set RESEND_API_KEY='re_...'
supabase secrets set REMINDER_EMAIL_FROM='MindMap <reminders@getmindmapplus.app>'
```

Email sends only when `user_privacy_settings.email_notifications_opt_in` is true, and only as fallback when push cannot deliver (or email-only opt-in).

### 6. Apply migration 034 (not yet applied)

**Only after** Vault `cron_secret` exists and functions are ready:

```bash
# Review then apply — do not run from an agent session against prod
supabase db execute --file supabase/migrations/034_reminder_occurrence_generation_and_cron.sql
```

Or paste the file into the SQL Editor. The migration:

- Extends `reminder_occurrences` status/attempt columns
- Creates `generate_reminder_occurrences(48)` (`SECURITY DEFINER`, `search_path`
  pinned, `EXECUTE` only for `service_role` — not `anon` / `authenticated`)
- Creates/replaces `cron_secret_matches(text)` (`SECURITY DEFINER`,
  `search_path = ''`, `EXECUTE` only for `service_role`) for edge cron auth
  when env `CRON_SECRET` drifts from Vault
- **Removes** prior cron jobs before scheduling replacements:
  - Legacy production names: `send-reminder-job`, `generate-insight-job`
  - This migration’s names (idempotent re-apply)
  - Any job whose `command` contains `/functions/v1/send-reminder` or
    `/functions/v1/generate-insight` (covers renamed/hand-edited jobs)
- Schedules:
  - `generate-reminder-occurrences-hourly` (minute 5 each hour)
  - `send-reminder-every-minute` (HTTP via `pg_net`, Vault bearer)
  - `generate-insight-daily` (06:00 UTC, Vault bearer)

If `cron_secret` is missing: **legacy HTTP crons are still removed** (so the
hardcoded bearer stops firing), new Vault HTTP jobs are **not** scheduled, and
the SQL occurrence generator still schedules. Create `cron_secret`, then
re-run the cron `DO` block (or re-apply 034) to attach the HTTP jobs.

### Rollback (034)

Prefer fix-forward. If you must roll back cron:

1. `SELECT cron.unschedule(jobid) FROM cron.job WHERE jobname IN (
     'send-reminder-every-minute', 'generate-insight-daily',
     'generate-reminder-occurrences-hourly');`
2. Optionally `DROP FUNCTION public.generate_reminder_occurrences(integer);`
   (occurrence rows can stay). Keep `cron_secret_matches` unless you are
   also rolling back edge functions that call it.
3. **Restore legacy schedules only if you intentionally want the old job
   names again** — recreate `send-reminder-job` (`* * * * *`) and
   `generate-insight-job` (`0 6 * * *`) calling the same function URLs, but
   use the Vault bearer (`'Bearer ' || (select decrypted_secret from
   vault.decrypted_secrets where name='cron_secret')`). Do **not** put a
   hardcoded token back into `cron.job`.

### 7. Deploy edge functions (CLI, owner)

```bash
supabase functions deploy send-reminder --project-ref zunpccwjghwpiljwwjpv
supabase functions deploy generate-insight --project-ref zunpccwjghwpiljwwjpv
# Optional if you also changed them:
# supabase functions deploy process-export --project-ref zunpccwjghwpiljwwjpv
# supabase functions deploy process-deletion --project-ref zunpccwjghwpiljwwjpv
```

Confirm `verify_jwt` matches `supabase/config.toml` (`send-reminder` / `generate-insight` = false).

### 8. Native shell (Mac later)

`frontend/ios` and `frontend/android` are not in git yet. On a Mac:

```bash
cd frontend
pnpm run cap:add:ios
pnpm run cap:add:android
# Add google-services.json / GoogleService-Info.plist
# Enable Push capability in Xcode
pnpm run cap:sync
```

See `frontend/MOBILE.md`.

---

## Verify

```sql
SELECT public.generate_reminder_occurrences(48);

SELECT jobid, jobname, schedule FROM cron.job
WHERE jobname LIKE '%reminder%' OR jobname LIKE '%insight%';

SELECT * FROM reminder_occurrences ORDER BY scheduled_for DESC LIMIT 20;
SELECT * FROM notification_delivery_log ORDER BY created_at DESC LIMIT 20;
```

Manual HTTP check (replace secret):

```bash
curl -i -X POST "$SUPABASE_URL/functions/v1/send-reminder" \
  -H "Authorization: Bearer $CRON_SECRET" \
  -H "Content-Type: application/json" \
  -d '{}'
```

Expect `{ "ok": true, ... }` — never a fake “sent” without provider credentials.
