# Playwright E2E (MindMap)

Covers public smoke routes plus the **M1.4** authenticated beta journey:

| Spec | Auth | What it covers |
|------|------|----------------|
| `auth-routes.spec.ts` | No | Login/signup render, protected redirect, marketing root |
| `legal-pages.spec.ts` | No | Public legal/support pages |
| `authenticated.spec.ts` | Yes | Smoke: home, today, journal, insights, companion, settings |
| `core-flows.spec.ts` | Yes | **M1.4** check-in → journal → insights/baseline → medications |
| `auth.setup.ts` | Yes | Writes `e2e/.auth/user.json` storage state |

Authenticated projects are **only registered** when `E2E_TEST_EMAIL` and `E2E_TEST_PASSWORD` are set. Specs also `test.skip` if credentials are missing, so CI stays green when secrets are not configured yet.

## GitHub Actions — enable the E2E job

Workflow: `.github/workflows/ci.yml` → job `e2e`.

The job runs only when the public Supabase **Variables** are present:

| Kind | Name | Purpose |
|------|------|---------|
| **Variable** | `NEXT_PUBLIC_SUPABASE_URL` | App boot + Auth against your project |
| **Variable** | `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Publishable anon key (not the service role) |
| **Secret** | `E2E_TEST_EMAIL` | Dedicated throwaway beta user email |
| **Secret** | `E2E_TEST_PASSWORD` | Password for that user |

Setup path: repo → **Settings → Secrets and variables → Actions**.

- Variables alone → public smoke specs run; authenticated projects stay disabled.
- Add both Secrets → setup + `authenticated` / `core-flows` run against the CI-started Next server.

Use a dedicated test account (not a real patient). Prefer a project that is safe for throwaway journal/med rows; the core-flows suite cleans up journal and medication fixtures it creates.

Do **not** put `SUPABASE_SERVICE_ROLE_KEY`, `JOURNAL_ENCRYPTION_MASTER_KEY`, or other server secrets into the E2E job.

## Local — against `next dev`

```bash
cd frontend
cp .env.example .env.local   # if needed
# Ensure .env.local has at least:
#   NEXT_PUBLIC_SUPABASE_URL=
#   NEXT_PUBLIC_SUPABASE_ANON_KEY=
#   E2E_TEST_EMAIL=
#   E2E_TEST_PASSWORD=

pnpm install
pnpm exec playwright install chromium
pnpm test:e2e                 # starts next dev unless one is already up
pnpm test:e2e -- --list       # list tests without running
pnpm test:e2e:headed          # watch the browser
```

## Local — against a preview / remote URL

```bash
cd frontend
export PLAYWRIGHT_BASE_URL=https://your-preview.vercel.app
export E2E_TEST_EMAIL=...
export E2E_TEST_PASSWORD=...
# Optional if Values are not already in the shell / .env.local:
# export NEXT_PUBLIC_SUPABASE_URL=...
# export NEXT_PUBLIC_SUPABASE_ANON_KEY=...

pnpm test:e2e
```

When `PLAYWRIGHT_BASE_URL` is set, Playwright does **not** start a local web server.

## Resilience notes

- No fixed `sleep()` waits — assertions use Playwright auto-waiting / timeouts.
- Prefer `data-testid` and role/label locators over CSS chains.
- Journal and medication tests use unique names and delete the rows they create after a reload (so optimistic temp ids become real rows).
