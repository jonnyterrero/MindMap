# ADR-004 — Harden the Supabase/Vercel stack; do not migrate

- **Status:** Accepted (2026-12-20). Closes `DEVELOPMENT_PLAN.md` item 2.8 ("ADR-001: harden current Supabase/Vercel stack vs migrate — decide at end of month; no panic AWS migration"). Numbered 004 in this series; the plan's "ADR-001" predates the series.
- **Decision makers:** Jonny (product). Recorded so engineering can proceed without re-litigating.
- **Related:** `DEVELOPMENT_PLAN.md` Phase 2 (2.8) + Frozen list; `docs/compliance-readiness.md`; `docs/SHIP_PLAN.md`; ADR-001/002/003 (journal encryption).

## Context

The plan scheduled a harden-vs-migrate decision at the end of the private-beta month. Current production stack:

- **Supabase** — Postgres with RLS on all tables, tracked migrations (now at `041`), Edge Functions (`send-reminder`, `generate-insight`, `process-deletion`, `process-export`), pg_cron + Vault, Auth.
- **Vercel** — Next.js hosting, cron routes, Analytics/Speed Insights (consent-gated).
- **Anthropic API** — AI chat/reflection/reports behind per-user quotas.
- **Resend** — transactional + retention email.
- **Capacitor hosted-mode shell** — loads the deployed site; native resubmission only for shell changes.

State at decision time: pre-cohort (no real beta users yet), single developer, all Phase 0–2 code items done or ops-gated, compliance mapping drafted (`docs/compliance-readiness.md`), no BAA/SOC 2 obligation (consumer wellness product; provider track explicitly frozen).

## Options considered

1. **Harden the current stack** — finish the ops bundle (secrets, crons, monitoring, migration watermark) on Supabase/Vercel and keep shipping.
2. **Migrate to AWS/GCP** — RDS/Cloud SQL + container or Lambda compute + CloudFront, Terraform, new CI/CD, new secrets/IAM posture.
3. **Staged portability without migrating** — add abstraction layers and exit runbooks now so a later migration is cheaper, while staying on the current stack.

## Decision

**Harden the current stack (option 1), adopting the cheap parts of option 3.**

- Migration now would cost weeks of zero product velocity for a pre-cohort app with one developer, and would re-open every control just landed (RLS policies, SECURITY DEFINER hardening, deletion cascade, reminder pipeline, encryption cutover) on a new platform that has not earned that risk.
- The stack is not materially locked in: Supabase is Postgres (dump/restore works; `exportUserData` exists), the app is standard Next.js (deployable to any Node host or container), edge functions are Deno TypeScript with portable logic, and secrets/config already live outside the codebase.
- Compliance readiness (HIPAA §164.312 mapping, vendor/BAA table) is documented as a consumer-app posture and does not require an AWS/GCP footprint. If a BAA with a vendor becomes required (provider track), that decision is revisited then — with real requirements instead of speculation.
- From option 3 we take only what is nearly free: keep migrations CLI-appliable (fix the numbering anomalies: duplicate `001`/`002`, gaps at `005`/`006`/`040`, letter-suffixed files), keep cron/edge secrets documented in runbooks (`docs/REMINDERS.md`, `docs/RUNBOOK_M0.md`), and avoid new proprietary-only services without an exit note in the relevant ADR.

### Hardening work this decision commits to (the ops bundle)

Each item is an owner/ops action, not new application code:

1. GitHub Actions `SUPABASE_SERVICE_ROLE_KEY` → Secret key (`sb_secret_…`) so both ML crons recover.
2. Journal encryption production cutover: set `JOURNAL_ENCRYPTION_MASTER_KEY`, run backfill, verify (ADR-001 ship gate).
3. Prod migration watermark caught up to repo (`041`) and verified.
4. Sentry live (`NEXT_PUBLIC_SENTRY_DSN`) with a received test error.
5. Leaked-password protection enabled in Supabase Auth.
6. One prod-like account-deletion dry-run.
7. Reminder pipeline provisioning per `docs/REMINDERS.md` (apply `034`, Vault `cron_secret`, edge secrets, deploy functions).

### Revisit triggers (any one reopens this ADR)

- Provider/B2B track unfrozen, requiring BAAs or SOC 2 evidence the current vendors cannot provide.
- Sustained scale or cost event: e.g. Supabase/Vercel bill exceeding a documented threshold for 2 consecutive months, or reliability incidents materially harming retention.
- A required capability the stack cannot provide (e.g. regional data residency commitments).
- Team growth beyond solo maintenance, making a managed-IaC posture affordable.

## Consequences

- **Positive:** feature velocity continues; the beta gate checklist is finishable with ops work only; no re-implementation risk on RLS/deletion/reminders/encryption; compliance story stays honest ("harden what we run").
- **Negative / accepted:** we carry Supabase/Vercel vendor risk (mitigated by Postgres/Next.js portability); a future migration, if triggered, starts from a better-documented but un-rehearsed position — the revisit triggers above are the early-warning system, and migration numbering hygiene (item in the hardening list) keeps the CLI exit path viable.
- **Non-goals (unchanged from the plan's Frozen list):** no AWS/GCP migration project, no SOC 2 chase, no infrastructure abstraction framework.
