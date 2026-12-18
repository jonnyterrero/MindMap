# MindMap — Ship Plan & Readiness Report

**As of:** 2026-12-15  
**Scope:** End-to-end audit of `main` @ `28a00da` (same SHA as production deploy) + live Vercel/Supabase read-only findings.  
**Method:** Install → typecheck → unit tests → production build → ML pytest/ruff/mypy; code-path verification of trust/safety claims; cross-check against live project state.  
**Constraint for this run:** Documentation only. No product code changes.

**North star:** Private beta of ~25–40 adult testers who can safely sign up, complete a daily check-in in under ~90 seconds, build a 10-day baseline, and see evidence-gated, non-diagnostic pattern insights. Not medical advice. Not clinical ML.

---

## Executive summary

MindMap is a **real, deployable PWA** with solid auth, RLS, crisis routing, disclaimers, rate limits, cascade deletion, and rule-based insights. It is **not yet ready for an unsupervised private beta** of 25–40 people, primarily because of trust/ops gaps (encryption cutover unfinished, privacy copy ahead of reality, Sentry/DSN not live, prod migrations lagging, retention/engagement weak) and because **learned ML is not trainable or promotable on current data**.

| Gate | Verdict |
|------|---------|
| Install / typecheck / build | Pass |
| Frontend unit tests | Pass (68 pass, 1 skipped) |
| `pnpm lint` | Broken on Next 16 (`next lint` removed; script still calls it) |
| ML package (pytest / ruff / mypy) | Pass (224 / clean / clean) |
| E2E core flows | Missing (auth + legal only; CI e2e often skipped) |
| Private beta ready? | **Not yet** — close Top 5 blockers first |
| Real-data ML ready? | **No** — keep rules/Tier-0; collect consented data |

### Top 5 blockers to private beta

1. **Journal encryption cutover + honest privacy copy** — code/ADR done; prod still plaintext (0 rows in `mindmap_journal_user_keys`); `/privacy` claims application-level encryption.
2. **Ops observability & secret hygiene** — Sentry inert without DSN; confirm key rotation; set `NEXT_PUBLIC_APP_URL` for production; enable leaked-password protection.
3. **Apply pending prod migrations (028–030)** — live DB stopped at 027; repo has voice-transcript minimization, anon GraphQL lockdown, `pg_net` relocate, privacy-settings-on-signup.
4. **Retention loop for daily habit** — only 1 sign-in in last 30 days among 22 users; local notifications exist on native only; web re-engagement and invite/onboarding polish needed before 25–40 testers.
5. **Beta packaging** — waitlist/invite gate missing (open signup on public landing), core-flow E2E absent, wearables still marketed on landing despite “coming soon” in settings, Capacitor store shells incomplete.

### ML verdict (one paragraph)

The `ml/` package is a serious, safety-oriented research scaffold (synthetic personas, sklearn `ForecastModel`, Tier-0 descriptive summaries, verified mindmap graph pipeline, 224 passing tests). **Nothing learned should be marketed or promoted:** live summaries are `tier0_descriptive_v1` (many abstentions), predictions are `v1_rule_extended` from the TypeScript rule engines, and the DB has **~27 check-in rows / 5 users / no ML-training consent type**. Training a meaningful population model is not feasible until ~30–50 active users × 6–8 weeks of consented data. For beta: **ship rule-based + Tier-0 only**; add explicit ML-training consent; harvest clean data; train later on CPU (local → Colab/HF Jobs → optional AWS batch).

---

## 1. Current state

### 1.1 What works (verified)

| Area | Evidence |
|------|----------|
| **Production deploy** | Vercel project `mind-map`, production READY from `main` @ `28a00da` (2026-11-05). Domains: `getmindmapplus.app` (+ www / .com redirects), `mind-map-bice-nine.vercel.app`. No failed builds in the reported window. |
| **Landing + marketing** | Public `/` with trust copy, medical disclaimer footer, CTA to signup/check-in. Live site reachable. |
| **Auth** | Signup, login, email confirm (OTP + PKCE `code`), password reset, resend for unconfirmed email. Middleware protects `(app)` routes; consent → onboarding gates. |
| **Core product surfaces** | `/today` guided check-in, `/baseline` (10-day unlock), journal, insights, mindmap, medications, routines, goals, companion, settings, crisis resources, legal pages. |
| **RLS** | Enabled on tables; security advisors reported **0 ERROR**-level missing-RLS issues historically. Policy bugs from migration 011 fixed in `023_rls_policy_fixes.sql`. |
| **Crisis detection** | Keyword matcher in `frontend/lib/crisis-detection.ts`, wired into AI chat / journal / companion; unit-tested; `/crisis-resources` page. |
| **Disclaimers** | `/medical-disclaimer`, `/ai-disclosure`, `/privacy`, `/terms`, `/data-deletion`, `/support`. Consent funnel links them. |
| **AI rate limits** | Migration `024` + `rpc_consume_ai_quota`; chat/reflection/voice/reports quota-gated (429). |
| **Account deletion** | Hard delete via service role + FK cascade (`026_account_deletion_cascade.sql`); not request-only. |
| **Data export** | `exportUserData` + `GET /api/export`. |
| **Analytics consent** | PostHog opt-out by default; Vercel Analytics gated behind `analytics_opt_in`. |
| **Local notifications** | Capacitor LocalNotifications wired (settings → `mindmap_reminders`); native-only (web no-op). |
| **Stub `/api/v1`** | Removed from tree. |
| **Insight guardrails** | Minimum-data thresholds + feedback (`025_insight_feedback.sql`). |
| **PWA** | `manifest.json` + `/sw.js` route; installable. |
| **ML research package** | `ml/` with uv, CI gate, synthetic eval, batch serving CLIs, graph pipeline. |

### 1.2 Half-built / conditional

| Area | Status |
|------|--------|
| **Journal encryption** | Fully coded (AES-256-GCM envelope, migration 027, backfill script). **Inactive in prod:** master key unset → 3 journal rows plaintext, 0 wrap keys. Privacy page already claims encryption. |
| **ML graph / summary crons** | GitHub Actions workflows exist; stay inert without `SUPABASE_SERVICE_ROLE_KEY` (and optional Anthropic / decrypt secrets). Live summaries exist as Tier-0 rules. |
| **Python prediction batch** | `score_batch` exists; **no cron**. App writes predictions via TS `v1_rule_extended`. |
| **Offline sync** | Real queue, **journal writes only**. Check-ins / meds fail offline. |
| **Sentry** | Instrumented; **inert** without `NEXT_PUBLIC_SENTRY_DSN`. |
| **Push notifications** | Dependency + Capacitor config only; not scheduled/registered in app code. |
| **Capacitor native** | Hosted-mode config → `getmindmapplus.app`. iOS scaffolding parked (no Mac); no full `ios/`/`android/` trees for store. |
| **Provider / sharing** | Schema + RPCs exist; not a beta focus. |
| **Wearables** | Tables + settings “coming soon”; **landing still markets wearables**. |
| **Edge functions** | Live Supabase lists `process-export`, `process-deletion`, `send-reminder`, `generate-insight` + crons. **Not present in this git tree** — treat as dashboard-only / untracked drift until sourced. |
| **Unmerged preview** | Branch `claude/determined-goldberg-u6emhs` (“portfolio metrics snapshot”) — not on production. |

### 1.3 Broken or misleading

| Issue | Detail |
|-------|--------|
| **`pnpm lint` fails** | Next 16 removed `next lint`; script still invokes it → `Invalid project directory …/lint`. `next.config.mjs` still has deprecated `eslint` key. CI does **not** run lint (only typecheck + unit tests). |
| **Privacy copy vs reality** | `/privacy` claims application-level journal encryption; prod is plaintext until cutover. |
| **Landing overclaims** | Hero/features list Wearables as if available. |
| **Prod migration lag** | Live reported through `027_journal_encryption_user_keys`; repo also has `028`, `029`, `029b`, `030` unapplied (or at least not reflected in the live snapshot). |
| **Runtime noise** | Occasional `Failed to find Server Action` (stale client tabs after deploy) — minor UX, not a data bug. |
| **`NEXT_PUBLIC_APP_URL` unset in production** | Auth redirects fall back to request origin (usually OK on primary domain; brittle for multi-domain / email links). |
| **Engagement near-zero** | 22 users, **1 sign-in in last 30 days**; 27 `mindmap_entries` from 5 users; only ~2 near a 10-day baseline. Product loop not proven. |
| **No waitlist / invite gate** | Public signup is open — fine for friends, risky for uncontrolled PHI-like intake before trust gates close. |
| **E2E thin** | Playwright: auth routes, authenticated smoke, legal pages. No check-in → journal → insights → meds path. CI e2e skipped until repo Variables set. |
| **Shared DB pollution** | Unrelated `athlete` schema in same Supabase project (advisor noise; separation risk). |
| **Duplicate indexes / RLS perf** | Advisors: 132 per-row `auth.uid()` policies, 335 overlapping permissive policies, duplicate unique indexes on `mindmap_entries(user, date)` (reported ×4). |

### 1.4 Local verification results (this audit)

Run on clean checkout, 2026-12-15:

| Command | Result |
|---------|--------|
| `pnpm install --frozen-lockfile` (frontend) | Pass |
| `pnpm typecheck` | Pass |
| `pnpm test` | **68 pass, 1 skipped** (account-deletion cascade skipped without live env), **0 fail** |
| `pnpm build` | Pass (37 routes; middleware deprecation warning; invalid `eslint` config warning) |
| `pnpm lint` | **Fail** — Next 16 CLI no longer provides `lint` |
| `uv sync --locked` + `uv run pytest` (ml) | **224 passed** |
| `uv run ruff check .` | Pass |
| `uv run mypy` | Pass (61 source files) |

---

## 2. Trust & safety gaps (mental-health / sensitive data)

### 2.1 Auth & access

| Control | Status | Gap |
|---------|--------|-----|
| Supabase Auth (email/password) | Working | Confirm leaked-password protection **ON** (advisor: still off; may need Pro). |
| Session middleware | Working | Authenticated redirect away from `/login`/`/signup` is dead code (paths are public and return early). |
| Service role | Server-only patterns in deletion/export/cron | Confirm no key reuse from old chat leaks; rotate if uncertain. |
| Provider RPCs | `SECURITY DEFINER` intentional | Advisors flag **7** DEFINER functions callable by `authenticated` (`fn_provider_detail_level`, `lookup_provider`, `rpc_consume_ai_quota`, 4 provider read RPCs). Re-audit grants + `search_path` before inviting clinicians or broadening sharing. |

### 2.2 RLS & database

- **Good:** RLS on all MindMap tables; historical ERROR-level advisors clean; migration 023 closed audit-log OR-clause and provider/geo leaks.
- **Gaps:**
  - Apply **028–030** to production (voice transcript minimization, anon GraphQL lockdown, `pg_net` relocate, privacy settings on signup).
  - `pg_net` still registered in `public` until 029b.
  - Perf debt (auth.uid() wrapping, overlapping policies, duplicate indexes) — not beta-blocking but will hurt at scale.
  - **`athlete` schema** in same DB: isolate or drop before enterprise/compliance conversations.

### 2.3 Secrets in repo

- **No committed `.env` or live keys found** in tracked source. Examples only.
- Historical risk: keys pasted in chat (called out in older plans). Treat **rotation as still unverified** from the repo alone.
- Edge functions live on Supabase but **not versioned here** → secret/config drift risk.

### 2.4 Encryption (at rest / in transit / field-level)

| Layer | Reality |
|-------|---------|
| In transit | TLS via Vercel + Supabase (claim OK). |
| Disk at rest | Supabase/Postgres provider encryption (claim OK; not app-controlled). |
| Field-level journals | **Code ready, prod OFF.** Live: plaintext `content`, empty `body_encrypted`, zero DEK rows. |
| Voice transcripts | Migration 028 in repo minimizes retention; confirm applied. Same plaintext risk class as journals until done. |
| Privacy marketing | **Must not claim app-level encryption until cutover + backfill succeed.** |

**Cutover checklist (from ADR-001 / resume notes):** apply 027 if needed → generate `JOURNAL_ENCRYPTION_MASTER_KEY` → set on Vercel → verify new writes encrypt → backfill → then (follow-up) ML decrypt path (ADR-002) so graph cron does not skip encrypted journals.

### 2.5 Crisis, disclaimers, AI safety

| Control | Status |
|---------|--------|
| Crisis keyword detection + resources | Present and tested (not a clinical screen). |
| Medical / AI disclosure pages | Present; consent requires acknowledgment. |
| AI rate limits | Present; **fail-closed** on RPC errors (503, no Anthropic call). |
| “No diagnosis” framing in engines | Present in TS + Python safety gate. |
| International crisis numbers | US-centric (988 / 741741 / 911) — OK for US private beta; expand later. |

### 2.6 Export & deletion

| Control | Status |
|---------|--------|
| Export | Working (settings + API). |
| Deletion cascade | Code path real; **needs one prod-like / TestFlight proof** before inviting strangers. |
| Live edge `process-deletion` / `process-export` | Present in Supabase dashboard per live check; **not in git** — reconcile source of truth (app Server Actions vs edge). |

### 2.7 Consent for ML training

`consent_records.consent_type` CHECK allows only:

`terms_of_service | privacy_policy | data_sharing | analytics_collection | email_notifications | push_notifications`

**There is no `ml_training` (or similar) consent type.** Live data confirms no such grants. Do **not** train on user data until:

1. Migration adds an explicit opt-in consent type + UI, and  
2. Training/export pipelines filter on that consent.

### 2.8 Monitoring

Sentry code is wired but **blind in production** until DSN is set. For a mental-health beta, silent 500s on check-in/auth/deletion are unacceptable.

---

## 3. ML pipeline

### 3.1 Where it lives

```
ml/                          # Decoupled Python package (uv / pyproject)
  mindmap_ml/
    synthetic/               # Personas with known ground-truth effects
    features/                # Declarative feature spec
    models/forecast.py       # sklearn LogisticRegression + calibration
    eval/                    # Baseline port of TS engines + harness
    insights/                # Tier-0 descriptive + naive forecast
    graph/                   # Verified mindmap (ingest → generate → verify)
    serving/                 # Batch → Supabase upserts
    safety/                  # Abstention + output gate + crisis
  tests/                     # 224 passing tests
```

Frontend TypeScript engines (`prediction-engine.ts`, `insights-engine.ts`, `correlation-engine.ts`) are the **live** risk/insight path (`model_version = v1_rule_extended`). Python mirrors them for eval and optional batch.

### 3.2 Data it trains / validates on

| Source | Role | Live reality |
|--------|------|--------------|
| Synthetic personas (8) | Primary train/eval today | Documented; only honest GT pre-users |
| Graph gold set (~21 cases) | Verifier calibration | Committed calibrator JSON only |
| Real Supabase entries | Intended later | **~27 entries / 5 users** — far below promotion gate |
| ML training consent | Required for real train | **Does not exist in schema** |

`PRODUCTION_READINESS.md` and `REAL_ML_TRAINING_AND_HOSTING_HANDOFF.md` both require ~**30–50 users × ≥6–8 weeks** (and enough positive events per outcome) before promoting a learned model. Current engagement makes that **months away**, not a pre-beta task.

### 3.3 Model types

| Model | Type | Served to users? |
|-------|------|------------------|
| TS `v1_rule_extended` | Rule engine | **Yes** (writes `mindmap_predictions`) |
| Python `RuleBaselineModel` | Port of TS rules | Eval / optional batch |
| `ForecastModel` | sklearn impute→scale→L2 logistic→sigmoid calibration + shrinkage | **No** (synthetic LUO only; no joblib in repo) |
| Tier-0 descriptive / naive forecast | Stats + abstention | **Yes** via summary batch → `mindmap_ml_summaries` (`tier0_descriptive_v1`; live: 9/16 abstained) |
| Graph pipeline | LLM/rules generate + external verify + calibrator | Cron exists; depends on secrets + journal plaintext/decrypt |

Documented synthetic leave-user-out: anxiety/mood improve vs baseline; **migraine ranking remains weak** (~0.5 AUROC). Do not overclaim.

### 3.4 How to run training / eval (today)

```bash
cd ml && uv sync
uv run pytest
uv run python -m mindmap_ml.synthetic.generate
uv run python -m mindmap_ml.eval.run          # baseline calibration
uv run python -m mindmap_ml.eval.compare      # ML vs baseline, leave-user-out
uv run python -m mindmap_ml.serving.score_batch --synthetic --dry-run
uv run python -m mindmap_ml.graph.evaluate
```

There is **no first-class “train → write versioned artifact → promote” CLI** for production; `ForecastModel.fit()` runs inside eval/compare. Artifacts dirs are gitignored (except graph calibrator).

### 3.5 Wiring into the app

```
GitHub Actions (ml-summary-cron, ml-graph-cron)
        → Supabase tables
        → Next.js read-only actions (/insights, /mindmap)

Predictions: still computed in-app by TypeScript rules (no Python score cron)
```

Crons skip when service-role secret missing. Internal decrypt API for ML journals exists (`/api/internal/ml/journal-entries`) for post-encryption world (ADR-002).

### 3.6 Realistic ML path (recommended)

**Do not train for private beta.** Sequence:

1. **Beta = rules_only + Tier-0 descriptive** — already matches live behavior; frame UI as “experimental pattern support,” never “AI diagnosis” or “clinically validated ML.”
2. **Add `ml_training` consent** (migration + settings toggle, default off) before any export of user rows for research.
3. **Instrument data quality** — continuous calendar, missingness flags, outcome definitions per `DATA_DICTIONARY.md` / `LABELS_AND_INSTRUMENTS.md`.
4. **Collect** until gate: ~30–50 weekly-active loggers × 6–8 weeks, enough events for migraine/anxiety/mood labels.
5. **Train offline on CPU** (tabular sklearn — no GPU needed):
   - **Local / laptop:** `uv run` eval.compare + fit; fine for experiments.
   - **Google Colab / HF Jobs:** free/cheap CPU notebooks for leave-user-out + walk-forward when local data export is consented and de-identified.
   - **AWS later (optional):** SageMaker Training + ECS Fargate batch per `REAL_ML_TRAINING…` — only after shadow eval beats Tier-0 on AUROC **and** ECE.
6. **Shadow mode** — write `ml_assistive` predictions to DB without showing them; reconcile prospectively.
7. **Promote** only via pre-registered `VALIDATION_PLAN.md` gates; keep rules fallback forever.

**Compute:** first model is CPU-minutes-to-hours on a laptop/Colab. GPU/HF Spaces are unnecessary until (if ever) sequence/LLM features replace tabular risk — and those still must pass the same abstention/calibration/safety gates.

---

## 4. PWA / Capacitor / waitlist readiness

| Item | Status | Beta need |
|------|--------|-----------|
| Installable PWA | Yes | Primary beta vehicle |
| Service worker | Yes | Smoke-test update prompt |
| Waitlist / invite-only | **Missing** | Add simple invite code or closed waitlist before 25–40 strangers |
| Landing honesty | Wearables overclaim | Soften copy |
| iOS TestFlight | Parked (no Mac) | Optional for private beta if PWA suffices; required for App Store |
| Android | Not scaffolded | Defer |
| App Store checklist | `docs/app-store-checklist.md` | Follow when Mac available |
| Hosted Capacitor URL | `getmindmapplus.app` | Align env (`NEXT_PUBLIC_APP_URL`) |

---

## 5. Prioritized milestone plan

Effort is rough engineering intensity (not calendar estimates): **S** = small focused change, **M** = multi-file / ops coordination, **L** = multi-day subsystem.

### Milestone 0 — Trust cutover (must before inviting beyond close friends)

**Goal:** Claims match reality; silent failures visible; DB migrations caught up.

| # | Task | Effort | Acceptance |
|---|------|--------|------------|
| M0.1 | Confirm/rotate Supabase + Anthropic + Vercel + GH Actions secrets | S (ops) | New keys in all envs; old keys disabled; crons can authenticate |
| M0.2 | Set `NEXT_PUBLIC_APP_URL=https://getmindmapplus.app` (and Sentry DSN) on Vercel | S | Auth emails/links stable; Sentry receives a test error |
| M0.3 | Journal encryption cutover per ADR-001 | M | New journals: `content` null, ciphertext present; export still plaintext to user; `/privacy` accurate |
| M0.4 | Apply migrations 028, 029, 029b, 030 to prod | M | Advisors for anon GraphQL / pg_net improve; privacy settings provisioned; voice retention policy live |
| M0.5 | Enable leaked-password protection | S (ops) | Advisor WARN cleared |
| M0.6 | Soften landing wearables copy; add footer “not medical advice” consistency check | S | Landing does not imply live wearable sync |
| M0.7 | One end-to-end deletion + export dry-run on a throwaway account | S | Account + rows gone; export JSON complete |

**Exit:** You would be comfortable storing a stranger’s journal in this system.

---

### Milestone 1 — Private beta packaging (~25–40 testers)

**Goal:** Controlled intake, habit loop, enough product quality to learn.

| # | Task | Effort | Acceptance |
|---|------|--------|------------|
| M1.1 | Invite gate or waitlist (code + landing CTA) | M | Signup requires valid invite **or** waitlist capture with no open flood |
| M1.2 | Onboarding polish: &lt;90s check-in path, Day N / 10 baseline UX verified on prod | M | 5 internal dogfooders complete Day 1 unaided; baseline unlock works |
| M1.3 | Re-engagement: email or web push strategy for non-native users; confirm native local notifications in TestFlight/PWA-where-possible | M | Documented reminder path for ≥80% of beta cohort |
| M1.4 | Playwright E2E: check-in → journal → insights → medications; enable CI Variables | M | Specs in `frontend/e2e/core-flows.spec.ts`; green in CI once Variables + E2E secrets set (see `frontend/e2e/README.md`) |
| M1.5 | Fix or replace `pnpm lint` (ESLint flat config **or** remove script and document typecheck-as-gate) | S | `pnpm lint` does not fail the world; CI policy clear |
| M1.6 | Beta instrumentation: activation, D1/D7 check-in, baseline completion, insight feedback rates | S | Dashboard or SQL views answer retention weekly — PostHog events + migration `035_beta_analytics_views.sql` (service_role) |
| M1.7 | Support path: `/support` monitored; crisis copy reviewed once by a human | S | Response SLA for beta (48h email) in `/support` + `docs/BETA_SUPPORT.md` |
| M1.8 | Reconcile Supabase edge functions into git **or** document them as canonical ops | M | No mystery deletion/export paths |

**Exit:** 25–40 invited testers; ≥40% complete 3+ check-ins in week 1; zero critical trust incidents.

---

### Milestone 2 — Private beta learning loop (during beta)

**Goal:** Prove the habit + insight value; gather consented research data.

| # | Task | Effort | Acceptance |
|---|------|--------|------------|
| M2.1 | Add `ml_training` consent type + settings UI (default off) | M | CHECK constraint + UI + export filter |
| M2.2 | Offline queue for check-ins (± med logs) | M | Airplane-mode check-in syncs on reconnect |
| M2.3 | Insight quality pass using feedback table; tune thresholds | M | Abstention copy clear; false-confidence complaints drop |
| M2.4 | Enable mindmap graph cron only after encryption + ML decrypt (ADR-002) | M | Graphs non-empty for active journalers; no plaintext leak in logs |
| M2.5 | Interview 8–12 testers (see `DEVELOPMENT_PLAN.md` questions) | S (research) | Written synthesis: retention drivers + trust fears |
| M2.6 | Advisor perf cleanup: duplicate indexes on `mindmap_entries`; wrap hot policies | M | Duplicate unique indexes gone; no behavior change |

**Exit:** Clear go/no-go for public beta; dataset policy ready.

---

### Milestone 3 — Public launch readiness

**Goal:** Open or waitlist-public launch without clinical claims.

| # | Task | Effort | Acceptance |
|---|------|--------|------------|
| M3.1 | Legal review of privacy/terms/disclaimers (human counsel) | L (external) | Signed-off copy |
| M3.2 | Abuse controls: tighter signup (CAPTCHA/rate), AI cost alarms | M | **Done (app):** fail-closed AI quota + signup rate limit; CAPTCHA/cost alarms optional follow-up |
| M3.3 | Status page / uptime expectations; backup/restore drill | M | Documented RPO/RTO |
| M3.4 | Optional TestFlight / Play closed testing | L | Store listing matches wellness framing (`docs/app-store-checklist.md`) |
| M3.5 | Public waitlist → gradual rollout | M | Capacity + support scaled |
| M3.6 | Drop or fully isolate `athlete` schema | S | Single-product DB |

**Exit:** Public marketing allowed; still **no** HIPAA/SOC 2 claims without BAAs + audit.

---

### Milestone 4 — Real ML (post-data only)

**Goal:** Promote `ml_assistive` only if it beats Tier-0.

| # | Task | Effort | Acceptance |
|---|------|--------|------------|
| M4.1 | Consented export → canonical dataset builder (calendar-correct labels) | L | Reproducible dataset version |
| M4.2 | Train `ForecastModel` on CPU (local or Colab/HF Jobs) | M | Versioned artifact + metrics report |
| M4.3 | Walk-forward + leave-user-out vs `VALIDATION_PLAN` gates | M | AUROC ≥ baseline **and** ECE ≤ baseline per outcome |
| M4.4 | Shadow inference cron → reconcile outcomes | M | 2+ weeks shadow without user-facing change |
| M4.5 | Optional AWS batch plane | L | Only if ops needs it; not required to learn |
| M4.6 | Expand graph gold set toward ~200 dual-annotated claims | L | False-accept rate trusted |

**Exit:** Learned layer behind flag; rules fallback remains default on abstain/failure.

---

## 6. Explicit non-goals (frozen until gates pass)

- Clinical validation claims, diagnosis language, medication advice  
- HIPAA / SOC 2 marketing without BAAs + auditor  
- Wearable OAuth as a launch dependency  
- Provider/B2B dashboards as beta scope  
- Training production models on synthetic data  
- GPU/LLM “health prediction” shortcuts that skip calibration/abstention  
- Panic cloud migration solely for ML compute  

---

## 7. Suggested immediate next actions (owner)

1. **Ops (today):** Sentry DSN, `NEXT_PUBLIC_APP_URL`, confirm secret rotation, leaked-password toggle.  
2. **Encryption cutover** on a maintenance window; fix privacy copy if anything fails.  
3. **Apply 028–030**; re-run Supabase advisors.  
4. **Ship invite/waitlist** + landing honesty PR.  
5. **Dogfood** 10-day baseline with 3–5 people before expanding to 25–40.  
6. **Park learned ML**; keep Tier-0 + rules; design consent for later.

---

## 8. Sources & verification map

| Claim source | Used how |
|--------------|----------|
| Repo `main` @ `28a00da` | Code paths, migrations 001–030, CI, ML package |
| Local commands (this run) | Install, typecheck, unit tests, build, ML pytest/ruff/mypy |
| Live Vercel read-only | Project `mind-map`, domains, READY deploy, env gap, runtime error note, preview branch |
| Live Supabase read-only | 51 tables, RLS, migration watermark 027, 4 edge functions, row counts, consent types, encryption inactivity, advisors, 22 users / 1 recent sign-in |
| Prior docs | `LAUNCH_READINESS_AUDIT.md` (partially stale), `DEVELOPMENT_PLAN.md`, `docs/resume-here.md`, ADR-001, `ml/*` handoffs, `docs/app-store-checklist.md` |

**Stale items in older audits (do not re-fix):** stub `/api/v1`, “deletion only inserts a request,” “notifications never imported,” “no AI rate limit,” “no Sentry code,” “encryption columns unwired.”

---

*This document is an engineering readiness plan, not a legal opinion. Mental-health data deserves counsel review before broad distribution.*
