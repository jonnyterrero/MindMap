# MindMap+ — Portfolio Metrics

**Source:** Supabase project `MindMap+_Backend` (ref: `zunpccwjghwpiljwwjpv`)
**Snapshot date:** 2026-11-28
**Scope:** `public` schema; `mindmap_entries` filtered to `deleted_at IS NULL`

---

## 1. Publishable metrics (✅)

| # | Metric | Value | Notes |
|---|---|---|---|
| 1 | Total longitudinal user-days logged | **27** | Distinct non-deleted rows in `mindmap_entries` |
| 2 | Number of real beta users (with ≥1 logged day) | **5** | Active loggers. `profiles` total = 22 (signed-up but not yet logging: 17) |
| 3 | Median logged days per user | **1** day | Across the 5 active loggers |
| 4a | Users with ≥7 logged days | **2** | Early longitudinal retention cohort |
| 4b | Users with ≥30 logged days | **0** | No month-long users yet |
| 5 | Duplicate daily records (same `user_id` + `entry_date`) | **0** | ✅ Validates the atomic upsert design — zero collisions across 27 rows |
| 6 | Check-in data completeness (aggregate, across all active users) | **~82.6% avg across core fields** | See §2 for the per-field breakdown |
| 10 | ML-consented user-days | **11** user-days from **13** consented users | Consent proxy = `user_privacy_settings.allow_ai_insights = true` |

### 1b. Infrastructure / reliability metrics (not in Postgres — need log sources)

| # | Metric | Where to pull it from | Status |
|---|---|---|---|
| 7 | RLS isolation tests passed | Test-suite output (Jest / pgTAP / supabase-cli) | **Not stored in DB.** Run your RLS test harness and paste the pass count here. |
| 8 | Dashboard/query p95 latency | Supabase `pg_stat_statements` / Vercel / Datadog | **Not available via public schema SQL.** Pull from Supabase project → Reports → Query Performance, or from your observability stack. |
| 9 | Check-in save success rate | Client telemetry (PostHog / Amplitude) or edge-function logs | **Not stored in DB.** This is client-side instrumentation. |

---

## 2. Check-in field completeness (aggregate only — no individual data)

Base: 27 non-deleted entries.

| Field | % of entries populated |
|---|---|
| `sleep_minutes` | 100.0% |
| `sleep_quality` | 70.4% |
| `mood_valence` | 96.3% |
| `anxiety` | 100.0% |
| `depression` | 14.8% |
| `focus` | 63.0% |
| `productivity` | 63.0% |
| `mindmap_score` (derived) | 85.2% |
| `notes` (free-text) | 25.9% |
| `hrv` | 0.0% |
| `therapy_minutes` | 0.0% |
| `outside_minutes` | 0.0% |

**Takeaway for portfolio:** core daily signals (sleep, mood, anxiety) exceed 95% fill; secondary signals (focus/productivity) ~63%; wearable/activity integrations (`hrv`, `therapy_minutes`, `outside_minutes`) are not yet wired up and skew the raw average — worth reporting the core fields separately.

---

## 3. Explicitly excluded from this report (❌ per spec)

- Symptom prevalence / anxiety / depression counts — low portfolio value, privacy concern.
- Individual health records — never appropriate for a public portfolio.

---

## 4. Methodology notes

- **Active user** = any user with ≥1 non-deleted row in `mindmap_entries`.
- **User-day** = one `(user_id, entry_date)` tuple in `mindmap_entries` where `deleted_at IS NULL`.
- **Duplicate check** = `GROUP BY user_id, entry_date HAVING COUNT(*) > 1`. A result of 0 confirms the upsert key is holding under current write load.
- **ML consent proxy** = `user_privacy_settings.allow_ai_insights = true`. No dedicated `ml_training` row exists in `consent_records` today (consent types present: `analytics_collection`, `data_sharing`, `privacy_policy`, `terms_of_service`). If you want a stricter ML consent signal, add a `ml_training_consent` consent_type and re-query.
- **Median** computed with `percentile_cont(0.5)`.

---

## 5. Caveats for the portfolio write-up

1. With n=5 active loggers and 27 user-days, present these as a **closed beta snapshot**, not a cohort study. The infrastructure story (zero duplicates, atomic upserts holding, RLS enforced) is stronger than the behavioral story at this stage.
2. The 17 signed-up-but-not-logging users are not necessarily churn — they may be pre-onboarding. Separate "signed up" from "activated" explicitly.
3. The 0% fill on wearable fields is a feature-gap, not a data-quality issue. Either exclude those rows from the completeness average or label them as "integration pending."
