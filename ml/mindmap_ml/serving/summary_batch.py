"""Daily batch: build a Tier-0 clinician summary per user → upsert to Supabase.

The app only reads `mindmap_ml_summaries`; this is the writer. Idempotent on
(user_id, period_end, model_version). Dry-run prints without writing. Pure
``build_summary_rows`` is unit-tested; ``run_summary_batch`` wires the sink.

Supports ``--check-config`` preflight (flags anon/JWT/mis-shaped keys without
printing secret values) and emits structured ``BATCH_HEALTH`` stats.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from ..config import TIER0_SUMMARY_VERSION
from ..reports.clinician_summary import BASELINE_DAYS, build_clinician_summary
from .batch_health import emit_batch_health, new_stats
from .config_check import check_supabase_config, format_check_report

USER_COL = "user_id"
DATE_COL = "entry_date"


def build_summary_rows(
    entries: pd.DataFrame,
    *,
    model_version: str = TIER0_SUMMARY_VERSION,
    meds: pd.DataFrame | None = None,
    routines: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
    sensations: pd.DataFrame | None = None,
    stats: Any | None = None,
) -> list[dict[str, Any]]:
    """One clinician-summary row per user (latest as-of = max entry_date)."""
    if entries.empty:
        if stats is not None:
            stats.users_scanned = 0
        return []
    df = entries.sort_values([USER_COL, DATE_COL])
    now_iso = datetime.now(UTC).isoformat()
    rows: list[dict[str, Any]] = []
    n_eligible = 0
    gate_drops = 0
    n_users = int(df[USER_COL].nunique())
    if stats is not None:
        stats.users_scanned = n_users

    for uid, g in df.groupby(USER_COL, sort=False):
        uid_s = str(uid)

        def _user_slice(
            frame: pd.DataFrame | None, *, user_id: str = uid_s
        ) -> pd.DataFrame | None:
            if frame is None or frame.empty:
                return None
            if USER_COL in frame.columns:
                return frame[frame[USER_COL].astype(str) == user_id].copy()
            # entry_id–keyed tables: join happens inside build_daily_frame via entries.
            return frame.copy()

        try:
            summary = build_clinician_summary(
                g.copy(),
                meds=_user_slice(meds),
                routines=_user_slice(routines),
                weather=_user_slice(weather),
                sensations=_user_slice(sensations),
            )
        except Exception as exc:  # noqa: BLE001 — batch must continue; no PII in message
            if stats is not None:
                stats.errors.append(f"user_build_failed:{type(exc).__name__}")
            continue

        gate_drops += int(getattr(summary, "safety_gate_drops", 0) or 0)
        logged = int(summary.completeness.get("logged_days", 0) or 0)
        if logged >= BASELINE_DAYS:
            n_eligible += 1

        dates = sorted(g[DATE_COL].tolist())
        rows.append({
            "user_id": uid_s,
            "period_start": str(dates[0]),
            "period_end": str(dates[-1]),
            "abstained": bool(summary.abstained),
            "payload": summary.to_dict(),
            "model_version": model_version,
            "source": "rules",
            "updated_at": now_iso,
        })

    if stats is not None:
        stats.users_eligible_ge_10 = n_eligible
        stats.rows_built = len(rows)
        stats.abstained = sum(1 for r in rows if r["abstained"])
        stats.safety_gate_drops = gate_drops
    return rows


def run_summary_batch(
    entries: pd.DataFrame,
    *,
    dry_run: bool = True,
    sink: Any | None = None,
    meds: pd.DataFrame | None = None,
    routines: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
    sensations: pd.DataFrame | None = None,
    stats: Any | None = None,
) -> list[dict[str, Any]]:
    rows = build_summary_rows(
        entries,
        meds=meds,
        routines=routines,
        weather=weather,
        sensations=sensations,
        stats=stats,
    )
    if dry_run or sink is None:
        if stats is not None:
            stats.rows_written = 0
        return rows
    written = sink.upsert(rows)
    if stats is not None:
        stats.rows_written = int(written) if isinstance(written, int) else len(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="MindMap Tier-0 clinician-summary batch.")
    ap.add_argument("--dry-run", action="store_true", help="print rows; do not write")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data instead of Supabase")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=150)
    ap.add_argument(
        "--check-config",
        action="store_true",
        help="preflight: validate Supabase URL/key shape without printing secrets; exit 0/1",
    )
    ap.add_argument(
        "--health-artifact",
        default="batch-health-summary.json",
        help="write structured batch health JSON (+ .md) to this path",
    )
    args = ap.parse_args()

    if args.check_config:
        # Synthetic/local runs do not need live credentials.
        if args.synthetic:
            print("config check skipped for --synthetic (no Supabase credentials required)")
            raise SystemExit(0)
        result = check_supabase_config()
        print(format_check_report(result))
        raise SystemExit(0 if result.ok else 1)

    stats = new_stats("summary_batch", dry_run=args.dry_run, synthetic=args.synthetic)
    meds = routines = weather = sensations = None
    try:
        if args.synthetic:
            from ..synthetic.generator import generate_dataset

            entries = generate_dataset(seed=args.seed, n_days=args.days)
            sink = None
        else:
            # Hard-fail misconfigured anon/JWT keys before any network I/O.
            cfg = check_supabase_config()
            if not cfg.ok:
                print(format_check_report(cfg), file=sys.stderr)
                stats.errors.append("misconfigured_supabase_credentials")
                emit_batch_health(stats, artifact_path=args.health_artifact)
                raise SystemExit(2)

            from .supabase_io import (
                SupabaseSummariesSink,
                get_client,
                read_body_sensations,
                read_entries,
                read_entry_routines,
                read_medication_adherence,
                read_weather_daily,
            )

            client = get_client()
            entries = read_entries(client)
            meds = read_medication_adherence(client)
            routines = read_entry_routines(client)
            weather = read_weather_daily(client)
            sensations = read_body_sensations(client)
            sink = None if args.dry_run else SupabaseSummariesSink(client)

        rows = run_summary_batch(
            entries,
            dry_run=args.dry_run,
            sink=sink,
            meds=meds,
            routines=routines,
            weather=weather,
            sensations=sensations,
            stats=stats,
        )
        n_abstained = sum(1 for r in rows if r["abstained"])
        n_users = entries[USER_COL].nunique() if not entries.empty else 0
        print(
            f"built {len(rows)} summaries ({n_abstained} abstained) for {n_users} users "
            f"(baseline={BASELINE_DAYS}d)"
        )
        if args.dry_run:
            for r in rows[:3]:
                print(json.dumps(r)[:600])
            print("(dry-run: nothing written)")
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        stats.errors.append(f"batch_failed:{type(exc).__name__}")
        emit_batch_health(stats, artifact_path=args.health_artifact)
        raise
    else:
        emit_batch_health(stats, artifact_path=args.health_artifact)


if __name__ == "__main__":
    main()
