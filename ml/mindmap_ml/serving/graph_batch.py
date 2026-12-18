"""Daily batch: journal entries -> verified mindmap -> upsert to Supabase.

Runs the text->verified-mindmap pipeline (Stages 1-3) over each journal entry
and writes one artifact per entry to ``mindmap_graphs``; the Next app only
reads them. Idempotent on (user_id, source_table, source_id, pipeline_version):
re-running refreshes a changed entry's row in place rather than accumulating.

``content_sha`` lets a run SKIP entries whose text is unchanged since the last
build -- the pipeline's LLM extractor is the expensive step, so this keeps the
daily job proportional to what actually changed. Dry-run prints without writing.
Pure ``build_graph_rows`` / ``filter_changed`` are unit-tested; the CLI wires
the reader + sink.

The verified artifact is the safety boundary: nodes/edges are extracted from
the user's OWN text and pass Stage-3 verification (fail-closed) before landing
here, so there is no second output gate -- an abstained entry writes a row with
``abstained=true`` and an empty graph rather than being silently dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from ..graph.generate import LLMClient
from ..graph.pipeline import run_pipeline
from ..graph.verify import Entailment

USER_COL = "user_id"
ID_COL = "id"
DATE_COL = "entry_date"
CONTENT_COL = "content"


def content_sha(text: str) -> str:
    """Stable digest of the source text — the skip-unchanged key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _lookback_since() -> str:
    """ISO-8601 watermark for the incremental pull: now minus the lookback
    window (``ML_JOURNAL_LOOKBACK_DAYS``, default 7). Generous relative to the
    daily cron so an edited entry is always re-pulled; the content_sha skip
    dedups the overlap. Use --all (no watermark) for backfill or recovery."""
    days = int(os.environ.get("ML_JOURNAL_LOOKBACK_DAYS", "7"))
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def _entry_date_str(value: Any) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def filter_changed(journal: pd.DataFrame, existing_shas: dict[str, str]) -> pd.DataFrame:
    """Drop journal rows whose content_sha already matches a persisted graph.

    ``existing_shas`` maps ``str(source_id) -> content_sha`` (from
    :func:`supabase_io.read_graph_shas`). An empty map builds everything.
    """
    if journal.empty:
        return journal
    keep = journal.apply(
        lambda r: existing_shas.get(str(r[ID_COL])) != content_sha(r[CONTENT_COL]),
        axis=1,
    )
    return journal[keep].reset_index(drop=True)


def build_graph_rows(
    journal: pd.DataFrame,
    *,
    extractor_client: LLMClient | None = None,
    entailment: Entailment | None = None,
) -> list[dict[str, Any]]:
    """Pure: one verified-mindmap upsert row per journal entry.

    ``extractor_client`` / ``entailment`` are injectable so tests run offline
    (the rule-skeleton generator + lexical grounder need no key/network).
    """
    if journal.empty:
        return []
    now_iso = datetime.now(UTC).isoformat()
    rows: list[dict[str, Any]] = []
    for r in journal.to_dict("records"):
        content = r[CONTENT_COL]
        if not isinstance(content, str) or not content.strip():
            continue
        art = run_pipeline(
            content,
            user_id=str(r[USER_COL]),
            source_type="journal",
            extractor_client=extractor_client,
            entailment=entailment,
        )
        rows.append(
            {
                "user_id": str(r[USER_COL]),
                "doc_id": art.doc_id,
                "mindmap_id": art.mindmap_id,
                "source_type": "journal",
                "source_table": "mindmap_journal_entries",
                "source_id": str(r[ID_COL]),
                "entry_date": _entry_date_str(r.get(DATE_COL)),
                "content_sha": content_sha(content),
                "abstained": bool(art.abstained),
                "payload": art.to_dict(),
                "pipeline_version": art.pipeline_version,
                "verifier_versions": art.verifier_versions,
                "updated_at": now_iso,
            }
        )
    return rows


def run_graph_batch(
    journal: pd.DataFrame,
    *,
    existing_shas: dict[str, str] | None = None,
    extractor_client: LLMClient | None = None,
    entailment: Entailment | None = None,
    dry_run: bool = True,
    sink: Any | None = None,
) -> list[dict[str, Any]]:
    """Filter unchanged, build rows, and (unless dry-run) upsert via ``sink``."""
    if existing_shas:
        journal = filter_changed(journal, existing_shas)
    rows = build_graph_rows(journal, extractor_client=extractor_client, entailment=entailment)
    if dry_run or sink is None:
        return rows
    sink.upsert(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="MindMap verified-mindmap batch (journal -> graph).")
    ap.add_argument("--dry-run", action="store_true", help="print rows; do not write")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic journal text instead of Supabase")
    ap.add_argument("--all", action="store_true", help="rebuild every entry (ignore content_sha skip)")
    ap.add_argument("--llm", action="store_true", help="use the Anthropic extractor + grounder (needs key)")
    ap.add_argument(
        "--check-config",
        action="store_true",
        help="preflight: validate Supabase URL/key shape without printing secrets; exit 0/1",
    )
    ap.add_argument(
        "--health-artifact",
        default="batch-health-graph.json",
        help="write structured batch health JSON (+ .md) to this path",
    )
    args = ap.parse_args()

    from .batch_health import emit_batch_health, new_stats
    from .config_check import check_supabase_config, format_check_report

    if args.check_config:
        if args.synthetic:
            print("config check skipped for --synthetic (no Supabase credentials required)")
            raise SystemExit(0)
        result = check_supabase_config()
        print(format_check_report(result))
        raise SystemExit(0 if result.ok else 1)

    stats = new_stats("graph_batch", dry_run=args.dry_run, synthetic=args.synthetic)
    extractor_client: LLMClient | None = None
    entailment: Entailment | None = None
    if args.llm:
        from ..graph.generate import AnthropicExtractor
        from ..graph.verify import make_entailment

        extractor_client = AnthropicExtractor()
        entailment = make_entailment(prefer_llm=True)

    try:
        if args.synthetic:
            journal = pd.DataFrame(
                [
                    {"id": "00000000-0000-0000-0000-000000000001", "user_id": "synthetic-user",
                     "entry_date": "2026-01-01",
                     "content": "I was anxious about work and I slept badly. My migraine came back because I only slept three hours."},
                    {"id": "00000000-0000-0000-0000-000000000002", "user_id": "synthetic-user",
                     "entry_date": "2026-01-02",
                     "content": "Felt calmer today after a walk outside. Work is still a black hole swallowing my time."},
                ]
            )
            sink = None
            existing: dict[str, str] = {}
        else:
            cfg = check_supabase_config()
            if not cfg.ok:
                print(format_check_report(cfg), file=sys.stderr)
                stats.errors.append("misconfigured_supabase_credentials")
                emit_batch_health(stats, artifact_path=args.health_artifact)
                raise SystemExit(2)

            from .supabase_io import (
                SupabaseGraphSink,
                get_client,
                read_graph_shas,
                read_journal_entries,
            )

            client = get_client()
            # Incremental by default: pull only entries updated within the lookback
            # window (bounds plaintext exposure from the decrypt endpoint; the
            # content_sha skip below still dedups unchanged entries). --all pulls the
            # full history, which is also what a first-run backfill needs.
            since = None if args.all else _lookback_since()
            journal = read_journal_entries(client, since=since)
            existing = {} if args.all else read_graph_shas(client)
            sink = None if args.dry_run else SupabaseGraphSink(client)

        stats.users_scanned = int(journal[USER_COL].nunique()) if not journal.empty else 0
        rows = run_graph_batch(
            journal,
            existing_shas=existing,
            extractor_client=extractor_client,
            entailment=entailment,
            dry_run=args.dry_run,
            sink=sink,
        )
        stats.rows_built = len(rows)
        stats.abstained = sum(1 for r in rows if r["abstained"])
        stats.rows_written = 0 if (args.dry_run or sink is None) else len(rows)
        # Graph batch has no 10-day eligibility concept; leave eligible at 0.
        n_abstained = stats.abstained
        n_users = stats.users_scanned
        print(f"built {len(rows)} mindmaps ({n_abstained} abstained) for {n_users} users")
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
