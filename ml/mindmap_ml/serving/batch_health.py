"""Structured batch-run health stats (no user PII / notes).

Emitted to stdout as a single JSON line plus a human summary, and appended to
``GITHUB_STEP_SUMMARY`` when running under GitHub Actions.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class BatchRunStats:
    job: str
    started_at: str
    finished_at: str | None = None
    users_scanned: int = 0
    users_eligible_ge_10: int = 0
    rows_built: int = 0
    rows_written: int = 0
    abstained: int = 0
    safety_gate_drops: int = 0
    errors: list[str] = field(default_factory=list)
    dry_run: bool = False
    synthetic: bool = False

    def finish(self) -> None:
        self.finished_at = datetime.now(UTC).isoformat()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Cap error list; never allow accidental long payloads.
        d["errors"] = list(self.errors)[:20]
        d["error_count"] = len(self.errors)
        return d


def new_stats(job: str, *, dry_run: bool = False, synthetic: bool = False) -> BatchRunStats:
    return BatchRunStats(
        job=job,
        started_at=datetime.now(UTC).isoformat(),
        dry_run=dry_run,
        synthetic=synthetic,
    )


def emit_batch_health(stats: BatchRunStats, *, artifact_path: str | Path | None = None) -> None:
    """Print structured health stats; optionally write a summary artifact file."""
    if stats.finished_at is None:
        stats.finish()
    payload = stats.to_dict()
    # Machine-readable single line for log scrapers / Actions.
    print(f"BATCH_HEALTH {json.dumps(payload, sort_keys=True)}")
    human = (
        f"[batch_health] job={stats.job} users_scanned={stats.users_scanned} "
        f"eligible_ge_10={stats.users_eligible_ge_10} rows_built={stats.rows_built} "
        f"rows_written={stats.rows_written} abstained={stats.abstained} "
        f"safety_gate_drops={stats.safety_gate_drops} errors={len(stats.errors)} "
        f"dry_run={stats.dry_run} synthetic={stats.synthetic}"
    )
    print(human)

    summary_md = (
        f"### ML batch health — `{stats.job}`\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Started | {stats.started_at} |\n"
        f"| Finished | {stats.finished_at} |\n"
        f"| Users scanned | {stats.users_scanned} |\n"
        f"| Users eligible (≥10 days) | {stats.users_eligible_ge_10} |\n"
        f"| Rows built | {stats.rows_built} |\n"
        f"| Rows written | {stats.rows_written} |\n"
        f"| Abstained | {stats.abstained} |\n"
        f"| Safety-gate drops | {stats.safety_gate_drops} |\n"
        f"| Errors | {len(stats.errors)} |\n"
        f"| Dry-run | {stats.dry_run} |\n"
        f"| Synthetic | {stats.synthetic} |\n"
    )
    if stats.errors:
        summary_md += "\n**Errors (no PII):**\n"
        for err in stats.errors[:20]:
            summary_md += f"- {err}\n"

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as fh:
            fh.write(summary_md)
            fh.write("\n")

    if artifact_path is not None:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Also drop a markdown twin next to the JSON for Actions artifact browsing.
        path.with_suffix(".md").write_text(summary_md, encoding="utf-8")
