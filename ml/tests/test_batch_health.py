"""Structured batch health emission (no PII)."""

import json
from pathlib import Path

from mindmap_ml.serving.batch_health import emit_batch_health, new_stats
from mindmap_ml.serving.summary_batch import build_summary_rows
from mindmap_ml.synthetic.generator import generate_dataset


def test_emit_writes_json_and_md(tmp_path: Path, capsys) -> None:
    stats = new_stats("summary_batch", dry_run=True, synthetic=True)
    stats.users_scanned = 3
    stats.users_eligible_ge_10 = 2
    stats.rows_built = 3
    stats.rows_written = 0
    stats.safety_gate_drops = 1
    artifact = tmp_path / "batch-health-summary.json"
    emit_batch_health(stats, artifact_path=artifact)
    out = capsys.readouterr().out
    assert "BATCH_HEALTH" in out
    assert artifact.exists()
    payload = json.loads(artifact.read_text())
    assert payload["users_scanned"] == 3
    assert payload["users_eligible_ge_10"] == 2
    assert payload["safety_gate_drops"] == 1
    assert "notes" not in json.dumps(payload).lower()
    assert artifact.with_suffix(".md").exists()


def test_safety_gate_drops_are_counted_at_source(monkeypatch) -> None:
    """Patterns/shifts drop gated text internally; health stats must still count it."""
    from mindmap_ml.insights import patterns as patterns_mod
    from mindmap_ml.reports.clinician_summary import build_clinician_summary

    real = patterns_mod.check_output

    def _reject(text: str, *, is_risk_claim: bool = True):
        res = real(text, is_risk_claim=is_risk_claim)
        # Force a drop on association-style pattern statements only.
        if "association" in text.lower() or "paired" in text.lower():
            res.allowed = False
        return res

    monkeypatch.setattr(patterns_mod, "check_output", _reject)
    full = generate_dataset(seed=0, n_days=60)
    user = full[full["user_id"] == "anxiety_after_poor_sleep_01"].copy()
    summary = build_clinician_summary(user)
    assert summary.personal_patterns == []
    assert summary.safety_gate_drops >= 1


def test_build_summary_rows_fills_health_stats() -> None:
    full = generate_dataset(seed=0, n_days=40)
    users = sorted(full["user_id"].unique())[:3]
    data = full[full["user_id"].isin(users)].copy()
    stats = new_stats("summary_batch", dry_run=True, synthetic=True)
    rows = build_summary_rows(data, stats=stats)
    assert stats.users_scanned == 3
    assert stats.rows_built == len(rows) == 3
    assert stats.users_eligible_ge_10 >= 0
    assert stats.safety_gate_drops >= 0
