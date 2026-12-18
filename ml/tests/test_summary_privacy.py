"""Privacy + safety invariants for Tier-0 summary payload."""

from datetime import date, timedelta
from typing import Any

import pandas as pd

from mindmap_ml.labels.instruments import score_phq9
from mindmap_ml.reports.clinician_summary import build_clinician_summary
from mindmap_ml.safety.gate import check_output
from mindmap_ml.serving import supabase_io
from mindmap_ml.synthetic.generator import generate_dataset


def _all_user_facing(summary) -> list[str]:
    out = [t["statement"] for t in summary.trajectories]
    out += [p.statement for p in summary.detected_patterns]
    out += [p.statement for p in summary.personal_patterns]
    out += [s.statement for s in summary.shifts]
    out += [w["statement"] for w in summary.watch_items]
    return out


def test_payload_never_contains_notes_or_journal() -> None:
    df = generate_dataset(seed=0, n_days=60)
    user = df[df["user_id"] == "anxiety_after_poor_sleep_00"].copy()
    user["notes"] = "private journal secret PHI"
    summary = build_clinician_summary(user)
    payload = summary.to_dict()
    blob = str(payload).lower()
    assert "private journal secret" not in blob
    assert "notes" not in payload
    assert "phi" not in blob


def test_crisis_suppresses_personal_patterns_and_shifts() -> None:
    df = generate_dataset(seed=0, n_days=150)
    user = df[df["user_id"] == "depressive_worsening_00"].copy()
    phq9 = score_phq9([0, 0, 0, 0, 0, 0, 0, 0, 2])
    summary = build_clinician_summary(user, phq9=phq9)
    assert summary.crisis is not None
    assert summary.personal_patterns == []
    assert summary.shifts == []


def test_every_emitted_string_passes_safety_gate() -> None:
    df = generate_dataset(seed=0, n_days=150)
    user = df[df["user_id"] == "anxiety_after_poor_sleep_00"].copy()
    summary = build_clinician_summary(user)
    for stmt in _all_user_facing(summary):
        assert not check_output(stmt, is_risk_claim=False).violations
        # risk-claim framing required for patterns/shifts/watch
    for p in summary.personal_patterns:
        assert check_output(p.statement, is_risk_claim=True).allowed
    for s in summary.shifts:
        assert check_output(s.statement, is_risk_claim=True).allowed


def test_read_entries_allowlist_excludes_notes() -> None:
    assert "notes" not in supabase_io.ENTRY_SELECT_COLUMNS
    assert "deleted_at" in supabase_io.ENTRY_SELECT_COLUMNS
    for col in ("sleep_minutes", "anxiety", "migraine", "user_id", "entry_date"):
        assert col in supabase_io.ENTRY_SELECT_COLUMNS


def test_related_readers_never_select_names_or_notes() -> None:
    for select in (
        supabase_io.MED_ADHERENCE_SELECT,
        supabase_io.ENTRY_ROUTINES_SELECT,
        supabase_io.WEATHER_SELECT,
        supabase_io.BODY_SENSATIONS_SELECT,
    ):
        assert "notes" not in select
        assert "name" not in select
        assert "body_part" not in select
        assert "sensation" not in select


class _FakeQuery:
    def __init__(self, rows: list[dict[str, Any]]):
        self._rows = rows
        self._is_null: str | None = None
        self._selected: str | None = None

    def select(self, cols: str, **_kwargs: Any) -> "_FakeQuery":
        self._selected = cols
        return self

    def is_(self, col: str, value: str) -> "_FakeQuery":
        self._is_null = col if value == "null" else None
        return self

    def execute(self) -> Any:
        rows = list(self._rows)
        if self._is_null:
            rows = [r for r in rows if r.get(self._is_null) is None]
        if self._selected:
            cols = [c.strip() for c in self._selected.split(",")]
            # Only keep allowlisted keys (missing → None), never leak unselected fields.
            rows = [{k: r.get(k) for k in cols} for r in rows]
        return type("Res", (), {"data": rows})()


class _FakeClient:
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows
        self.last_query: _FakeQuery | None = None

    def table(self, _name: str) -> _FakeQuery:
        self.last_query = _FakeQuery(self.rows)
        return self.last_query


def test_read_entries_filters_deleted_and_drops_deleted_at_column() -> None:
    client = _FakeClient(
        [
            {
                "user_id": "a",
                "entry_date": "2025-01-01",
                "anxiety": 3,
                "migraine": False,
                "deleted_at": None,
                "notes": "should never be selected",
            },
            {
                "user_id": "a",
                "entry_date": "2025-01-02",
                "anxiety": 9,
                "migraine": True,
                "deleted_at": "2025-01-03T00:00:00Z",
            },
        ]
    )
    df = supabase_io.read_entries(client)
    assert client.last_query is not None
    assert client.last_query._selected == supabase_io.ENTRY_SELECT_COLUMNS
    assert client.last_query._is_null == "deleted_at"
    assert len(df) == 1
    assert "deleted_at" not in df.columns
    assert "notes" not in df.columns


def test_baseline_countdown_uses_ten_days() -> None:
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(8)]
    df = pd.DataFrame({
        "user_id": ["u1"] * 8,
        "entry_date": days,
        "anxiety": [4.0] * 8,
        "sleep_minutes": [400.0] * 8,
        "depression": [2.0] * 8,
        "mood_valence": [1.0] * 8,
        "focus": [5.0] * 8,
    })
    s = build_clinician_summary(df)
    assert s.readiness["recommended_min_days"] == 10
    assert s.readiness["ready"] is False
    assert s.readiness["days_remaining"] == 2
    assert s.personal_patterns == []
    assert s.shifts == []
