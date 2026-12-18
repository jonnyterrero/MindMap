"""M2.1 — population ML training must filter to explicit ml_training opt-ins."""

from __future__ import annotations

from typing import Any

import pandas as pd

from mindmap_ml.serving import supabase_io


class _FakeQuery:
    def __init__(self, rows: list[dict[str, Any]]):
        self._rows = rows
        self._eq: dict[str, Any] = {}
        self._order_desc = False

    def select(self, *_args: Any, **_kwargs: Any) -> _FakeQuery:
        return self

    def eq(self, col: str, value: Any) -> _FakeQuery:
        self._eq[col] = value
        return self

    def order(self, _col: str, desc: bool = False) -> _FakeQuery:
        self._order_desc = desc
        return self

    def execute(self) -> Any:
        rows = list(self._rows)
        for col, value in self._eq.items():
            rows = [r for r in rows if r.get(col) == value]
        if self._order_desc and rows and "created_at" in rows[0]:
            rows = sorted(rows, key=lambda r: r.get("created_at", ""), reverse=True)
        return type("Res", (), {"data": rows})()


class _FakeClient:
    def __init__(self, tables: dict[str, list[dict[str, Any]]]):
        self._tables = tables

    def table(self, name: str) -> _FakeQuery:
        return _FakeQuery(self._tables.get(name, []))


def test_read_ml_training_consented_user_ids_defaults_off() -> None:
    client = _FakeClient(
        {
            "user_privacy_settings": [
                {"user_id": "a", "ml_training_opt_in": False},
            ],
            "consent_records": [],
        }
    )
    assert supabase_io.read_ml_training_consented_user_ids(client) == set()


def test_privacy_setting_opt_in_wins() -> None:
    client = _FakeClient(
        {
            "user_privacy_settings": [
                {"user_id": "a", "ml_training_opt_in": True},
                {"user_id": "b", "ml_training_opt_in": False},
            ],
            "consent_records": [
                # Would opt b in via consent, but privacy row exists and says off.
                {
                    "user_id": "b",
                    "consent_type": "ml_training",
                    "consent_given": True,
                    "created_at": "2026-03-18T12:00:00Z",
                },
            ],
        }
    )
    assert supabase_io.read_ml_training_consented_user_ids(client) == {"a"}


def test_consent_log_fallback_uses_latest_row() -> None:
    client = _FakeClient(
        {
            "user_privacy_settings": [],
            "consent_records": [
                {
                    "user_id": "c",
                    "consent_type": "ml_training",
                    "consent_given": True,
                    "created_at": "2026-03-01T00:00:00Z",
                },
                {
                    "user_id": "c",
                    "consent_type": "ml_training",
                    "consent_given": False,
                    "created_at": "2026-03-18T00:00:00Z",
                },
                {
                    "user_id": "d",
                    "consent_type": "ml_training",
                    "consent_given": True,
                    "created_at": "2026-03-18T00:00:00Z",
                },
                {
                    "user_id": "e",
                    "consent_type": "analytics_collection",
                    "consent_given": True,
                    "created_at": "2026-03-18T00:00:00Z",
                },
            ],
        }
    )
    assert supabase_io.read_ml_training_consented_user_ids(client) == {"d"}


def test_filter_dataframe_by_ml_training_consent() -> None:
    df = pd.DataFrame(
        [
            {"user_id": "a", "mood": 3},
            {"user_id": "b", "mood": 5},
            {"user_id": "c", "mood": 4},
        ]
    )
    filtered = supabase_io.filter_dataframe_by_ml_training_consent(df, {"a", "c"})
    assert list(filtered["user_id"]) == ["a", "c"]


def test_read_entries_for_ml_training_filters_rows(monkeypatch: Any) -> None:
    entries = pd.DataFrame(
        [
            {"user_id": "a", "entry_date": "2026-03-01", "migraine": False},
            {"user_id": "b", "entry_date": "2026-03-01", "migraine": True},
        ]
    )
    monkeypatch.setattr(supabase_io, "read_entries", lambda _client: entries)
    monkeypatch.setattr(
        supabase_io,
        "read_ml_training_consented_user_ids",
        lambda _client: {"a"},
    )
    out = supabase_io.read_entries_for_ml_training(client=None)
    assert list(out["user_id"]) == ["a"]
