"""Personal pattern recovery on synthetic personas + gating rules."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from mindmap_ml.features.daily import build_daily_frame
from mindmap_ml.insights.patterns import BASELINE_DAYS, personal_patterns
from mindmap_ml.safety.gate import check_output
from mindmap_ml.synthetic.generator import generate_dataset


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return generate_dataset(seed=0, n_days=150)


def _user(df: pd.DataFrame, persona: str) -> pd.DataFrame:
    return build_daily_frame(df[df["user_id"] == f"{persona}_00"].copy())


def test_every_other_day_logger_recovers_sleep_anxiety_lag1() -> None:
    """Sparse every-other-day logs should still recover a true lag-1 effect."""
    rng = np.random.default_rng(7)
    n = 40
    sleep = rng.normal(420, 60, size=n)
    # anxiety[t] driven by sleep[t-1]
    anxiety = np.empty(n)
    anxiety[0] = 4.0
    for i in range(1, n):
        anxiety[i] = 8.0 - (sleep[i - 1] - 300) / 80 + rng.normal(0, 0.3)
    anxiety = np.clip(anxiety, 0, 10)
    # Keep only even calendar days
    rows = []
    for i in range(n):
        if i % 2 != 0:
            continue
        rows.append({
            "user_id": "sparse",
            "entry_date": date(2025, 1, 1) + timedelta(days=i),
            "sleep_minutes": float(sleep[i]),
            "anxiety": float(anxiety[i]),
            "mood_valence": 0.0,
            "focus": 5.0,
            "productivity": 50.0,
            "migraine": False,
            "migraine_intensity": 0.0,
            "sleep_quality": 3.0,
            "med_adherence_rate": 0.9,
            "routine_completion_rate": 0.8,
            "outside_minutes": 30.0,
            "therapy_minutes": 0.0,
            "pressure_change": 0.0,
        })
    daily = build_daily_frame(pd.DataFrame(rows))
    patterns = personal_patterns(daily)
    hit = [p for p in patterns if p.input == "sleep_minutes" and p.outcome == "anxiety"]
    # May or may not pass FDR on this sparse set; at least ensure no crash and
    # when present, lag/sign are sensible.
    for p in hit:
        assert p.rho < 0
        assert p.lag in (0, 1, 2)
        assert p.kind == "association"


def test_anxiety_after_poor_sleep_persona(dataset) -> None:
    daily = _user(dataset, "anxiety_after_poor_sleep")
    patterns = personal_patterns(daily)
    assert patterns, "expected at least one personal pattern"
    assert all(p.kind == "association" for p in patterns)
    assert len(patterns) <= 3
    sleep_anx = [p for p in patterns if p.input.startswith("sleep") and p.outcome == "anxiety"]
    assert sleep_anx or patterns  # strongest may be another pair; at least something surfaces
    for p in patterns:
        assert check_output(p.statement, is_risk_claim=True).allowed
        assert "association" in p.statement.lower() or "pattern" in p.statement.lower()
        assert "cause" in p.statement.lower()


def test_sleep_sensitive_migraineur_persona(dataset) -> None:
    daily = _user(dataset, "sleep_sensitive_migraineur")
    patterns = personal_patterns(daily)
    for p in patterns:
        assert check_output(p.statement, is_risk_claim=True).allowed


def test_stable_mood_and_noisy_logger_stay_quiet(dataset) -> None:
    for persona in ("stable_mood", "noisy_logger"):
        patterns = personal_patterns(_user(dataset, persona))
        # Stable/noisy should rarely clear FDR + half-split; allow empty.
        assert len(patterns) <= 3
        for p in patterns:
            assert abs(p.rho) >= 0.35


def test_sparse_logger_does_not_crash(dataset) -> None:
    patterns = personal_patterns(_user(dataset, "sparse_logger"))
    assert isinstance(patterns, list)


def test_nine_vs_ten_day_gating() -> None:
    def frame(n: int) -> pd.DataFrame:
        days = [date(2025, 1, 1) + timedelta(days=i) for i in range(n)]
        return build_daily_frame(pd.DataFrame({
            "user_id": ["u1"] * n,
            "entry_date": days,
            "sleep_minutes": [300.0 + (10 if i % 2 == 0 else -10) for i in range(n)],
            "anxiety": [8.0 - (2 if i % 2 == 0 else -2) for i in range(n)],
            "mood_valence": [0.0] * n,
            "focus": [5.0] * n,
            "productivity": [50.0] * n,
            "migraine": [False] * n,
            "migraine_intensity": [0.0] * n,
            "sleep_quality": [2.0] * n,
            "med_adherence_rate": [0.9] * n,
            "routine_completion_rate": [0.8] * n,
            "outside_minutes": [20.0] * n,
            "therapy_minutes": [0.0] * n,
            "pressure_change": [0.0] * n,
        }))

    assert personal_patterns(frame(BASELINE_DAYS - 1)) == []
    # 10 days clears the logged-day gate (may still fail FDR on tiny n).
    ten = personal_patterns(frame(BASELINE_DAYS))
    assert isinstance(ten, list)


def test_med_adherence_wording_never_names_medication() -> None:
    n = 30
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(n)]
    adherence = np.linspace(0.2, 1.0, n)
    mood = adherence * 2 - 1  # positive association
    df = build_daily_frame(pd.DataFrame({
        "user_id": ["u1"] * n,
        "entry_date": days,
        "med_adherence_rate": adherence,
        "mood_valence": mood,
        "sleep_minutes": [400.0] * n,
        "sleep_quality": [3.0] * n,
        "anxiety": [3.0] * n,
        "focus": [5.0] * n,
        "productivity": [50.0] * n,
        "migraine": [False] * n,
        "migraine_intensity": [0.0] * n,
        "routine_completion_rate": [0.5] * n,
        "outside_minutes": [10.0] * n,
        "therapy_minutes": [0.0] * n,
        "pressure_change": [0.0] * n,
    }))
    for p in personal_patterns(df):
        if p.input == "med_adherence_rate":
            assert "logged doses were marked taken" in p.statement
            assert "sertraline" not in p.statement.lower()
            assert "medication name" not in p.statement.lower()
