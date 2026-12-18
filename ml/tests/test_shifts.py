"""Post-baseline shift detection: gating, MAD threshold, crisis independence."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from mindmap_ml.features.daily import build_daily_frame
from mindmap_ml.insights.shifts import BASELINE_DAYS, detect_shifts
from mindmap_ml.safety.gate import check_output
from mindmap_ml.synthetic.generator import generate_dataset


def _frame_from_values(values: list[float], col: str = "mood_valence") -> pd.DataFrame:
    n = len(values)
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(n)]
    data = {
        "user_id": ["u1"] * n,
        "entry_date": days,
        "mood_valence": [0.0] * n,
        "anxiety": [3.0] * n,
        "sleep_minutes": [420.0] * n,
        "focus": [5.0] * n,
        "migraine": [False] * n,
    }
    data[col] = values
    return build_daily_frame(pd.DataFrame(data))


def test_nine_days_yields_no_shifts() -> None:
    vals = [0.0] * (BASELINE_DAYS - 1)
    assert detect_shifts(_frame_from_values(vals)) == []


def test_depressive_worsening_persona_can_flag() -> None:
    df = generate_dataset(seed=0, n_days=150)
    user = build_daily_frame(df[df["user_id"] == "depressive_worsening_00"].copy())
    shifts = detect_shifts(user)
    assert isinstance(shifts, list)
    assert len(shifts) <= 2
    for s in shifts:
        assert check_output(s.statement, is_risk_claim=True).allowed
        assert "diagnosis" in s.statement.lower() or "pattern" in s.statement.lower()


def test_clear_mood_drop_is_detected() -> None:
    # Stable baseline around +2, then last 7 days around -2.
    baseline = [2.0] * 14
    recent = [-2.0] * 7
    shifts = detect_shifts(_frame_from_values(baseline + recent, col="mood_valence"))
    assert shifts, "expected a mood shift after a clear drop"
    assert any(s.metric == "mood_valence" and s.direction == "down" for s in shifts)
    for s in shifts:
        assert check_output(s.statement, is_risk_claim=True).allowed


def test_stable_series_stays_quiet() -> None:
    rng = np.random.default_rng(0)
    vals = list(rng.normal(1.0, 0.15, size=30))
    shifts = detect_shifts(_frame_from_values(vals, col="mood_valence"))
    assert shifts == []


def test_sparse_recent_logging_does_not_pull_older_days() -> None:
    # 14 daily baseline days, then weekly low-mood logs. The last 7 calendar
    # days contain only one observation — not enough to claim a calendar-week shift.
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(14)]
    days += [date(2025, 1, 21), date(2025, 1, 28), date(2025, 2, 4),
             date(2025, 2, 11), date(2025, 2, 18), date(2025, 2, 25), date(2025, 3, 4)]
    n = len(days)
    df = build_daily_frame(pd.DataFrame({
        "user_id": ["u1"] * n,
        "entry_date": days,
        "mood_valence": [2.0] * 14 + [-2.0] * 7,
        "anxiety": [3.0] * n,
        "sleep_minutes": [420.0] * n,
        "focus": [5.0] * n,
        "migraine": [False] * n,
    }))
    shifts = detect_shifts(df)
    assert not any(s.metric == "mood_valence" for s in shifts)


def test_at_most_two_shifts() -> None:
    # Force large moves on several metrics.
    n = 21
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(n)]
    df = build_daily_frame(pd.DataFrame({
        "user_id": ["u1"] * n,
        "entry_date": days,
        "mood_valence": [2.0] * 14 + [-2.0] * 7,
        "anxiety": [2.0] * 14 + [9.0] * 7,
        "sleep_minutes": [480.0] * 14 + [300.0] * 7,
        "focus": [8.0] * 14 + [2.0] * 7,
        "migraine": [False] * 14 + [True] * 7,
    }))
    shifts = detect_shifts(df)
    assert len(shifts) <= 2
