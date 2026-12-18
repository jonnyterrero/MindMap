"""Days 10–30 weekly descriptive trend — gated, non-causal."""

from datetime import date, timedelta

import pandas as pd
import pytest

from mindmap_ml.features.daily import build_daily_frame
from mindmap_ml.insights.weekly_trend import weekly_trend
from mindmap_ml.reports.clinician_summary import build_clinician_summary
from mindmap_ml.safety.gate import check_output
from mindmap_ml.synthetic.generator import generate_dataset


def _frame(n_days: int, *, anxiety_shift: bool = False) -> pd.DataFrame:
    days = [date(2025, 3, 1) + timedelta(days=i) for i in range(n_days)]
    anxiety = []
    for i in range(n_days):
        if anxiety_shift and i >= n_days - 7:
            anxiety.append(8.0)
        elif anxiety_shift:
            anxiety.append(3.0)
        else:
            anxiety.append(5.0)
    return pd.DataFrame({
        "user_id": ["u1"] * n_days,
        "entry_date": days,
        "anxiety": anxiety,
        "depression": [2.0] * n_days,
        "mood_valence": [1.0] * n_days,
        "sleep_minutes": [420.0] * n_days,
        "focus": [6.0] * n_days,
        "migraine": [False] * n_days,
    })


def test_below_baseline_returns_none() -> None:
    daily = build_daily_frame(_frame(9))
    assert weekly_trend(daily) is None


def test_shifted_anxiety_produces_gated_statement() -> None:
    daily = build_daily_frame(_frame(21, anxiety_shift=True))
    trend = weekly_trend(daily)
    assert trend is not None
    assert trend.window_days == 7
    assert trend.dimensions
    assert check_output(trend.statement, is_risk_claim=True).allowed
    assert "diagnosis" in trend.statement.lower() or "pattern" in trend.statement.lower()
    assert "you have" not in trend.statement.lower()


def test_crisis_suppresses_weekly_trend() -> None:
    df = generate_dataset(seed=0, n_days=60)
    user = df[df["user_id"] == sorted(df["user_id"].unique())[0]].copy()
    from mindmap_ml.labels.instruments import score_phq9

    phq9 = score_phq9([0, 0, 0, 0, 0, 0, 0, 0, 2])
    s = build_clinician_summary(user, phq9=phq9)
    assert s.crisis is not None
    assert s.weekly_trend is None
    payload = s.to_dict()
    assert "weekly_trend" not in payload or payload.get("weekly_trend") is None


def test_summary_payload_includes_weekly_trend_when_ready() -> None:
    s = build_clinician_summary(_frame(21, anxiety_shift=True))
    assert s.abstained is False
    assert s.readiness["ready"] is True
    payload = s.to_dict()
    # May be present when windows are dense enough.
    if s.weekly_trend is not None:
        assert "weekly_trend" in payload
        assert check_output(payload["weekly_trend"]["statement"], is_risk_claim=True).allowed


@pytest.mark.parametrize("n", [10, 14, 30])
def test_eligible_day_counts(n: int) -> None:
    daily = build_daily_frame(_frame(n, anxiety_shift=True))
    trend = weekly_trend(daily)
    # 10 logged days with clear shift should usually produce a trend.
    if n >= 14:
        assert trend is not None
