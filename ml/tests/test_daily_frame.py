"""Calendar-correct daily frame: gaps stay NaN; notes/deleted rows dropped."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from mindmap_ml.features.daily import build_daily_frame


def test_one_row_per_calendar_day_with_logged_flag() -> None:
    days = [date(2025, 1, 1), date(2025, 1, 3)]  # gap on Jan 2
    entries = pd.DataFrame({
        "user_id": ["u1", "u1"],
        "entry_date": days,
        "anxiety": [3.0, 5.0],
        "sleep_minutes": [400.0, 360.0],
        "notes": ["secret A", "secret B"],
    })
    daily = build_daily_frame(entries)
    assert len(daily) == 3
    assert daily["logged"].tolist() == [True, False, True]
    assert "notes" not in daily.columns
    assert pd.isna(daily.loc[daily["entry_date"] == date(2025, 1, 2), "anxiety"]).all()


def test_deleted_rows_dropped() -> None:
    entries = pd.DataFrame({
        "user_id": ["u1", "u1"],
        "entry_date": [date(2025, 1, 1), date(2025, 1, 2)],
        "anxiety": [1.0, 9.0],
        "deleted_at": [None, "2025-01-03T00:00:00Z"],
    })
    daily = build_daily_frame(entries)
    assert daily["logged"].sum() == 1
    assert daily.loc[daily["logged"], "anxiety"].tolist() == [1.0]


def test_merges_meds_routines_weather_sensations_without_names() -> None:
    entries = pd.DataFrame({
        "id": ["e1", "e2"],
        "user_id": ["u1", "u1"],
        "entry_date": [date(2025, 1, 1), date(2025, 1, 2)],
        "anxiety": [2.0, 3.0],
    })
    meds = pd.DataFrame({
        "id": ["m1", "m2"],
        "entry_id": ["e1", "e1"],
        "was_taken": [True, False],
        "was_skipped": [False, True],
    })
    routines = pd.DataFrame({"entry_id": ["e1", "e2"], "completed": [True, False]})
    weather = pd.DataFrame({
        "user_id": ["u1", "u1"],
        "entry_date": [date(2025, 1, 1), date(2025, 1, 2)],
        "pressure_change": [-5.0, 1.0],
        "pressure": [1010.0, 1012.0],
        "humidity": [40.0, 50.0],
        "temp_max": [20.0, 18.0],
    })
    sensations = pd.DataFrame({
        "id": ["s1"],
        "entry_id": ["e2"],
        "intensity": [7],
    })
    daily = build_daily_frame(
        entries, meds=meds, routines=routines, weather=weather, sensations=sensations
    )
    assert "med_adherence_rate" in daily.columns
    day1 = daily.loc[daily["entry_date"] == date(2025, 1, 1)].iloc[0]
    assert abs(day1["med_adherence_rate"] - 0.5) < 1e-9
    assert day1["routine_completion_rate"] == 1.0
    assert day1["pressure_change"] == -5.0
    day2 = daily.loc[daily["entry_date"] == date(2025, 1, 2)].iloc[0]
    assert day2["body_pain"] == 7
    assert day2["routine_completion_rate"] == 0.0
    # no free-text / name columns leaked
    for banned in ("notes", "name", "body_part", "sensation"):
        assert banned not in daily.columns


def test_missing_day_never_coerced_to_zero() -> None:
    entries = pd.DataFrame({
        "user_id": ["u1", "u1"],
        "entry_date": [date(2025, 1, 1), date(2025, 1, 1) + timedelta(days=3)],
        "migraine": [True, False],
        "anxiety": [8.0, 2.0],
    })
    daily = build_daily_frame(entries)
    gap = daily.loc[~daily["logged"]]
    assert len(gap) == 2
    assert gap["anxiety"].isna().all()
    # Gaps must stay missing — never filled as 0 / False negatives.
    assert np.isnan(gap["anxiety"].to_numpy(dtype=float)).all()
    assert gap["migraine"].isna().all()
