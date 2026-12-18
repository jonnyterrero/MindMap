"""Calendar-correct forward labels: gaps → NaN, never a negative next-day."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from mindmap_ml.features.engineering import add_calendar_forward_labels, add_forward_labels


def test_jan5_to_jan8_gap_yields_nan_next_day_label() -> None:
    # Monday Jan 5 logged, Thu Jan 8 logged — Tue/Wed missing.
    entries = pd.DataFrame({
        "user_id": ["u1", "u1"],
        "entry_date": [date(2025, 1, 5), date(2025, 1, 8)],
        "anxiety": [3.0, 9.0],
        "migraine": [False, True],
        "mood_valence": [1.0, -2.0],
        "depression": [1.0, 7.0],
        "migraine_intensity": [0.0, 8.0],
    })
    labeled = add_calendar_forward_labels(entries, horizon=1)
    jan5 = labeled.loc[labeled["entry_date"] == date(2025, 1, 5)].iloc[0]
    # Next calendar day (Jan 6) was not logged → NaN, NOT Thursday's high anxiety.
    assert np.isnan(jan5["label_anxiety"])
    assert np.isnan(jan5["label_migraine"])

    jan7 = labeled.loc[labeled["entry_date"] == date(2025, 1, 7)]
    if not jan7.empty:
        # Jan 7 → Jan 8 logged with anxiety 9 → label_anxiety = 1
        assert jan7.iloc[0]["label_anxiety"] == 1.0


def test_consecutive_days_label_uses_t_plus_1() -> None:
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(4)]
    entries = pd.DataFrame({
        "user_id": ["u1"] * 4,
        "entry_date": days,
        "anxiety": [1.0, 8.0, 1.0, 1.0],
        "migraine": [False] * 4,
        "mood_valence": [1.0] * 4,
        "depression": [0.0] * 4,
        "migraine_intensity": [0.0] * 4,
    })
    labeled = add_calendar_forward_labels(entries, horizon=1)
    labs = labeled["label_anxiety"].tolist()
    assert labs[0] == 1.0  # sees day1 anxiety=8
    assert labs[1] == 0.0
    assert labs[2] == 0.0
    assert np.isnan(labs[3])


def test_deprecated_logged_row_labels_still_work() -> None:
    # Keep back-compat for existing tests: Jan5→Jan8 logged-row shift would link them.
    entries = pd.DataFrame({
        "user_id": ["u1", "u1"],
        "entry_date": [date(2025, 1, 5), date(2025, 1, 8)],
        "anxiety": [1.0, 9.0],
        "migraine": [False, True],
        "mood_valence": [1.0, -1.0],
        "depression": [0.0, 0.0],
        "migraine_intensity": [0.0, 0.0],
    })
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        labeled = add_forward_labels(entries, horizon=1)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    # Logged-row semantics: row0 sees row1's anxiety=9
    assert labeled["label_anxiety"].iloc[0] == 1.0
