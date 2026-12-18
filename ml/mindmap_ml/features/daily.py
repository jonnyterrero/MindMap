"""Canonical calendar-correct daily frame assembler.

One row per (user, calendar day) with an explicit ``logged`` flag. Soft-deleted
rows and free-text ``notes`` are dropped. Related-table signals (adherence,
routines, weather, body sensations) are merged by user/date without names or
notes. Missing calendar days stay NaN — never coerced to 0 / negative outcomes.
"""

from __future__ import annotations

import pandas as pd

from .calendar import DATE_COL, USER_COL, to_daily_calendar

# Allowlisted core entry columns that may enter the daily frame.
ENTRY_ALLOWLIST: tuple[str, ...] = (
    "user_id",
    "entry_date",
    "id",
    "sleep_minutes",
    "sleep_quality",
    "hrv",
    "mood_valence",
    "anxiety",
    "depression",
    "mania",
    "focus",
    "productivity",
    "therapy_minutes",
    "outside_minutes",
    "migraine",
    "migraine_intensity",
    "migraine_aura",
)

_MERGED_PASSTHROUGH: tuple[str, ...] = (
    "body_pain",
    "pressure",
    "humidity",
    "temp_max",
    "pressure_change",
    "med_adherence_rate",
    "routine_completion_rate",
    "persona",
)


def _ensure_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.date


def _aggregate_meds(meds: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """Per-user-per-day fraction of logged doses marked taken (no med names)."""
    empty = pd.DataFrame(columns=[USER_COL, DATE_COL, "med_adherence_rate"])
    if meds is None or meds.empty:
        return empty

    m = meds.copy()
    if "entry_date" in m.columns and USER_COL in m.columns:
        keyed = m
    elif "entry_id" in m.columns and "id" in entries.columns:
        link = entries[["id", USER_COL, DATE_COL]].rename(columns={"id": "entry_id"})
        keyed = m.merge(link, on="entry_id", how="inner")
    else:
        return empty

    if "was_taken" not in keyed.columns:
        return empty

    keyed[DATE_COL] = _ensure_date(keyed[DATE_COL])
    keyed["was_taken"] = keyed["was_taken"].fillna(False).astype(bool)
    return (
        keyed.groupby([USER_COL, DATE_COL], sort=False)["was_taken"]
        .mean()
        .rename("med_adherence_rate")
        .reset_index()
    )


def _aggregate_routines(routines: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """Per-user-per-day fraction of logged routines marked completed."""
    empty = pd.DataFrame(columns=[USER_COL, DATE_COL, "routine_completion_rate"])
    if routines is None or routines.empty:
        return empty

    r = routines.copy()
    if "entry_date" in r.columns and USER_COL in r.columns:
        keyed = r
    elif "entry_id" in r.columns and "id" in entries.columns:
        link = entries[["id", USER_COL, DATE_COL]].rename(columns={"id": "entry_id"})
        keyed = r.merge(link, on="entry_id", how="inner")
    else:
        return empty

    if "completed" not in keyed.columns:
        return empty

    keyed[DATE_COL] = _ensure_date(keyed[DATE_COL])
    keyed["completed"] = keyed["completed"].fillna(False).astype(bool)
    return (
        keyed.groupby([USER_COL, DATE_COL], sort=False)["completed"]
        .mean()
        .rename("routine_completion_rate")
        .reset_index()
    )


def _aggregate_weather(weather: pd.DataFrame) -> pd.DataFrame:
    empty_cols = [USER_COL, DATE_COL, "pressure", "humidity", "temp_max", "pressure_change"]
    if weather is None or weather.empty:
        return pd.DataFrame(columns=empty_cols)
    cols = [c for c in empty_cols if c in weather.columns]
    w = weather[cols].copy()
    if DATE_COL in w.columns:
        w[DATE_COL] = _ensure_date(w[DATE_COL])
    if USER_COL in w.columns and DATE_COL in w.columns:
        w = w.drop_duplicates(subset=[USER_COL, DATE_COL], keep="first")
    return w


def _aggregate_sensations(sensations: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """Max body-sensation intensity that day (no body-part names or notes)."""
    empty = pd.DataFrame(columns=[USER_COL, DATE_COL, "body_pain"])
    if sensations is None or sensations.empty:
        return empty

    s = sensations.copy()
    if "entry_date" in s.columns and USER_COL in s.columns:
        keyed = s
    elif "entry_id" in s.columns and "id" in entries.columns:
        link = entries[["id", USER_COL, DATE_COL]].rename(columns={"id": "entry_id"})
        keyed = s.merge(link, on="entry_id", how="inner")
    else:
        return empty

    if "intensity" not in keyed.columns:
        return empty

    keyed[DATE_COL] = _ensure_date(keyed[DATE_COL])
    return (
        keyed.groupby([USER_COL, DATE_COL], sort=False)["intensity"]
        .max()
        .rename("body_pain")
        .reset_index()
    )


def build_daily_frame(
    entries: pd.DataFrame,
    *,
    meds: pd.DataFrame | None = None,
    routines: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
    sensations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble one row per user per calendar day with a ``logged`` flag.

    Soft-deleted rows (``deleted_at`` set) and ``notes`` are dropped. Related
    tables contribute only numeric/boolean aggregates — never names or notes.
    """
    if entries is None or entries.empty:
        return pd.DataFrame(columns=[USER_COL, DATE_COL, "logged"])

    raw = entries.copy()
    if "deleted_at" in raw.columns:
        raw = raw[raw["deleted_at"].isna()].copy()
    if "notes" in raw.columns:
        raw = raw.drop(columns=["notes"])

    if raw.empty:
        return pd.DataFrame(columns=[USER_COL, DATE_COL, "logged"])

    keep = [c for c in ENTRY_ALLOWLIST if c in raw.columns]
    for extra in _MERGED_PASSTHROUGH:
        if extra in raw.columns and extra not in keep:
            keep.append(extra)

    df = raw[keep].copy()
    df[DATE_COL] = _ensure_date(df[DATE_COL])
    if "migraine" in df.columns:
        df["migraine"] = df["migraine"].fillna(False).astype(bool)

    entry_for_join = df.copy()
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    df = df.drop_duplicates(subset=[USER_COL, DATE_COL], keep="last")

    med_agg = _aggregate_meds(meds if meds is not None else pd.DataFrame(), entry_for_join)
    routine_agg = _aggregate_routines(
        routines if routines is not None else pd.DataFrame(), entry_for_join
    )
    weather_agg = _aggregate_weather(weather if weather is not None else pd.DataFrame())
    sens_agg = _aggregate_sensations(
        sensations if sensations is not None else pd.DataFrame(), entry_for_join
    )

    for agg in (med_agg, routine_agg, weather_agg, sens_agg):
        if agg.empty or USER_COL not in agg.columns or DATE_COL not in agg.columns:
            continue
        overlap = [c for c in agg.columns if c not in (USER_COL, DATE_COL) and c in df.columns]
        if overlap:
            df = df.drop(columns=overlap)
        df = df.merge(agg, on=[USER_COL, DATE_COL], how="left")

    return to_daily_calendar(df).reset_index(drop=True)
