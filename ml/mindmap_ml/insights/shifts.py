"""Post-baseline shift detection (Tier-0).

Compares the median of the last 7 calendar days against the user's baseline
median using a robust MAD scale. Neutral, non-diagnostic wording only. If the
safety gate blocks a statement, the shift is dropped (never rewritten).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..features.calendar import DATE_COL, to_daily_calendar
from ..safety.gate import check_output

BASELINE_DAYS = 10
MIN_BASELINE_OBS = 7
RECENT_WINDOW = 7
MIN_SAME_DIRECTION = 5
SHIFT_THRESHOLD_SD = 1.5
MAX_SHIFTS = 2
MAD_TO_SD = 1.4826  # consistency constant for normal MAD → robust SD

METRIC_SPECS: tuple[tuple[str, str, str], ...] = (
    # (column, label, higher_is)
    ("mood_valence", "mood", "better"),
    ("anxiety", "anxiety", "worse"),
    ("sleep_minutes", "sleep duration", "better"),
    ("focus", "focus", "better"),
)

# Floor when baseline MAD/IQR is 0 (perfectly flat baseline) so a clear level
# change can still clear the 1.5 robust-SD gate.
_MIN_SCALE: dict[str, float] = {
    "mood_valence": 0.5,
    "anxiety": 0.5,
    "sleep_minutes": 30.0,
    "focus": 0.5,
    "migraine_rate": 0.1,
}


@dataclass
class Shift:
    statement: str
    metric: str
    direction: str  # up | down
    magnitude_sd: float
    recent_median: float
    baseline_median: float

    def to_dict(self) -> dict:
        return asdict(self)


def _mad(values: np.ndarray) -> float:
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def _robust_sd(values: np.ndarray) -> float:
    mad = _mad(values)
    if mad == 0:
        # Fall back to a tiny scale from IQR / non-zero spread so constant series don't flag.
        iqr = float(np.subtract(*np.percentile(values, [75, 25])))
        if iqr > 0:
            return iqr / 1.349
        return 0.0
    return mad * MAD_TO_SD


def _logged_series(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return sorted calendar frame rows where ``col`` is observed on a logged day."""
    if col not in df.columns:
        return pd.DataFrame(columns=[DATE_COL, col, "logged"])
    out = df[[DATE_COL, col, "logged"]].copy() if "logged" in df.columns else df[[DATE_COL, col]].assign(logged=True)
    out = out.sort_values(DATE_COL)
    mask = out["logged"].fillna(False).astype(bool) & out[col].notna()
    return out.loc[mask]


def _calendar_windows(
    obs: pd.DataFrame, *, recent_days: int = RECENT_WINDOW
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Split observations into (baseline, recent) by **calendar** date.

    Recent = observations whose date falls in the last ``recent_days`` calendar
    days of the series span (inclusive of the last date). Older observations are
    never pulled into the recent window just because logging was sparse.
    """
    if obs.empty:
        return None
    dates = pd.to_datetime(obs[DATE_COL])
    end = dates.max()
    start = end - pd.Timedelta(days=recent_days - 1)
    recent = obs.loc[dates >= start]
    baseline = obs.loc[dates < start]
    if recent.empty or baseline.empty:
        return None
    return baseline, recent


def _migraine_rate(series: pd.Series) -> float:
    if series.empty:
        return float("nan")
    return float(series.astype(bool).mean())


def _shift_statement(label: str, direction: str, recent: float, baseline: float) -> str:
    dir_word = "higher" if direction == "up" else "lower"
    return (
        f"Your recent {label} tended to be {dir_word} than your earlier baseline "
        f"(recent median {recent:.1f} vs baseline {baseline:.1f}) — a possible shift "
        f"worth noticing. This is a pattern in your own data, not a diagnosis."
    )


def detect_shifts(
    daily_user_df: pd.DataFrame, *, gate_drops: list[int] | None = None
) -> list[Shift]:
    """Flag up to 2 robust post-baseline shifts for a single user's daily frame."""
    if daily_user_df is None or daily_user_df.empty:
        return []

    df = daily_user_df.copy()
    if "logged" not in df.columns:
        df = to_daily_calendar(df)
    df = df.sort_values(DATE_COL) if DATE_COL in df.columns else df

    logged_days = int(df["logged"].fillna(False).astype(bool).sum()) if "logged" in df.columns else len(df)
    if logged_days < BASELINE_DAYS:
        return []

    candidates: list[tuple[float, Shift]] = []

    for col, label, _sense in METRIC_SPECS:
        obs = _logged_series(df, col)
        if len(obs) < MIN_BASELINE_OBS + 1:
            continue
        windows = _calendar_windows(obs)
        if windows is None:
            continue
        baseline, recent = windows
        if len(baseline) < MIN_BASELINE_OBS:
            continue
        # Need enough recent observations to judge directional consistency.
        if len(recent) < MIN_SAME_DIRECTION:
            continue

        base_vals = baseline[col].to_numpy(dtype=float)
        recent_vals = recent[col].to_numpy(dtype=float)
        base_med = float(np.median(base_vals))
        recent_med = float(np.median(recent_vals))
        scale = max(_robust_sd(base_vals), _MIN_SCALE.get(col, 0.5))
        delta = recent_med - base_med
        mag = abs(delta) / scale
        if mag < SHIFT_THRESHOLD_SD:
            continue
        direction = "up" if delta > 0 else "down"
        # Same direction on ≥5 of the last 7 logged days (vs baseline median).
        if direction == "up":
            same = int((recent_vals > base_med).sum())
        else:
            same = int((recent_vals < base_med).sum())
        if same < MIN_SAME_DIRECTION:
            continue

        stmt = _shift_statement(label, direction, recent_med, base_med)
        gate = check_output(stmt, is_risk_claim=True)
        if not gate.allowed:
            if gate_drops is not None:
                gate_drops[0] += 1
            continue
        candidates.append(
            (
                mag,
                Shift(
                    statement=stmt,
                    metric=col,
                    direction=direction,
                    magnitude_sd=round(mag, 2),
                    recent_median=round(recent_med, 2),
                    baseline_median=round(base_med, 2),
                ),
            )
        )

    # Migraine rate: compare recent 7-day rate vs baseline rate using a simple
    # robust threshold on the difference in rates (treat as Bernoulli-ish).
    if "migraine" in df.columns:
        obs = _logged_series(df, "migraine")
        windows = _calendar_windows(obs)
        if windows is not None:
            baseline, recent = windows
            if len(baseline) >= MIN_BASELINE_OBS and len(recent) >= MIN_SAME_DIRECTION:
                base_rate = _migraine_rate(baseline["migraine"])
                recent_rate = _migraine_rate(recent["migraine"])
                # Robust scale for a rate: MAD of baseline day indicators (0/1).
                base_bin = baseline["migraine"].astype(bool).astype(float).to_numpy()
                scale = max(_robust_sd(base_bin), _MIN_SCALE["migraine_rate"])
                if scale > 0:
                    delta = recent_rate - base_rate
                    mag = abs(delta) / scale
                    if mag >= SHIFT_THRESHOLD_SD:
                        direction = "up" if delta > 0 else "down"
                        recent_vals = recent["migraine"].astype(bool).astype(float).to_numpy()
                        if direction == "up":
                            same = int((recent_vals > base_rate).sum())
                        else:
                            same = int((recent_vals < base_rate).sum())
                        if same >= MIN_SAME_DIRECTION:
                            stmt = (
                                f"Your recent migraine-day rate tended to be "
                                f"{'higher' if direction == 'up' else 'lower'} than your earlier "
                                f"baseline ({recent_rate:.0%} vs {base_rate:.0%}) — a possible "
                                f"shift worth noticing. This is a pattern in your own data, "
                                f"not a diagnosis."
                            )
                            gate = check_output(stmt, is_risk_claim=True)
                            if not gate.allowed:
                                if gate_drops is not None:
                                    gate_drops[0] += 1
                            elif gate.allowed:
                                candidates.append(
                                    (
                                        mag,
                                        Shift(
                                            statement=stmt,
                                            metric="migraine_rate",
                                            direction=direction,
                                            magnitude_sd=round(mag, 2),
                                            recent_median=round(recent_rate, 3),
                                            baseline_median=round(base_rate, 3),
                                        ),
                                    )
                                )

    candidates.sort(key=lambda t: t[0], reverse=True)
    return [s for _, s in candidates[:MAX_SHIFTS]]
