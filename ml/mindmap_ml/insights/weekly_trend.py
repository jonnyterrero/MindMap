"""Days 10–30 weekly descriptive trend (Tier-0, data-only).

Compares the latest 7 calendar days against the prior 7 calendar days for core
check-in dimensions. Neutral, non-causal wording only. Gate failures drop the
trend object entirely (never rewrite).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from ..features.calendar import DATE_COL, to_daily_calendar
from ..safety.gate import check_output

BASELINE_DAYS = 10
WINDOW_DAYS = 7
MIN_OBS_PER_WINDOW = 3

# Core check-in dimensions (same set as clinician-summary trajectories).
DIMENSIONS: tuple[tuple[str, str], ...] = (
    ("anxiety", "anxiety"),
    ("depression", "depression"),
    ("mood_valence", "mood"),
    ("sleep_minutes", "sleep duration"),
    ("focus", "focus"),
)

# Relative change below this fraction of |prior| (or absolute floor) → "similar".
_SIMILAR_FRAC = 0.08
_SIMILAR_ABS = {
    "anxiety": 0.4,
    "depression": 0.4,
    "mood_valence": 0.3,
    "sleep_minutes": 20.0,
    "focus": 0.4,
}


@dataclass
class DimensionTrend:
    metric: str
    label: str
    recent_mean: float
    prior_mean: float
    direction: str  # higher | lower | similar
    delta: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WeeklyTrend:
    window_days: int
    recent_start: str
    recent_end: str
    prior_start: str
    prior_end: str
    dimensions: list[DimensionTrend] = field(default_factory=list)
    statement: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dimensions"] = [x.to_dict() for x in self.dimensions]
        return d


def _direction(metric: str, recent: float, prior: float) -> str:
    delta = recent - prior
    floor = _SIMILAR_ABS.get(metric, 0.4)
    thresh = max(floor, abs(prior) * _SIMILAR_FRAC)
    if abs(delta) <= thresh:
        return "similar"
    return "higher" if delta > 0 else "lower"


def _fmt_mean(metric: str, value: float) -> str:
    if metric == "sleep_minutes":
        return f"{value / 60:.1f}h"
    return f"{value:.1f}"


def _build_statement(dims: list[DimensionTrend]) -> str | None:
    notable = [d for d in dims if d.direction != "similar"]
    if not notable:
        return (
            "Over the latest 7 days, your core check-in measures looked similar to "
            "the prior 7 days — a descriptive comparison of your own data, not a diagnosis."
        )
    # Cap the prose to the two largest absolute deltas for readability.
    notable = sorted(notable, key=lambda d: abs(d.delta), reverse=True)[:2]
    parts: list[str] = []
    for d in notable:
        parts.append(
            f"your {d.label} tended to be {d.direction} "
            f"({_fmt_mean(d.metric, d.recent_mean)} vs {_fmt_mean(d.metric, d.prior_mean)})"
        )
    joined = " and ".join(parts)
    return (
        f"Over the latest 7 days, {joined} compared with the prior 7 days. "
        f"This is a descriptive pattern in your own check-ins, not a diagnosis."
    )


def weekly_trend(
    daily_user_df: pd.DataFrame, *, gate_drops: list[int] | None = None
) -> WeeklyTrend | None:
    """Build a gated weekly descriptive trend, or None if ineligible / blocked."""
    if daily_user_df is None or daily_user_df.empty:
        return None

    df = daily_user_df.copy()
    if "logged" not in df.columns:
        df = to_daily_calendar(df)
    if DATE_COL not in df.columns:
        return None
    df = df.sort_values(DATE_COL)
    logged = df["logged"].fillna(False).astype(bool)
    logged_days = int(logged.sum())
    if logged_days < BASELINE_DAYS:
        return None

    dates = pd.to_datetime(df[DATE_COL])
    end = dates.max()
    recent_start = end - pd.Timedelta(days=WINDOW_DAYS - 1)
    prior_end = recent_start - pd.Timedelta(days=1)
    prior_start = prior_end - pd.Timedelta(days=WINDOW_DAYS - 1)

    recent_mask = (dates >= recent_start) & (dates <= end) & logged
    prior_mask = (dates >= prior_start) & (dates <= prior_end) & logged
    if int(recent_mask.sum()) < MIN_OBS_PER_WINDOW or int(prior_mask.sum()) < MIN_OBS_PER_WINDOW:
        return None

    dims: list[DimensionTrend] = []
    for col, label in DIMENSIONS:
        if col not in df.columns:
            continue
        recent_vals = df.loc[recent_mask, col].dropna().astype(float)
        prior_vals = df.loc[prior_mask, col].dropna().astype(float)
        if len(recent_vals) < MIN_OBS_PER_WINDOW or len(prior_vals) < MIN_OBS_PER_WINDOW:
            continue
        recent_mean = float(recent_vals.mean())
        prior_mean = float(prior_vals.mean())
        direction = _direction(col, recent_mean, prior_mean)
        dims.append(
            DimensionTrend(
                metric=col,
                label=label,
                recent_mean=round(recent_mean, 2),
                prior_mean=round(prior_mean, 2),
                direction=direction,
                delta=round(recent_mean - prior_mean, 2),
            )
        )

    if not dims:
        return None

    stmt = _build_statement(dims)
    if stmt is None:
        return None
    gate = check_output(stmt, is_risk_claim=True)
    if not gate.allowed:
        if gate_drops is not None:
            gate_drops[0] += 1
        return None

    return WeeklyTrend(
        window_days=WINDOW_DAYS,
        recent_start=str(recent_start.date()),
        recent_end=str(end.date()),
        prior_start=str(prior_start.date()),
        prior_end=str(prior_end.date()),
        dimensions=dims,
        statement=stmt,
    )
