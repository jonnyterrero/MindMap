"""Personal n-of-1 association patterns (Tier-0).

Tests calendar-aligned Spearman associations between lifestyle inputs and
outcomes. Surfaces at most 3 gated associations with neutral non-causal
wording. Never diagnoses; never invents substitute text when the safety gate
blocks a statement — the item is dropped.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ..evidence.retrieve import evidence_for
from ..features.calendar import DATE_COL, to_daily_calendar
from ..safety.gate import check_output

BASELINE_DAYS = 10
MIN_PAIRED = 10
MIN_ABS_RHO = 0.35
FDR_Q = 0.10
MAX_PATTERNS = 3
LAGS = (0, 1, 2)

INPUTS: tuple[str, ...] = (
    "sleep_minutes",
    "sleep_quality",
    "med_adherence_rate",
    "routine_completion_rate",
    "outside_minutes",
    "therapy_minutes",
    "pressure_change",
)

OUTCOMES: tuple[str, ...] = (
    "mood_valence",
    "anxiety",
    "focus",
    "productivity",
    "migraine",
    "migraine_intensity",
)

# Map (input, outcome) → (evidence_factor, evidence_outcome) when a prior exists.
_EVIDENCE_MAP: dict[tuple[str, str], tuple[str, str]] = {
    ("sleep_minutes", "anxiety"): ("sleep_deficit", "anxiety"),
    ("sleep_quality", "anxiety"): ("sleep_deficit", "anxiety"),
    ("sleep_minutes", "migraine"): ("sleep_deficit", "migraine"),
    ("sleep_quality", "migraine"): ("sleep_deficit", "migraine"),
    ("sleep_minutes", "migraine_intensity"): ("sleep_deficit", "migraine"),
    ("sleep_quality", "migraine_intensity"): ("sleep_deficit", "migraine"),
    ("sleep_minutes", "mood_valence"): ("sleep_deficit", "depression"),
    ("sleep_quality", "mood_valence"): ("sleep_deficit", "depression"),
    ("pressure_change", "migraine"): ("pressure_drop", "migraine"),
    ("pressure_change", "migraine_intensity"): ("pressure_drop", "migraine"),
    ("outside_minutes", "mood_valence"): ("outside_time", "mood"),
    ("routine_completion_rate", "mood_valence"): ("routine_disruption", "mood"),
}

_INPUT_PHRASE = {
    "sleep_minutes": "shorter sleep",
    "sleep_quality": "lower sleep quality",
    "med_adherence_rate": "fewer days your logged doses were marked taken",
    "routine_completion_rate": "lower routine completion",
    "outside_minutes": "less time outside",
    "therapy_minutes": "less therapy time",
    "pressure_change": "falling barometric pressure",
}

_OUTCOME_PHRASE = {
    "mood_valence": "mood",
    "anxiety": "anxiety",
    "focus": "focus",
    "productivity": "productivity",
    "migraine": "migraine days",
    "migraine_intensity": "migraine intensity",
}


@dataclass
class PersonalPattern:
    statement: str
    kind: str  # "association"
    input: str
    outcome: str
    lag: int
    rho: float
    n: int
    evidence_citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _benjamini_hochberg(p_values: list[float], q: float = FDR_Q) -> list[bool]:
    """Return a boolean mask of discoveries at FDR level ``q``."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=float)[order]
    thresh = q * (np.arange(1, m + 1) / m)
    below = ranked <= thresh
    if not below.any():
        return [False] * m
    cutoff = int(np.max(np.where(below)[0]))
    keep = np.zeros(m, dtype=bool)
    keep[order[: cutoff + 1]] = True
    return keep.tolist()


def _paired(df: pd.DataFrame, inp: str, out: str, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Align input at t-lag with outcome at t on the calendar; gaps yield no pair."""
    x = df[inp].shift(lag) if lag else df[inp]
    y = df[out]
    # Require both values present (unlogged calendar days are NaN → dropped).
    pair = pd.concat([x, y], axis=1).dropna()
    if pair.empty:
        return np.array([]), np.array([])
    return pair.iloc[:, 0].to_numpy(dtype=float), pair.iloc[:, 1].to_numpy(dtype=float)


def _same_sign_halves(x: np.ndarray, y: np.ndarray) -> bool:
    """Require Spearman sign to agree on the first and second half of the series."""
    n = len(x)
    if n < MIN_PAIRED:
        return False
    mid = n // 2
    if mid < 3 or (n - mid) < 3:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=stats.ConstantInputWarning)
        r1, _ = stats.spearmanr(x[:mid], y[:mid])
        r2, _ = stats.spearmanr(x[mid:], y[mid:])
    if not np.isfinite(r1) or not np.isfinite(r2):
        return False
    if r1 == 0 or r2 == 0:
        return False
    return np.sign(r1) == np.sign(r2)


def _statement(inp: str, out: str, rho: float, n: int, lag: int) -> str:
    """Phrase from the low-input side of each input's natural wording."""
    in_phrase = _INPUT_PHRASE.get(inp, inp.replace("_", " "))
    out_phrase = _OUTCOME_PHRASE.get(out, out.replace("_", " "))
    # Input phrases describe the *low* side (shorter sleep, fewer doses taken, …).
    # rho > 0: low input ↔ low outcome → "tended to be lower"
    # rho < 0: low input ↔ high outcome → "tended to be higher"
    dir_word = "lower" if rho > 0 else "higher"

    if lag == 0:
        when = f"On days with {in_phrase}"
    elif lag == 1:
        when = f"On days after {in_phrase}"
    else:
        when = f"About {lag} days after {in_phrase}"

    return (
        f"{when}, your {out_phrase} tended to be {dir_word} — a possible pattern "
        f"across {n} paired days. This is an association, not a cause."
    )


def _citations_for(inp: str, out: str) -> list[str]:
    key = (inp, out)
    if key not in _EVIDENCE_MAP:
        return []
    factor, outcome = _EVIDENCE_MAP[key]
    ev = evidence_for(factor, outcome)
    return list(ev.citations) if ev.is_grounded else []


def personal_patterns(daily_user_df: pd.DataFrame) -> list[PersonalPattern]:
    """Return up to 3 gated personal associations for a single user's daily frame."""
    if daily_user_df is None or daily_user_df.empty:
        return []

    df = daily_user_df.copy()
    if "logged" not in df.columns:
        df = to_daily_calendar(df)
    df = df.sort_values(DATE_COL) if DATE_COL in df.columns else df

    logged_days = int(df["logged"].fillna(False).astype(bool).sum()) if "logged" in df.columns else len(df)
    if logged_days < BASELINE_DAYS:
        return []

    # Boolean migraine → float for Spearman.
    if "migraine" in df.columns:
        df["migraine"] = df["migraine"].map(lambda v: np.nan if pd.isna(v) else float(bool(v)))

    candidates: list[tuple[float, float, str, str, int, int, np.ndarray, np.ndarray]] = []
    # (abs_rho, rho, inp, out, lag, n, x, y) — store x,y for half-split after FDR
    for inp in INPUTS:
        if inp not in df.columns:
            continue
        for out in OUTCOMES:
            if out not in df.columns or out == inp:
                continue
            for lag in LAGS:
                x, y = _paired(df, inp, out, lag)
                n = len(x)
                if n < MIN_PAIRED:
                    continue
                if float(np.nanstd(x)) == 0.0 or float(np.nanstd(y)) == 0.0:
                    continue
                if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=stats.ConstantInputWarning)
                    rho, p = stats.spearmanr(x, y)
                if not np.isfinite(rho) or not np.isfinite(p):
                    continue
                if abs(rho) < MIN_ABS_RHO:
                    continue
                candidates.append((abs(float(rho)), float(rho), inp, out, lag, n, x, y))

    if not candidates:
        return []

    # FDR across all tested pairs that cleared |rho| and n gates.
    # Recompute p for BH from the stored pairs.
    p_values: list[float] = []
    for *_, x, y in candidates:
        _, p = stats.spearmanr(x, y)
        p_values.append(float(p) if np.isfinite(p) else 1.0)

    keep = _benjamini_hochberg(p_values, q=FDR_Q)
    survivors = [c for c, k in zip(candidates, keep, strict=True) if k]
    if not survivors:
        return []

    # Same-sign half-split gate, then strongest first.
    passed: list[PersonalPattern] = []
    for _abs_rho, rho, inp, out, lag, n, x, y in sorted(
        survivors, key=lambda t: t[0], reverse=True
    ):
        if not _same_sign_halves(x, y):
            continue
        stmt = _statement(inp, out, rho, n, lag)
        gate = check_output(stmt, is_risk_claim=True)
        if not gate.allowed:
            continue  # drop rather than substitute
        passed.append(
            PersonalPattern(
                statement=stmt,
                kind="association",
                input=inp,
                outcome=out,
                lag=lag,
                rho=round(rho, 3),
                n=n,
                evidence_citations=_citations_for(inp, out),
            )
        )
        if len(passed) >= MAX_PATTERNS:
            break
    return passed
