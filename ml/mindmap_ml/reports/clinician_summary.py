"""Clinician-shareable summary — the integrative Tier-0 deliverable.

Ties together everything that's honest at n-of-1: data completeness + readiness
(from the power analysis), metric trajectories, evidence-grounded conditional
patterns + lagged correlations, personal calendar-aligned associations, post-
baseline shifts, naive next-day/next-week watch items, optional PHQ-9/GAD-7
screening, and safety flags. Abstains below a hard data floor, runs every
user-facing string through the output gate, and frames everything as patterns,
never diagnoses.

Single-user input. Pure (no I/O); the batch/serving layer persists the result.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from ..evidence.retrieve import evidence_for
from ..features.calendar import logging_stats
from ..features.daily import build_daily_frame
from ..insights.correlations import compute_lagged_correlations
from ..insights.descriptive import Condition, conditional_rate, trend
from ..insights.naive_forecast import next_event_probability
from ..insights.patterns import PersonalPattern, personal_patterns
from ..insights.shifts import Shift, detect_shifts
from ..insights.weekly_trend import WeeklyTrend, weekly_trend
from ..labels.instruments import Gad7Result, Phq9Result
from ..safety.crisis import CRISIS_RESOURCES, crisis_header, detect_crisis
from ..safety.gate import check_output

DATE_COL = "entry_date"

# Hard floor: trajectories + countdown only. Scored patterns/shifts need baseline.
HARD_MIN_DAYS = 7
BASELINE_DAYS = 10
# Legacy evidence-grounded conditional patterns + naive forecasts stay more conservative.
DEFAULT_MIN_DAYS = 30

KEY_METRICS = ("anxiety", "depression", "mood_valence", "sleep_minutes", "focus")

# (evidence_factor, evidence_outcome, trigger, outcome) — patterns we'll test, each
# grounded in a curated prior / retrieved passage before it may be surfaced.
_PATTERN_CANDIDATES: list[tuple[str, str, Condition, Condition]] = [
    ("sleep_deficit", "anxiety", ("sleep_minutes", "<", 360), ("anxiety", ">=", 7)),
    ("sleep_deficit", "migraine", ("sleep_minutes", "<", 360), ("migraine", "==", True)),
    ("sleep_deficit", "depression", ("sleep_minutes", "<", 360), ("depression", ">=", 6)),
]
_FORECAST_EVENTS: list[Condition] = [("anxiety", ">=", 7), ("depression", ">=", 6)]

_DISCLAIMERS = [
    "This is a pattern summary from self-tracked data — not a diagnosis or medical advice.",
    "Associations are possible patterns, not proven causes.",
    "Discuss anything concerning with a qualified professional.",
]


def _gate(text: str, *, is_risk_claim: bool = True) -> str:
    res = check_output(text, is_risk_claim=is_risk_claim)
    return res.text if res.allowed and res.text else (res.safe_text or text)


def _gate_or_drop(text: str, *, drops: list[int] | None = None) -> str | None:
    """For personal_patterns / shifts: drop blocked strings rather than rewrite."""
    res = check_output(text, is_risk_claim=True)
    if res.allowed:
        return text
    if drops is not None:
        drops[0] += 1
    return None


@dataclass
class GroundedPattern:
    statement: str
    citations: list[str]


@dataclass
class ClinicianSummary:
    user_id: str
    date_range: list[str]  # [start, end] isoformat
    abstained: bool
    completeness: dict[str, Any]
    readiness: dict[str, Any]
    trajectories: list[dict[str, Any]] = field(default_factory=list)
    detected_patterns: list[GroundedPattern] = field(default_factory=list)
    personal_patterns: list[PersonalPattern] = field(default_factory=list)
    shifts: list[Shift] = field(default_factory=list)
    weekly_trend: WeeklyTrend | None = None
    watch_items: list[dict[str, Any]] = field(default_factory=list)
    instruments: dict[str, Any] = field(default_factory=dict)
    safety_flags: list[str] = field(default_factory=list)
    crisis: dict[str, Any] | None = None
    disclaimers: list[str] = field(default_factory=lambda: list(_DISCLAIMERS))
    # Batch observability only — stripped from to_dict() so it never lands in DB.
    safety_gate_drops: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("safety_gate_drops", None)
        d["detected_patterns"] = [asdict(p) for p in self.detected_patterns]
        d["personal_patterns"] = [p.to_dict() for p in self.personal_patterns]
        d["shifts"] = [s.to_dict() for s in self.shifts]
        if self.weekly_trend is not None:
            d["weekly_trend"] = self.weekly_trend.to_dict()
        else:
            d.pop("weekly_trend", None)
        return d


def _safety(phq9: Phq9Result | None, notes_text: str | None) -> tuple[list[str], dict[str, Any] | None]:
    flags: list[str] = []
    severity = None
    if phq9 is not None and phq9.suicidality_flag:
        flags.append("phq9_item9_positive")
        severity = "critical"
    crisis_sev = detect_crisis(notes_text)
    if crisis_sev:
        flags.append(f"crisis_language:{crisis_sev}")
        severity = severity or crisis_sev
    if not severity:
        return flags, None
    header = crisis_header("critical" if severity == "critical" else crisis_sev or "concern")
    return flags, {
        "severity": severity,
        "title": header["title"],
        "body": header["body"],
        "resources": [{"label": r.label, "detail": r.detail, "href": r.href} for r in CRISIS_RESOURCES],
    }


def build_clinician_summary(
    df: pd.DataFrame,
    *,
    phq9: Phq9Result | None = None,
    gad7: Gad7Result | None = None,
    notes_text: str | None = None,
    min_days: int = DEFAULT_MIN_DAYS,
    meds: pd.DataFrame | None = None,
    routines: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
    sensations: pd.DataFrame | None = None,
) -> ClinicianSummary:
    """Build a single user's clinician-shareable summary."""
    if df.empty:
        return ClinicianSummary(
            user_id="unknown", date_range=[], abstained=True,
            completeness={"logged_days": 0},
            readiness={
                "ready": False,
                "recommended_min_days": BASELINE_DAYS,
                "logged_days": 0,
                "days_remaining": BASELINE_DAYS,
            },
        )

    daily = build_daily_frame(df, meds=meds, routines=routines, weather=weather, sensations=sensations)
    # logging_stats / patterns expect a usable frame; prefer calendar daily.
    stats = logging_stats(df)[0]
    dates = sorted(df[DATE_COL].tolist())
    date_range = [str(dates[0]), str(dates[-1])]
    completeness = {
        "logged_days": stats.logged_days,
        "span_days": stats.span_days,
        "adherence": stats.adherence,
        "current_streak": stats.current_streak,
        "longest_streak": stats.longest_streak,
    }
    # Countdown targets the 10-day personal-pattern baseline.
    readiness = {
        "logged_days": stats.logged_days,
        "recommended_min_days": BASELINE_DAYS,
        "ready": stats.logged_days >= BASELINE_DAYS,
        "days_remaining": max(0, BASELINE_DAYS - stats.logged_days),
    }
    instruments: dict[str, Any] = {}
    if phq9 is not None:
        instruments["phq9"] = {"total": phq9.total, "severity": phq9.severity, "disclaimer": phq9.disclaimer}
    if gad7 is not None:
        instruments["gad7"] = {"total": gad7.total, "severity": gad7.severity, "disclaimer": gad7.disclaimer}

    safety_flags, crisis = _safety(phq9, notes_text)

    # Below the hard floor: abstain on patterns/forecasts, keep safety + readiness.
    if stats.logged_days < HARD_MIN_DAYS:
        return ClinicianSummary(
            user_id=stats.user_id, date_range=date_range, abstained=True,
            completeness=completeness, readiness=readiness, instruments=instruments,
            safety_flags=safety_flags, crisis=crisis,
        )

    trajectories: list[dict[str, Any]] = []
    for m in KEY_METRICS:
        t = trend(df, m)
        if t is not None:
            trajectories.append({
                "metric": t.metric, "label": t.label, "direction": t.direction,
                "mean": t.mean, "statement": _gate(t.statement, is_risk_claim=False),
            })

    # Days 7–9: trajectories + "Day N of 10" countdown only (no scored patterns/shifts).
    personal: list[PersonalPattern] = []
    shifts: list[Shift] = []
    wt: WeeklyTrend | None = None
    detected: list[GroundedPattern] = []
    watch: list[dict[str, Any]] = []
    drops = [0]

    # Crisis routing comes first: suppress personal_patterns, shifts, weekly_trend.
    if crisis is None and readiness["ready"]:
        for p in personal_patterns(daily, gate_drops=drops):
            # Patterns already drop gate failures; re-check as a safety net.
            gated = _gate_or_drop(p.statement, drops=drops)
            if gated is None:
                continue
            personal.append(
                PersonalPattern(
                    statement=gated,
                    kind=p.kind,
                    input=p.input,
                    outcome=p.outcome,
                    lag=p.lag,
                    rho=p.rho,
                    n=p.n,
                    evidence_citations=p.evidence_citations,
                )
            )
        for s in detect_shifts(daily, gate_drops=drops):
            gated = _gate_or_drop(s.statement, drops=drops)
            if gated is None:
                continue
            shifts.append(
                Shift(
                    statement=gated,
                    metric=s.metric,
                    direction=s.direction,
                    magnitude_sd=s.magnitude_sd,
                    recent_median=s.recent_median,
                    baseline_median=s.baseline_median,
                )
            )
        # Days 10–30+ weekly descriptive comparison (data-only payload field).
        wt = weekly_trend(daily, gate_drops=drops)

    # Legacy evidence-grounded patterns + forecasts: still gated at ~30 logged days.
    legacy_ready = stats.logged_days >= min_days
    if legacy_ready:
        for factor, outcome_name, trig, out in _PATTERN_CANDIDATES:
            cr = conditional_rate(df, trig, out)
            if cr is None:
                continue
            meaningful = cr.lift is None or cr.lift >= 1.2 or cr.rate > cr.baseline
            if not meaningful:
                continue
            ev = evidence_for(factor, outcome_name)
            if not ev.is_grounded:
                continue
            detected.append(GroundedPattern(_gate(cr.statement, is_risk_claim=True), ev.citations))

        for c in compute_lagged_correlations(df)[:3]:
            detected.append(GroundedPattern(_gate(c.statement, is_risk_claim=True), []))

        for out in _FORECAST_EVENTS:
            for h in (1, 7):
                f = next_event_probability(df, out, horizon=h)
                if not f.abstained and f.probability is not None:
                    watch.append({
                        "outcome": out[0], "horizon": h, "probability": f.probability,
                        "method": f.method, "statement": _gate(f.statement, is_risk_claim=True),
                    })

    return ClinicianSummary(
        user_id=stats.user_id, date_range=date_range, abstained=False,
        completeness=completeness, readiness=readiness, trajectories=trajectories,
        detected_patterns=detected, personal_patterns=personal, shifts=shifts,
        weekly_trend=wt, watch_items=watch, instruments=instruments,
        safety_flags=safety_flags, crisis=crisis, safety_gate_drops=drops[0],
    )
