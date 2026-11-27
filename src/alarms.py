"""Alarm logic and the metrics a control room cares about.

An alarm turns on when the model score stays at or above the threshold for
`on_delay` consecutive minutes (like an alarm on-delay timer in a PLC), and
turns off when the score falls below it. Each off-to-on edge is one alarm.

Labels in 3W: 0 = normal, 1..9 = event in steady state, 101..109 = event
developing (transient). Minutes without a label are ignored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def alarm_state(score: np.ndarray, threshold: float, on_delay: int = 3) -> np.ndarray:
    above = np.asarray(score) >= threshold
    out = np.zeros(len(above), dtype=bool)
    run = 0
    for i, a in enumerate(above):
        run = run + 1 if a else 0
        out[i] = run >= on_delay
    return out


def rising_edges(state: np.ndarray) -> np.ndarray:
    prev = np.concatenate([[False], state[:-1]])
    return np.flatnonzero(state & ~prev)


def false_alarms(state: np.ndarray, cls: np.ndarray) -> int:
    """Alarms that switch on during a minute labelled normal."""
    e = rising_edges(state)
    return int(np.sum(cls[e] == 0))


def event_timing(state: np.ndarray, cls: np.ndarray) -> dict | None:
    """Detection of one event instance that has a normal lead-in and a transient.

    Returns None if the instance cannot be scored (no transient, or under 30 labelled
    normal minutes before it). Delay is measured from the first transient minute;
    `before_steady` says whether the alarm was on before the steady-state label began.
    """
    trans = np.flatnonzero(cls >= 100)
    if len(trans) == 0:
        return None
    t0 = trans[0]
    if np.sum(cls[:t0] == 0) < 30:
        return None
    abnormal_after = np.flatnonzero(state[t0:] & ~np.isnan(cls[t0:]) & (cls[t0:] != 0))
    steady = np.flatnonzero((cls > 0) & (cls < 100))
    s0 = steady[0] if len(steady) else None
    if len(abnormal_after) == 0:
        return dict(detected=False, delay_min=np.nan, before_steady=False if s0 is not None else np.nan,
                    warning_min=np.nan)
    t_det = t0 + abnormal_after[0]
    return dict(
        detected=True,
        delay_min=float(t_det - t0),
        before_steady=(bool(t_det < s0) if s0 is not None else np.nan),
        warning_min=(float(s0 - t_det) if s0 is not None else np.nan),
    )


def threshold_for_false_alarm_rate(scores_by_inst, cls_by_inst, normal_days: float, max_per_day: float,
                                   on_delay: int = 3, grid=None) -> float:
    """Lowest threshold whose false alarms per well-day stay within max_per_day."""
    grid = np.concatenate([np.linspace(0.05, 0.99, 95), 1 - np.logspace(-2.2, -6, 40)]) if grid is None else grid
    for t in grid:
        fa = sum(false_alarms(alarm_state(s, t, on_delay), c) for s, c in zip(scores_by_inst, cls_by_inst))
        if fa / normal_days <= max_per_day:
            return float(t)
    return float(grid[-1])


def summarise(rows: list[dict]) -> pd.Series:
    r = pd.DataFrame(rows)
    return pd.Series({
        "instances": len(r),
        "detected": r.detected.mean(),
        "median_delay_min": r.delay_min.median(),
        "before_steady": r.before_steady.dropna().mean() if r.before_steady.notna().any() else np.nan,
        "median_warning_min": r.warning_min.median(),
    })
