import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alarms import alarm_state, event_timing, false_alarms, rising_edges, threshold_for_false_alarm_rate  # noqa: E402
from features import WARMUP, instance_features  # noqa: E402


def test_on_delay_ignores_short_spikes():
    s = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0], float)
    st = alarm_state(s, 0.5, on_delay=3)
    assert st.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0]
    assert rising_edges(st).tolist() == [6]


def test_false_alarm_counted_only_on_normal_minutes():
    cls = np.array([0, 0, 0, 0, 0, 102, 102, 2, 2, 2], float)
    s = np.array([0, 1, 1, 1, 0, 0, 1, 1, 1, 1], float)  # one alarm in normal, one in the event
    st = alarm_state(s, 0.5, on_delay=2)
    assert false_alarms(st, cls) == 1


def test_event_timing_delay_and_warning():
    cls = np.array([0] * 40 + [105] * 20 + [5] * 10, float)
    s = np.zeros(70)
    s[45:] = 1
    t = event_timing(alarm_state(s, 0.5, on_delay=3), cls)
    assert t["detected"] and t["delay_min"] == 7 and t["before_steady"] and t["warning_min"] == 13


def test_event_without_normal_lead_in_is_not_scored():
    cls = np.array([0] * 10 + [102] * 20, float)
    assert event_timing(np.zeros(30, bool), cls) is None


def test_threshold_respects_false_alarm_budget():
    rng = np.random.default_rng(0)
    scores = [rng.random(1440) for _ in range(5)]
    cls = [np.zeros(1440) for _ in range(5)]
    t = threshold_for_false_alarm_rate(scores, cls, normal_days=5, max_per_day=1, on_delay=3)
    fa = sum(false_alarms(alarm_state(s, t, 3), c) for s, c in zip(scores, cls))
    assert fa <= 5


def test_features_are_causal():
    """Changing the future must not change features in the past."""
    idx = pd.date_range("2020-01-01", periods=200, freq="1min")
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"P-TPT": rng.normal(1e7, 1e4, 200), "T-TPT": rng.normal(60, 0.5, 200)}, index=idx)
    f1 = instance_features(d)
    d2 = d.copy()
    d2.iloc[150:] += 5e5
    f2 = instance_features(d2)
    assert np.allclose(f1.iloc[:150].fillna(0), f2.iloc[:150].fillna(0))
    assert WARMUP < 150
