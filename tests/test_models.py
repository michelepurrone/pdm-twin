import numpy as np
import pandas as pd
import pytest

from pdmtwin.dataset import failure_cycles, normal_mask
from pdmtwin.evaluate import event_metrics
from pdmtwin.models import (AutoencoderDetector, IForestDetector, MachineScaler, Pipeline,
                            ZScoreDetector, smooth)

COLS = ["a", "b", "c"]


def synthetic(n_cycles=6, n=300, seed=0):
    """Two machines, cycles ending in failure; signals drift in the last 20%."""
    rng = np.random.default_rng(seed)
    rows = []
    t = 0
    for m, offset in [("M1", 0.0), ("M2", 5.0)]:
        for c in range(1, n_cycles + 1):
            for i in range(n):
                drift = max(0, (i - 0.8 * n) / (0.2 * n)) * 4
                rows.append({"machine": m, "cycle": c, "t": t, "since_renewal": i * 10,
                             "ttf": (n - i) * 10.0,
                             **{k: offset + rng.normal() + drift for k in COLS}})
                t += 10
    return pd.DataFrame(rows)


def test_scaler_removes_machine_offset():
    df = synthetic()
    X = MachineScaler().fit(df, COLS).transform(df)
    assert abs(X[df["machine"] == "M2"].mean()) < 0.5


def test_smoothing_stays_within_cycles():
    df = pd.DataFrame({"machine": ["M1"] * 4, "cycle": [1, 1, 2, 2]})
    s = smooth(df, np.array([0.0, 2.0, 10.0, 12.0]), window=2)
    # no score until the window is full, and the window never spans two cycles
    assert np.isnan(s[0]) and np.isnan(s[2])
    assert s[1] == 1.0 and s[3] == 11.0


@pytest.mark.parametrize("det", [ZScoreDetector(), IForestDetector(n_estimators=50),
                                 AutoencoderDetector(hidden=(8, 2, 8))])
def test_detectors_score_degraded_higher(det):
    df = synthetic()
    normal = df[df["since_renewal"] <= 1000]
    p = Pipeline(det, COLS).fit(normal)
    s = p.score(df)
    late = df["ttf"] <= 300
    assert np.nanmedian(s[late]) > np.nanmedian(s[~late])
    assert p.alarms(df)[late.to_numpy()].mean() > 0.5


def test_normal_mask_excludes_first_cycle():
    df = pd.DataFrame({"cycle": [0, 1, 1], "since_renewal": [np.nan, 60, 5000]})
    assert normal_mask(df, hours=48).tolist() == [False, True, False]


def test_failure_cycles_drops_censored():
    df = pd.DataFrame({"machine": ["M1"] * 4, "cycle": [1, 1, 2, 2],
                       "ttf": [20.0, 10.0, np.nan, np.nan]})
    assert failure_cycles(df)["cycle"].unique().tolist() == [1]


def test_event_metrics():
    # one cycle, 30 windows of 10 min: failure at the end
    n = 30
    df = pd.DataFrame({"machine": "M1", "cycle": 1, "t": np.arange(n) * 10,
                       "ttf": (n - np.arange(n)) * 10.0})
    alarm = np.zeros(n, bool)
    alarm[2] = True             # far from failure -> false alarm
    alarm[24:] = True           # last hour -> detection
    m = event_metrics(df, alarm, horizon_h=1.5, max_lead_h=3)
    assert m["detection_rate"] == 1.0
    assert m["lead_time_median_h"] == pytest.approx(1.0)
    assert m["false_alarms_per_1000h"] > 0
