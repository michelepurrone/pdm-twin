import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pdmtwin.degradation import GammaDegradation
from pdmtwin.features import extract_features
from pdmtwin.line import CorrectivePolicy, PreventivePolicy, anomaly_effects, Anomaly
from pdmtwin.run import add_time_to_failure, load_config, simulate

CFG = load_config(Path(__file__).parents[1] / "config" / "line.yaml")


# ---------------------------------------------------------------- degradation
def test_gamma_degradation_mean_and_cv():
    lives = []
    for s in range(300):
        d = GammaDegradation(mean_life=1000, unit_cv=0.3, path_cv=0.1, rng=np.random.default_rng(s))
        t = 0
        while not d.failed:
            d.step(1.0)
            t += 1
        lives.append(t)
    lives = np.array(lives)
    assert abs(lives.mean() - 1000) / 1000 < 0.06
    # total CV ~ sqrt(0.3^2 + 0.1^2) = 0.32
    assert 0.25 < lives.std() / lives.mean() < 0.40


def test_degradation_is_monotone_and_renewable():
    d = GammaDegradation(500, 0.3, 0.1, np.random.default_rng(0))
    h = [d.step(1.0) for _ in range(200)]
    assert all(b <= a for a, b in zip(h, h[1:]))
    d.renew()
    assert d.health == 1.0


# ---------------------------------------------------------------- features
def test_rms_of_sine():
    fs = 4096
    t = np.arange(4096) / fs
    f = extract_features(2.0 * np.sin(2 * np.pi * 50 * t), fs)
    assert f["rms"] == pytest.approx(2 / np.sqrt(2), rel=1e-3)
    assert f["kurtosis"] == pytest.approx(1.5, rel=0.02)   # pure sine
    assert f["band_low"] > 0.99


def test_impulses_raise_kurtosis_and_high_band():
    rng = np.random.default_rng(1)
    fs = 4096
    noise = rng.normal(0, 1, 2048)
    spiky = noise.copy()
    spiky[::200] += 15
    fn, fsx = extract_features(noise, fs), extract_features(spiky, fs)
    assert fn["kurtosis"] == pytest.approx(3, abs=0.4)
    assert fsx["kurtosis"] > 2 * fn["kurtosis"]
    assert fsx["crest"] > fn["crest"]


# ---------------------------------------------------------------- anomalies
def test_anomaly_effects():
    an = [Anomaly("M1", "accelerated_wear", 100, 50, 3.0),
          Anomaly("M1", "thermal_drift", 100, 100, 10.0)]
    assert anomaly_effects(an, "M1", 50)["active"] is False
    e = anomaly_effects(an, "M1", 140)
    assert e["wear_rate"] == 3.0 and e["temp_offset"] == pytest.approx(4.0)
    assert anomaly_effects(an, "M1", 160)["wear_rate"] == 1.0   # wear anomaly over
    assert anomaly_effects(an, "M2", 150)["active"] is False


# ---------------------------------------------------------------- line
def test_line_runs_and_is_reproducible():
    k1, sc1, fe1, _ = simulate(CFG, 2, seed=7)
    k2, sc2, fe2, _ = simulate(CFG, 2, seed=7)
    assert k1["throughput"] > 0
    assert json.dumps(k1, sort_keys=True) == json.dumps(k2, sort_keys=True)   # NaN-safe
    pd.testing.assert_frame_equal(fe1, fe2)
    # one scalar sample per machine per minute, one snapshot every 10 minutes
    # (the run stops just before t = 2880, so the last sample is at 2879)
    assert len(sc1) == 3 * (2 * 1440 - 1)
    assert len(fe1) == 3 * (2 * 144 - 1)


def test_throughput_bounded_by_bottleneck():
    k, *_ = simulate(CFG, 3, seed=3)
    slowest = max(m["cycle_time"] for m in CFG["machines"])
    assert k["throughput"] <= 3 * 1440 / slowest * 1.05


def test_preventive_policy_reduces_failures():
    kc, *_ = simulate(CFG, 40, policy=CorrectivePolicy(), seed=11)
    kp, *_ = simulate(CFG, 40, policy=PreventivePolicy(6000), seed=11)
    assert kp["preventive_actions"] > 0
    assert kp["failures"] < kc["failures"]


def test_accelerated_wear_shortens_life():
    an = [{"machine": "M2", "type": "accelerated_wear", "start": 0,
           "duration": 20 * 1440, "magnitude": 3.0}]
    k0, *_ = simulate(CFG, 20, seed=5, anomalies=[])
    k1, *_ = simulate(CFG, 20, seed=5, anomalies=an)
    assert k1["failures_by_machine"]["M2"] > k0["failures_by_machine"]["M2"]


def test_time_to_failure_labels():
    df = pd.DataFrame({"t": [10, 20, 30, 40, 50], "machine": ["M1"] * 5})
    ev = pd.DataFrame({"t": [25, 45], "machine": ["M1", "M1"],
                       "event": ["corrective", "preventive"],
                       "health_before": [0, 0.3], "duration": [5, 5]})
    out = add_time_to_failure(df, ev)
    assert out["ttf"].tolist()[:2] == [15, 5]
    assert out["ttf"].iloc[2:].isna().all()     # censored by the planned action
