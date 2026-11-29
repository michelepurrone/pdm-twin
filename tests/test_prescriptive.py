from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pdmtwin.dataset import INPUTS, build
from pdmtwin.line import Collector, CorrectivePolicy, ProductionLine
from pdmtwin.models import Pipeline, ZScoreDetector
from pdmtwin.prescriptive import (DigitalTwinPolicy, Models, OnlineScorer, PredictivePolicy,
                                  RulModel)
from pdmtwin.run import add_time_to_failure, load_config

CFG = load_config(Path(__file__).parents[1] / "config" / "line.yaml")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A short run saved to disk, as pdmtwin.run would do."""
    d = tmp_path_factory.mktemp("run")
    col = Collector()
    ProductionLine(CFG, sinks=[col], seed=3).run(25 * 1440)
    ev = pd.DataFrame(col.data["event"], columns=["t", "machine", "event", "health_before", "duration"])
    add_time_to_failure(pd.DataFrame(col.data["scalar"]), ev).to_csv(d / "scalars.csv", index=False)
    add_time_to_failure(pd.DataFrame(col.data["features"]), ev).to_csv(d / "features.csv", index=False)
    ev.to_csv(d / "events.csv", index=False)
    return d, col


def test_online_scores_match_offline(run_dir):
    d, col = run_dir
    df = build(d)
    # reference data for every machine: the first 4 days of the run
    pipe = Pipeline(ZScoreDetector(), INPUTS).fit(df[df["t"] <= 4 * 1440])
    offline = pd.Series(pipe.score(df), index=pd.MultiIndex.from_frame(df[["machine", "t"]])).dropna()
    sc = OnlineScorer(pipe)
    online = {}
    stream = sorted([("scalar", r) for r in col.data["scalar"]] +
                    [("features", r) for r in col.data["features"]] +
                    [("event", r) for r in col.data["event"]],
                    key=lambda x: (x[1]["t"], {"event": 0, "scalar": 1, "features": 2}[x[0]]))
    for kind, r in stream:
        if kind == "event":
            if r["event"].endswith("_end"):
                sc.renew(r["machine"])
            continue
        s = sc.update(kind, r)
        if s is not None:
            online[(r["machine"], r["t"])] = s
    common = offline.index.intersection(pd.Index(list(online)))
    assert len(common) == len(offline) == len(online)
    np.testing.assert_allclose([online[k] for k in common], offline.loc[common].to_numpy(), rtol=1e-9)


def test_no_score_until_window_full_after_renewal(run_dir):
    """Right after a maintenance the machine is still cold: no score (and no alarm)
    until the smoothing window is full again."""
    d, col = run_dir
    df = build(d)
    pipe = Pipeline(ZScoreDetector(), INPUTS).fit(df[df["t"] <= 4 * 1440])
    sc = OnlineScorer(pipe)
    stream = sorted([("scalar", r) for r in col.data["scalar"]] +
                    [("features", r) for r in col.data["features"]] +
                    [("event", r) for r in col.data["event"]],
                    key=lambda x: (x[1]["t"], {"event": 0, "scalar": 1, "features": 2}[x[0]]))
    renewals = 0
    for kind, r in stream:
        if kind == "event":
            if r["event"].endswith("_end"):
                sc.renew(r["machine"]); renewals += 1
            continue
        s = sc.update(kind, r)
        if s is not None:
            assert len(sc.raw[r["machine"]]) == pipe.smooth_window
    assert renewals > 0
    # offline: the first window - 1 scored snapshots of every cycle have no score
    s = pd.Series(pipe.score(df), index=df.index)
    first = s.groupby([df["machine"], df["cycle"]]).head(pipe.smooth_window - 1)
    assert first.isna().all()


def test_rul_model_samples_short_lives_for_high_scores():
    df = pd.DataFrame({"machine": "M1", "ttf": np.linspace(10000, 0, 200)})
    scores = np.linspace(1, 50, 200)                 # score grows as failure approaches
    rul = RulModel(k=20).fit(df, scores)
    rng = np.random.default_rng(0)
    assert rul.sample("M1", 50, 100, rng).mean() < rul.sample("M1", 1, 100, rng).mean() / 10


def test_twin_starts_from_state():
    tw = ProductionLine(CFG, seed=1, sensors=False, wear=False,
                        initial_state={"buffers": [10, 10], "downtime": {"M1": 300}})
    k = tw.run(120)
    # M1 is stopped for the whole run: the line can only finish the 20 buffered parts
    assert k["failures"] == 0 and k["throughput"] == 20


def test_forced_failure_in_twin():
    tw = ProductionLine(CFG, seed=1, sensors=False, wear=False)
    tw.machine("M2").fail_at = 60
    k = tw.run(600)
    assert k["failures_by_machine"]["M2"] == 1 and k["failures"] == 1


class _StubDetector:
    def score(self, X):
        return np.zeros(len(X))


def _models(threshold=-1.0):
    pipe = Pipeline(_StubDetector(), INPUTS)
    pipe.scaler = type("S", (), {})()
    idx = [m["id"] for m in CFG["machines"]]
    pipe.scaler.mean = pd.DataFrame(0.0, index=idx, columns=INPUTS)
    pipe.scaler.std = pd.DataFrame(1.0, index=idx, columns=INPUTS)
    pipe.threshold = threshold
    rul = RulModel(k=5)
    rul.data = {m: (np.zeros(5), np.full(5, 120.0)) for m in idx}   # failure expected in 2 h
    return Models(pipe, rul)


def test_predictive_policy_stops_on_alarm():
    pol = PredictivePolicy(_models(threshold=-1.0))       # every score is an alarm
    k = ProductionLine(CFG, policy=pol, seed=2).run(2 * 1440)
    assert k["preventive_actions"] > 0


def test_twin_policy_acts_now_when_failure_is_imminent():
    pol = DigitalTwinPolicy(_models(threshold=-1.0), samples=4)
    ProductionLine(CFG, policy=pol, seed=2).run(300)
    first = {}
    for e in pol.log:                      # first decision on each (aged) unit
        first.setdefault(e["machine"], e)
    assert len(first) == 3 and all(e["delay_h"] == 0 for e in first.values())
    # acting now is rated cheaper than waiting for a certain breakdown
    assert all(e["g_0h"] < e["g_6h"] for e in first.values())


def test_twin_error_changes_belief_not_truth():
    from pdmtwin.prescriptive import DigitalTwinPolicy
    exact = DigitalTwinPolicy(_models(), seed=5)
    line = ProductionLine(CFG, policy=exact, seed=1, sensors=False)
    assert exact.belief is line.cfg                      # no error: the twin uses the true model
    wrong = DigitalTwinPolicy(_models(), seed=5, twin_error=0.2)
    line = ProductionLine(CFG, policy=wrong, seed=1, sensors=False)
    for true_m, believed in zip(CFG["machines"], wrong.belief["machines"]):
        r = believed["cycle_time"] / true_m["cycle_time"]
        assert 0.8 <= r <= 1.2 and r != 1.0
    assert line.cfg["machines"][0]["cycle_time"] == CFG["machines"][0]["cycle_time"]   # truth untouched


def test_config_overrides():
    from pdmtwin.experiments import apply_overrides, parse_overrides
    cfg = apply_overrides(CFG, parse_overrides(["costs.margin_per_part=27.5"]))
    assert cfg["costs"]["margin_per_part"] == 27.5 and CFG["costs"]["margin_per_part"] == 55.0
    with pytest.raises(SystemExit):
        apply_overrides(CFG, {"costs.unknown": 1})


def test_opportunistic_rule_acts_when_another_machine_stops():
    from pdmtwin.prescriptive import OpportunisticPolicy
    models = _models(threshold=-1.0)                              # every machine always in alarm
    for m in models.rul.data:                                     # failure expected in 10 h:
        models.rul.data[m] = (np.zeros(5), np.full(5, 600.0))    # alarms postpone, stops are opportunities
    pol = OpportunisticPolicy(models, seed=1)
    ProductionLine(CFG, policy=pol, seed=2).run(2 * 1440)
    assert any(str(e.get("trigger", "")).startswith("opportunistic rule") for e in pol.log)
