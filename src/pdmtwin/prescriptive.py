"""Predictive and prescriptive maintenance policies.

Both policies watch the line through the same signals the detectors were
trained on, scored online exactly as in the offline evaluation.

* PredictivePolicy: as soon as the anomaly score of a machine crosses the
  alarm threshold, the machine is stopped for maintenance (when the part in
  progress is finished).
* DigitalTwinPolicy (prescriptive): when the alarm is raised, the decision is
  delegated to a Digital Twin of the line. The twin is initialised with the
  current state of the line (buffer levels, machines that are stopped) and
  simulates a set of alternatives, "maintain now / in 6 / 12 / 24 hours".
  Since the true health is unknown, the twin samples possible failure times
  from a prognostic model learned on historical run-to-failure data (the
  times to failure observed in the training run for similar scores). Each
  alternative is rated by its expected cost per hour of operation, the
  criterion of the classic age-replacement model (Barlow and Proschan, 1965):

      g(d) = E[cost of the action and of the production it makes the line lose]
             --------------------------------------------------------------------
                     E[operating time the current unit will have provided]

  Waiting longer uses more of the unit's life (larger denominator) but
  raises the risk of a breakdown, which costs more and stops the line for
  longer. The production lost is not a fixed value: the twin measures it
  by simulating the line, so a stop of the bottleneck weighs more than a
  stop of a machine protected by a buffer, and a stop that overlaps with a
  machine already down costs less. The plan is reviewed every 12 hours.
"""
from __future__ import annotations

import copy
import pickle
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import INPUTS, build, failure_cycles, normal_mask
from .features import FEATURE_NAMES
from .line import ProductionLine
from .models import Pipeline, ZScoreDetector


# --------------------------------------------------------------------- online scoring
class OnlineScorer:
    """Reproduces dataset.build + Pipeline.score one record at a time."""

    def __init__(self, pipe: Pipeline, steady_minutes: int = 45, min_busy: float = 0.75,
                 window: int = 10):
        self.pipe = pipe
        self.steady_minutes, self.min_busy, self.window = steady_minutes, min_busy, window
        self.busy = {}       # machine -> deque of busy flags (last steady_minutes)
        self.win = {}        # machine -> list of (t, temperature, current) while busy
        self.raw = {}        # machine -> raw scores of the current maintenance cycle
        self.score = {}      # machine -> last smoothed score
        self.last_z = {}     # machine -> standardised inputs of the last scored window
        mean, std = pipe.scaler.mean, pipe.scaler.std
        self.mean = {m: mean.loc[m].to_numpy() for m in mean.index}
        self.std = {m: std.loc[m].to_numpy() for m in std.index}

    def renew(self, machine: str) -> None:
        self.raw[machine] = deque(maxlen=self.pipe.smooth_window)
        self.score.pop(machine, None)

    def update(self, kind: str, rec: dict) -> float | None:
        """Feed one record; return the new smoothed score when there is one."""
        m = rec["machine"]
        if kind == "scalar":
            b = self.busy.setdefault(m, deque(maxlen=self.steady_minutes))
            b.append(rec["state"] == "busy")
            w = self.win.setdefault(m, [])
            if rec["state"] == "busy":
                w.append((rec["t"], rec["temperature"], rec["current"]))
            return None
        if kind != "features":
            return None
        t = rec["t"]
        w = [x for x in self.win.get(m, []) if x[0] > t - self.window]
        self.win[m] = []
        b = self.busy.get(m, ())
        steady = len(b) == self.steady_minutes and sum(b) / len(b) >= self.min_busy
        if rec["state"] != "busy" or not steady or not w:
            return None
        x = np.array([*(rec[f] for f in FEATURE_NAMES), np.mean([v[1] for v in w]),
                      np.mean([v[2] for v in w])])
        z = (x - self.mean[m]) / self.std[m]
        self.last_z[m] = z                     # standardised inputs, kept for explanations
        raw = float(self.pipe.detector.score(z[None, :])[0])
        r = self.raw.setdefault(m, deque(maxlen=self.pipe.smooth_window))
        r.append(raw)
        if len(r) < r.maxlen:                  # window not full yet (e.g. after a renewal)
            return None
        self.score[m] = float(np.median(r))
        return self.score[m]


# --------------------------------------------------------------------- prognostics
class RulModel:
    """Empirical distribution of the time to failure given the anomaly score.

    Built from historical run-to-failure data: for a new score, the times to
    failure observed at the k most similar scores (same machine, distance on
    a log scale) form the predictive distribution.
    """

    def __init__(self, k: int = 60):
        self.k = k

    def fit(self, df: pd.DataFrame, scores: np.ndarray) -> "RulModel":
        self.data = {}
        for m, g in df.assign(score=scores).groupby("machine"):
            g = g[g["score"] > 0]                # also drops windows without a score (NaN)
            self.data[m] = (np.log(g["score"].to_numpy()), g["ttf"].to_numpy())
        return self

    def sample(self, machine: str, score: float, n: int, rng: np.random.Generator) -> np.ndarray:
        ls, ttf = self.data[machine]
        idx = np.argsort(np.abs(ls - np.log(max(score, 1e-9))))[: self.k]
        return rng.choice(ttf[idx], size=n, replace=True)


@dataclass
class Models:
    pipe: Pipeline
    rul: RulModel

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "Models":
        with open(path, "rb") as f:
            return pickle.load(f)


def fit_models(train_dir: str | Path, detector=None) -> Models:
    """Detector trained as in the evaluation, prognostic model on the same run."""
    train = build(train_dir)
    pipe = Pipeline(detector or ZScoreDetector(), INPUTS).fit(train[normal_mask(train)])
    hist = failure_cycles(train)
    rul = RulModel().fit(hist, pipe.score(hist))
    return Models(pipe, rul)


# --------------------------------------------------------------------- policies
class _ScoredPolicy:
    def __init__(self, models: Models):
        self.models = models
        self.scorer = OnlineScorer(models.pipe)
        self.threshold = models.pipe.threshold
        self.plan: dict[str, float] = {}       # machine -> planned maintenance time
        self.renewed_at: dict[str, float] = {}  # machine -> end of the last maintenance
        self.log: list[dict] = []

    def attach(self, line) -> None:
        self.line = line

    def should_maintain(self, machine, now: float) -> bool:
        t = self.plan.get(machine.id)
        return t is not None and now >= t

    def observe(self, kind: str, rec: dict) -> None:
        if kind == "event":
            if rec["event"] in ("corrective_end", "preventive_end"):
                self.plan.pop(rec["machine"], None)
                self.renewed_at[rec["machine"]] = rec["t"]
                self.scorer.renew(rec["machine"])
                self.on_renewal(rec["machine"])
            return
        s = self.scorer.update(kind, rec)
        if s is not None and s > self.threshold:
            self.on_alarm(rec["machine"], rec["t"], s)

    def on_renewal(self, machine: str) -> None:
        pass


class PredictivePolicy(_ScoredPolicy):
    name = "predictive"

    def on_alarm(self, machine: str, now: float, score: float) -> None:
        if machine not in self.plan:
            self.plan[machine] = now
            self.log.append({"t": now, "machine": machine, "score": score, "delay_h": 0.0})


class DigitalTwinPolicy(_ScoredPolicy):
    name = "prescriptive"

    def __init__(self, models: Models, delays_h=(0, 6, 12, 24, 48, 96), samples: int = 8,
                 horizon_h: float = 36, twin_max_h: float = 24, review_h: float = 12,
                 seed: int = 0, use_twin: bool = True, deterministic: bool = True,
                 opportunistic: bool = True, alarm_lead_h: float = 24, twin_error: float = 0.0):
        """
        delays_h: candidate times of the intervention, from now
        twin_max_h: candidates up to this delay are simulated by the twin from the
            current state of the line; later ones use the nominal estimate, since the
            state of the line days ahead cannot be predicted
        use_twin=False is the ablation: same decision rule and prognostics, but the
            production lost by a stop is always the nominal estimate (mean stop
            duration x nominal rate of the line), whatever the state of the line
        opportunistic: when a machine stops, re-evaluate the others, since an
            intervention that overlaps with a stop may cost little production
        alarm_lead_h: in an opportunistic decision the alternative to acting now is
            to leave the machine alone until its own alarm, which in practice leads
            to an intervention about this long before the failure
        twin_error: model mismatch for the sensitivity analysis. Every cycle time
            and the mean repair and planned-intervention times believed by the
            policy are multiplied by an independent factor drawn uniformly in
            [1 - twin_error, 1 + twin_error] (one draw per run). 0 = exact model.
        """
        super().__init__(models)
        self.use_twin = use_twin
        self.deterministic = deterministic
        self.opportunistic = opportunistic
        if not use_twin:
            self.name = "prognostic"
        self.delays = [d * 60 for d in delays_h]
        self.samples, self.horizon, self.review = samples, horizon_h * 60, review_h * 60
        self.twin_max = twin_max_h * 60
        self.alarm_lead = alarm_lead_h * 60
        self.rng = np.random.default_rng(seed)
        self.twin_error = twin_error
        self.error_rng = np.random.default_rng([seed, 7919])   # separate stream: decisions unchanged
        self.next_review: dict[str, float] = {}

    def attach(self, line) -> None:
        super().attach(line)
        self.belief = self._belief(line.cfg)

    def _belief(self, cfg: dict) -> dict:
        """The model of the line used by the policy (the true one if twin_error = 0)."""
        if self.twin_error <= 0:
            return cfg
        b = copy.deepcopy(cfg)
        e = self.twin_error
        factors = {}
        for mc in b["machines"]:
            f = float(self.error_rng.uniform(1 - e, 1 + e))
            mc["cycle_time"] *= f
            factors[f"cycle_time_{mc['id']}"] = f
        for k in ("repair_time", "preventive_time"):
            f = float(self.error_rng.uniform(1 - e, 1 + e))
            b["maintenance"][k] *= f
            factors[k] = f
        self.belief_factors = factors
        return b

    def on_renewal(self, machine: str) -> None:
        self.next_review.pop(machine, None)

    def observe(self, kind: str, rec: dict) -> None:
        super().observe(kind, rec)
        if self.opportunistic and kind == "event" and rec["event"] in ("corrective", "preventive"):
            self.on_stop(rec["machine"], rec["t"])

    def on_alarm(self, machine: str, now: float, score: float) -> None:
        if now < self.next_review.get(machine, -np.inf):
            return
        if machine in self.plan and self.plan[machine] <= now:
            return                                   # already stopping
        d, rates = self.decide(machine, now, score)
        self.plan[machine] = now + d
        self.next_review[machine] = now + min(self.review, max(d, 60))
        self._log(now, machine, score, d, rates, "alarm")

    def on_stop(self, stopped: str, now: float) -> None:
        """Another machine has just stopped: is this a good moment to act on the others?"""
        for m in self.line.machines:
            y = m.id
            if y == stopped or m.state in ("down", "maintenance") or y not in self.scorer.score:
                continue
            if y in self.plan and self.plan[y] <= now:
                continue
            d, rates = self.decide(y, now, self.scorer.score[y], wait_for_alarm=True)
            if d == 0:                               # only act if acting now is the best choice
                self.plan[y] = now
                self._log(now, y, self.scorer.score[y], d, rates, f"opportunity ({stopped} stopped)")

    def _log(self, now, machine, score, d, rates, trigger):
        self.log.append({"t": now, "machine": machine, "score": score, "delay_h": d / 60,
                         "trigger": trigger,
                         **{("g_wait" if np.isinf(k) else f"g_{int(k / 60)}h"): v for k, v in rates.items()}})

    # -- the Digital Twin
    def _twin(self, snap: dict, seed: int, machine: str, fail_at: float | None,
              maintain_at: float | None) -> dict:
        cfg = self.belief
        # Nominal cycle times and stop durations: the only uncertainty that matters
        # for the decision, the failure time, comes from the sampled scenarios.
        tw = ProductionLine(cfg, seed=seed, sensors=False, wear=False, initial_state=snap,
                            deterministic=self.deterministic)
        m = tw.machine(machine)
        if fail_at is not None:
            m.fail_at = fail_at
        if maintain_at is not None:
            def request(env=tw.env, m=m):
                yield env.timeout(maintain_at)
                m.maintenance_requested = True
            tw.env.process(request())
        k = tw.run(self.horizon)
        return {"throughput": k["throughput"],
                "direct": k["cost_repairs"] + k["cost_preventive"] + k["cost_scrap"]}

    def _nominal_costs(self, margin: float) -> tuple[float, float]:
        """Cost of a breakdown and of a planned intervention with the nominal lost production."""
        m, c = self.belief["maintenance"], self.belief["costs"]
        rate = 1.0 / max(mc["cycle_time"] for mc in self.belief["machines"])   # parts per minute
        fail = c["corrective_repair"] + c["scrap_part"] + margin * rate * m["repair_time"]
        prev = c["preventive_action"] + margin * rate * m["preventive_time"]
        return fail, prev

    def decide(self, machine: str, now: float, score: float, wait_for_alarm: bool = False):
        snap = self.line.snapshot(self.belief["maintenance"])
        # age of the unit in calendar minutes, the same unit as the sampled times to failure
        age = now - self.renewed_at.get(machine, now - self.line.machine(machine).op_time_since_renewal)
        margin = self.line.cfg["costs"]["margin_per_part"]
        ttf = self.models.rul.sample(machine, score, self.samples, self.rng)
        fail_cost, prev_cost = self._nominal_costs(margin)
        if self.use_twin:
            seeds = self.rng.integers(0, 2**31, self.samples)
            ref = [self._twin(snap, int(s), machine, None, None)["throughput"] for s in seeds]
        rates = {}
        for d in self.delays:
            life = np.minimum(ttf, d).mean()
            if self.use_twin and d <= self.twin_max:
                cost = 0.0
                for s, f, r in zip(seeds, ttf, ref):
                    fails = f < d
                    out = self._twin(snap, int(s), machine, f if fails else None, None if fails else d)
                    cost += out["direct"] + margin * max(0, r - out["throughput"])
                cost /= self.samples
            else:
                cost = np.where(ttf < d, fail_cost, prev_cost).mean()
            rates[d] = float(cost / ((age + life) / 60))            # EUR per hour of unit life
        if wait_for_alarm:
            # leave the machine to the alarm path: planned intervention near the end of its life
            life = np.maximum(ttf - self.alarm_lead, 0).mean()
            rates[float("inf")] = float(prev_cost / ((age + life) / 60))
        best = min(rates, key=rates.get)
        return best, rates


class OpportunisticPolicy(DigitalTwinPolicy):
    """Ablation: prescriptive without twin plus a simple opportunistic rule.

    Same prognostic decisions as the policy without twin; in addition, when a
    machine stops (breakdown or planned intervention), every other machine
    that is in alarm and whose median predicted time to failure is below
    `opp_lead_h` is maintained at the same time. This is the classic
    opportunistic grouping rule of multi-component maintenance: it exploits
    stops without simulating the line. opp_lead_h = inf means "every machine
    in alarm".
    """
    name = "opportunistic"

    def __init__(self, models: Models, seed: int = 0, opp_lead_h: float = float("inf"), **kw):
        super().__init__(models, seed=seed, use_twin=False, opportunistic=False, **kw)
        self.name = "opportunistic"
        self.opp_lead = opp_lead_h * 60

    def observe(self, kind: str, rec: dict) -> None:
        super().observe(kind, rec)
        if kind != "event" or rec["event"] not in ("corrective", "preventive"):
            return
        now, stopped = rec["t"], rec["machine"]
        for m in self.line.machines:
            y = m.id
            if y == stopped or m.state in ("down", "maintenance"):
                continue
            if y in self.plan and self.plan[y] <= now:
                continue
            s = self.scorer.score.get(y)
            if s is None or s <= self.threshold:
                continue
            if np.isfinite(self.opp_lead):
                ttf = self.models.rul.sample(y, s, self.samples, self.rng)
                if np.median(ttf) > self.opp_lead:
                    continue
            self.plan[y] = now
            self.log.append({"t": now, "machine": y, "score": s, "delay_h": 0.0,
                             "trigger": f"opportunistic rule ({stopped} stopped)"})
