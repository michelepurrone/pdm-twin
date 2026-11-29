"""Discrete-event simulation of a serial production line with SimPy.

Three machines in series are separated by finite buffers. Each machine
degrades while it processes parts, fails when its health reaches zero and
is then repaired. A maintenance policy decides, before each new part,
whether to stop the machine for a planned intervention. While the line
runs, a sampler per machine produces the sensor signals and passes them to
one or more sinks (an in-memory collector, an MQTT publisher, ...).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import simpy

from .degradation import GammaDegradation
from .features import extract_features
from .signals import SignalGenerator

Sink = Callable[[str, dict], None]


# --------------------------------------------------------------------- policies
class CorrectivePolicy:
    """Run to failure: never stop for planned maintenance."""
    name = "corrective"

    def should_maintain(self, machine: "Machine", now: float) -> bool:
        return False

    def observe(self, kind: str, record: dict) -> None:
        pass


class PreventivePolicy:
    """Time-based maintenance after a fixed amount of operating time."""
    name = "preventive"

    def __init__(self, interval: float | dict):
        self.interval = interval

    def should_maintain(self, machine: "Machine", now: float) -> bool:
        iv = self.interval[machine.id] if isinstance(self.interval, dict) else self.interval
        return machine.op_time_since_renewal >= iv

    def observe(self, kind: str, record: dict) -> None:
        pass


# --------------------------------------------------------------------- anomalies
@dataclass
class Anomaly:
    machine: str
    type: str          # accelerated_wear | vibration_spikes | thermal_drift
    start: float
    duration: float
    magnitude: float

    def active(self, t: float) -> bool:
        return self.start <= t < self.start + self.duration


def anomaly_effects(anomalies: Iterable[Anomaly], machine_id: str, t: float) -> dict:
    eff = {"wear_rate": 1.0, "spike_prob": 0.0, "temp_offset": 0.0, "active": False}
    for a in anomalies:
        if a.machine != machine_id or not a.active(t):
            continue
        eff["active"] = True
        if a.type == "accelerated_wear":
            eff["wear_rate"] *= a.magnitude
        elif a.type == "vibration_spikes":
            eff["spike_prob"] = max(eff["spike_prob"], a.magnitude)
        elif a.type == "thermal_drift":
            eff["temp_offset"] += a.magnitude * (t - a.start) / a.duration
        else:
            raise ValueError(f"unknown anomaly type {a.type}")
    return eff


# --------------------------------------------------------------------- KPIs
@dataclass
class Kpi:
    throughput: int = 0
    scrap: int = 0
    failures: dict = field(default_factory=dict)
    preventive: dict = field(default_factory=dict)
    downtime_corrective: float = 0.0
    downtime_preventive: float = 0.0
    cost_repairs: float = 0.0
    cost_preventive: float = 0.0
    cost_scrap: float = 0.0
    cost_lost_production: float = 0.0
    health_at_preventive: list = field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return self.cost_repairs + self.cost_preventive + self.cost_scrap + self.cost_lost_production

    def close(self, horizon_min: float, nominal_rate: float, margin: float) -> None:
        """Value the production lost with respect to an always-running line.

        nominal_rate: parts per minute of the line without stops (set by the
        bottleneck); margin: contribution margin of one part.
        """
        self.nominal_throughput = horizon_min * nominal_rate
        lost = max(0.0, self.nominal_throughput - self.throughput)
        self.cost_lost_production = lost * margin

    def as_dict(self, horizon_min: float) -> dict:
        return {
            "horizon_days": horizon_min / 1440,
            "throughput": self.throughput,
            "nominal_throughput": getattr(self, "nominal_throughput", float("nan")),
            "scrap": self.scrap,
            "failures": sum(self.failures.values()),
            "preventive_actions": sum(self.preventive.values()),
            "downtime_corrective_h": self.downtime_corrective / 60,
            "downtime_preventive_h": self.downtime_preventive / 60,
            "cost_repairs": self.cost_repairs,
            "cost_preventive": self.cost_preventive,
            "cost_scrap": self.cost_scrap,
            "cost_lost_production": self.cost_lost_production,
            "total_cost": self.total_cost,
            "health_at_preventive_mean": (float(np.mean(self.health_at_preventive))
                                          if self.health_at_preventive else float("nan")),
            "failures_by_machine": dict(self.failures),
            "preventive_by_machine": dict(self.preventive),
        }


# --------------------------------------------------------------------- machine
class Machine:
    def __init__(self, line: "ProductionLine", cfg: dict, upstream, downstream,
                 seed_seq: np.random.SeedSequence, initial_health: float,
                 initial_downtime: float = 0.0):
        self.line = line
        self.env = line.env
        self.id = cfg["id"]
        self.cfg = cfg
        self.upstream = upstream
        self.downstream = downstream
        r_deg, r_proc, r_sig = (np.random.default_rng(s) for s in seed_seq.spawn(3))
        self.rng = r_proc
        dcfg = line.cfg.get("degradation", {})
        self.deg = GammaDegradation(cfg["mean_life"], cfg.get("unit_cv", dcfg.get("unit_cv", 0.35)),
                                    cfg.get("path_cv", dcfg.get("path_cv", 0.10)), r_deg)
        self.deg.health = initial_health
        self.signals = SignalGenerator(line.cfg["signals"], cfg, line.cfg["sampling"], r_sig,
                                       line.cfg.get("degradation", {}).get("signal_unit_cv", 0.0))
        self.state = "starved"
        self.load = 0.0
        self.op_time_since_renewal = (1 - initial_health) * cfg["mean_life"]
        self.maintenance_requested = False
        self.fail_at = None            # twin only: forced failure time
        self.initial_downtime = initial_downtime
        line.kpi.failures[self.id] = 0
        line.kpi.preventive[self.id] = 0
        self.process = self.env.process(self.run())
        if line.sensors:
            self.env.process(self.sample())

    # -- helpers
    def _duration(self, mean: float, cv: float) -> float:
        if self.line.deterministic:            # nominal times (Digital Twin)
            return mean
        return max(0.3 * mean, self.rng.normal(mean, cv * mean))

    def _stop(self, kind: str):
        m, k, c = self.line.cfg["maintenance"], self.line.kpi, self.line.cfg["costs"]
        self.stop_start = self.env.now
        if kind == "corrective":
            self.state = "down"
            dur = self._duration(m["repair_time"], m["repair_time_cv"])
            k.failures[self.id] += 1
            k.downtime_corrective += dur
            k.cost_repairs += c["corrective_repair"]
        else:
            self.state = "maintenance"
            dur = self._duration(m["preventive_time"], m["preventive_time_cv"])
            k.preventive[self.id] += 1
            k.health_at_preventive.append(self.deg.health)
            k.downtime_preventive += dur
            k.cost_preventive += c["preventive_action"]
        self.line.emit("event", {"t": self.env.now, "machine": self.id, "event": kind,
                                 "health_before": self.deg.health, "duration": dur})
        yield self.env.timeout(dur)
        self.deg.renew()
        self.signals.new_unit()
        self.op_time_since_renewal = 0.0
        self.maintenance_requested = False
        self.line.emit("event", {"t": self.env.now, "machine": self.id,
                                 "event": f"{kind}_end", "health_before": 1.0, "duration": 0.0})

    # -- main process
    def run(self):
        env, cfg = self.env, self.cfg
        if self.initial_downtime > 0:         # twin started while this machine is stopped
            self.state = "down"
            yield env.timeout(self.initial_downtime)
        while True:
            if self.maintenance_requested or self.line.policy.should_maintain(self, env.now):
                yield from self._stop("preventive")
            self.state = "starved"
            part = (yield self.upstream.get()) if self.upstream is not None else None
            self.state = "busy"
            # Parts differ (material, size): each one loads the machine differently.
            lo, hi = self.line.cfg["signals"].get("load_range", [1.0, 1.0])
            self.load = float(self.rng.uniform(lo, hi))
            remaining = self._duration(cfg["cycle_time"], cfg["cycle_cv"])
            failed = False
            while remaining > 0:
                step = min(1.0, remaining)
                yield env.timeout(step)
                self.op_time_since_renewal += step
                remaining -= step
                if self.line.wear:
                    eff = anomaly_effects(self.line.anomalies, self.id, env.now)
                    self.deg.step(step, eff["wear_rate"] * self.load)   # heavier parts wear faster
                    failed = self.deg.failed
                else:
                    failed = self.fail_at is not None and env.now >= self.fail_at
                if failed:
                    self.fail_at = None
                    break
            if failed:
                self.line.kpi.scrap += 1
                self.line.kpi.cost_scrap += self.line.cfg["costs"]["scrap_part"]
                yield from self._stop("corrective")
                continue
            self.state = "blocked"
            if self.downstream is not None:
                yield self.downstream.put(part)
            else:
                self.line.kpi.throughput += 1

    # -- sensors
    def sample(self):
        env, s = self.env, self.line.cfg["sampling"]
        dt, every = s["scalar_interval"], s["vibration_interval"]
        n = 0
        while True:
            yield env.timeout(dt)
            n += 1
            load = self.load if self.state == "busy" else 0.0
            eff = anomaly_effects(self.line.anomalies, self.id, env.now)
            rec = {"t": env.now, "machine": self.id, "state": self.state,
                   "health": self.deg.health, "anomaly_injected": eff["active"]}
            rec.update(self.signals.scalars(self.deg.health, load, dt, eff["temp_offset"]))
            self.line.emit("scalar", rec)
            if n * dt % every == 0:
                x = self.signals.vibration_snapshot(self.deg.health, load, eff["spike_prob"])
                frec = {"t": env.now, "machine": self.id, "state": self.state,
                        "health": self.deg.health, "anomaly_injected": eff["active"]}
                frec.update(extract_features(x, s["vibration_fs"]))
                self.line.emit("features", frec)
                if self.line.keep_raw:
                    self.line.emit("raw", {"t": env.now, "machine": self.id, "x": x})


# --------------------------------------------------------------------- line
class ProductionLine:
    def __init__(self, cfg: dict, policy=None, sinks: Iterable[Sink] = (),
                 anomalies: Iterable[dict] | None = None, seed: int | None = None,
                 keep_raw: bool = False, env: simpy.Environment | None = None,
                 sensors: bool = True, wear: bool = True, initial_state: dict | None = None,
                 deterministic: bool = False):
        """
        sensors: generate sensor signals (off in the Digital Twin, for speed)
        wear: machines degrade and fail by themselves; when False (Digital
              Twin) failures happen only when forced through Machine.fail_at
        initial_state: start from a given state instead of an empty line,
              {"buffers": [n, ...], "downtime": {machine_id: minutes}}
        deterministic: nominal cycle times and stop durations (Digital Twin)
        """
        self.cfg = cfg
        self.deterministic = deterministic
        self.sensors = sensors
        self.wear = wear
        self.env = env or simpy.Environment()
        self.policy = policy or CorrectivePolicy()
        self.sinks = list(sinks)
        self.keep_raw = keep_raw
        raw_anoms = (cfg.get("anomalies") or []) if anomalies is None else anomalies
        self.anomalies = [Anomaly(**a) for a in raw_anoms]
        self.kpi = Kpi()
        ss = np.random.SeedSequence(cfg.get("seed", 0) if seed is None else seed)
        ss_init, *ss_m = ss.spawn(1 + len(cfg["machines"]))
        r_init = np.random.default_rng(ss_init)
        lo, hi = cfg["line"].get("initial_health_range", [1.0, 1.0])
        cap = cfg["line"]["buffer_capacity"]
        self.buffers = [simpy.Store(self.env, capacity=cap) for _ in cfg["machines"][1:]]
        init = initial_state or {}
        for b, n in zip(self.buffers, init.get("buffers", [])):
            b.items.extend([None] * int(min(n, cap)))
        self.machines = []
        for i, mcfg in enumerate(cfg["machines"]):
            up = self.buffers[i - 1] if i > 0 else None
            down = self.buffers[i] if i < len(self.buffers) else None
            self.machines.append(Machine(self, mcfg, up, down, ss_m[i], float(r_init.uniform(lo, hi)),
                                         init.get("downtime", {}).get(mcfg["id"], 0.0)))
        self.t0 = self.env.now
        bottleneck = max(m["cycle_time"] for m in cfg["machines"])
        self.nominal_rate = 1.0 / bottleneck
        self.policy.attach(self) if hasattr(self.policy, "attach") else None

    def machine(self, machine_id: str) -> "Machine":
        return next(m for m in self.machines if m.id == machine_id)

    def snapshot(self, maintenance_cfg: dict | None = None) -> dict:
        """Observable state of the line, used to initialise the Digital Twin.

        maintenance_cfg: the stop durations the observer believes in (by default
        the true ones); used to estimate how long a current stop will last.
        """
        m_cfg = maintenance_cfg or self.cfg["maintenance"]
        downtime = {}
        for m in self.machines:
            if m.state in ("down", "maintenance"):
                mean = m_cfg["repair_time"] if m.state == "down" else m_cfg["preventive_time"]
                elapsed = self.env.now - getattr(m, "stop_start", self.env.now)
                downtime[m.id] = max(10.0, mean - elapsed)     # expected remaining stop
        return {"buffers": [len(b.items) for b in self.buffers], "downtime": downtime}

    def emit(self, kind: str, record: dict) -> None:
        for s in self.sinks:
            s(kind, record)
        self.policy.observe(kind, record)

    def run(self, minutes: float) -> dict:
        self.env.run(until=self.env.now + minutes)
        horizon = self.env.now - self.t0
        self.kpi.close(horizon, self.nominal_rate, self.cfg["costs"]["margin_per_part"])
        return self.kpi.as_dict(horizon)


class Collector:
    """In-memory sink that stores every record by kind."""

    def __init__(self, kinds=("scalar", "features", "event")):
        self.kinds = set(kinds)
        self.data = {k: [] for k in self.kinds}

    def __call__(self, kind: str, record: dict) -> None:
        if kind in self.kinds:
            self.data[kind].append(record)
