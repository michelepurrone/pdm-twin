"""Online monitoring for the live platform: anomaly scores and maintenance decisions.

The sink below sits next to the MQTT sink of the publisher. It scores the
signals of every machine online, exactly as the maintenance policies do
(same OnlineScorer, same trained models), and turns the result into records
that the publisher sends on the `scores` topic. When the line runs under a
scored policy (predictive, prescriptive, ...), every new decision of the
policy is also forwarded, on the `decisions` topic.

Each score comes with its main *driver*: the input that deviates most from
the normal behaviour of that machine (largest absolute z-score). For the
statistical baseline, whose score is exactly that largest deviation, the
driver is a complete explanation of the score; for the other detectors it
is only an indication.

Only observable data are used: machine state, temperature, current and
vibration features. The records produced here are for the dashboards; the
experiments of the thesis do not use this module, so their results do not
depend on it.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .dataset import INPUTS
from .prescriptive import Models, OnlineScorer

Emit = Callable[[str, dict], None]


class MonitorSink:
    def __init__(self, models: Models, emit: Emit, policy=None):
        """emit(kind, record) receives "score" and "decision" records."""
        self.scorer = OnlineScorer(models.pipe)
        self.threshold = models.pipe.threshold
        self.emit = emit
        self.policy = policy
        self._seen = 0
        self.driver: dict[str, str] = {}

    def __call__(self, kind: str, rec: dict) -> None:
        if kind == "event" and rec["event"] in ("corrective_end", "preventive_end"):
            self.scorer.renew(rec["machine"])
        elif kind in ("scalar", "features"):
            s = self.scorer.update(kind, rec)
            if s is not None:
                m = rec["machine"]
                self.driver[m] = INPUTS[int(np.argmax(np.abs(self.scorer.last_z[m])))]
                self.emit("score", {"t": rec["t"], "machine": m, "score": s, "threshold": self.threshold,
                                    "alarm": s > self.threshold, "driver": self.driver[m]})
        self._forward_decisions()

    def _forward_decisions(self) -> None:
        log = getattr(self.policy, "log", None)
        if not log:
            return
        for d in log[self._seen:]:
            self.emit("decision", {"t": d["t"], "machine": d["machine"], "score": d["score"],
                                   "delay_h": d["delay_h"], "trigger": d.get("trigger", "alarm"),
                                   "driver": self.driver.get(d["machine"], "")})
        self._seen = len(log)
