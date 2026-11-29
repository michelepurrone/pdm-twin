"""Run the line in (accelerated) real time and publish its signals via MQTT.

Example:
    python -m pdmtwin.publisher --speed 600          # live: 1 simulated hour every 6 s
    python -m pdmtwin.publisher --speed 0 --days 30  # backfill 30 days ending now
    python -m pdmtwin.publisher --speed 0 --days 30 --models models/baseline.pkl --policy prescriptive
                                                     # also anomaly scores and Digital Twin decisions

Each machine behaves as a field device that sends its own measurements; the
publisher is the "edge" of the architecture.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone

import paho.mqtt.client as mqtt
import simpy
import simpy.rt

from .line import CorrectivePolicy, PreventivePolicy, ProductionLine
from .messages import SIGNAL_FIELDS, encode, sim_to_utc, topic
from .monitor import MonitorSink
from .prescriptive import DigitalTwinPolicy, Models, PredictivePolicy
from .run import load_config


class MqttSink:
    """Line sink that converts simulator records into MQTT messages."""

    def __init__(self, client, line_name: str, start: datetime, with_truth: bool = True,
                 time_scale: float = 1.0, throttle: bool = False):
        self.client = client
        self.time_scale = time_scale
        self.throttle = throttle
        self.line = line_name
        self.start = start
        self.with_truth = with_truth
        self.sent = 0

    def messages(self, kind: str, rec: dict):
        """Yield (topic, payload) pairs for one simulator record."""
        ts = sim_to_utc(rec["t"], self.start, self.time_scale)
        m = rec["machine"]
        if kind in ("scalar", "features"):
            k = "scalars" if kind == "scalar" else "features"
            body = {"ts": ts, "state": rec["state"]}
            body.update({f: rec[f] for f in SIGNAL_FIELDS[k]})
            yield topic(self.line, m, k), encode(body)
            if self.with_truth and kind == "scalar":
                yield topic(self.line, m, "truth"), encode(
                    {"ts": ts, "health": rec["health"], "anomaly_injected": rec["anomaly_injected"]})
        elif kind == "event":
            yield topic(self.line, m, "events"), encode(
                {"ts": ts, "event": rec["event"], "duration_min": rec["duration"]})
        elif kind == "score":
            yield topic(self.line, m, "scores"), encode(
                {"ts": ts, "score": rec["score"], "threshold": rec["threshold"], "alarm": bool(rec["alarm"]),
                 "driver": rec.get("driver", "")})
        elif kind == "decision":
            yield topic(self.line, m, "decisions"), encode(
                {"ts": ts, "trigger": rec["trigger"], "delay_h": rec["delay_h"], "score": rec["score"],
                 "driver": rec.get("driver", "")})

    def __call__(self, kind: str, rec: dict) -> None:
        for t, p in self.messages(kind, rec):
            self.client.publish(t, p, qos=1 if kind in ("event", "decision") else 0)
            self.sent += 1
            if self.throttle and self.sent % 500 == 0:
                time.sleep(0.02)    # let broker and subscribers keep up during a backfill


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/line.yaml")
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--days", type=float, default=30)
    ap.add_argument("--speed", type=float, default=600,
                    help="simulated seconds per real second; 0 = as fast as possible")
    ap.add_argument("--policy", default="corrective",
                    choices=["corrective", "preventive", "predictive", "prognostic", "prescriptive"],
                    help="predictive, prognostic and prescriptive need --models")
    ap.add_argument("--interval", type=float, default=7000)
    ap.add_argument("--models", default=None,
                    help="trained models (e.g. models/baseline.pkl): publish anomaly scores and decisions")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-truth", action="store_true", help="do not publish ground-truth labels")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="pdmtwin-line")
    client.connect(a.broker, a.port)
    client.loop_start()

    now = datetime.now(timezone.utc).replace(microsecond=0)
    if a.speed > 0:
        # Live demo: the simulated time runs `speed` times faster and the
        # timestamps follow the wall clock, so the dashboard shows data "now".
        env = simpy.rt.RealtimeEnvironment(factor=60.0 / a.speed, strict=False)
        start, scale = now, 1.0 / a.speed
    else:
        # Batch backfill: the whole history ends at the present moment.
        env = simpy.Environment()
        start, scale = now - timedelta(days=a.days), 1.0
    sink = MqttSink(client, cfg["line"]["name"], start, with_truth=not a.no_truth,
                    time_scale=scale, throttle=a.speed <= 0)
    models = Models.load(a.models) if a.models else None
    if a.policy == "preventive":
        policy = PreventivePolicy(a.interval)
    elif a.policy == "corrective":
        policy = CorrectivePolicy()
    elif models is None:
        raise SystemExit(f"--policy {a.policy} needs --models")
    elif a.policy == "predictive":
        policy = PredictivePolicy(models)
    else:
        policy = DigitalTwinPolicy(models, seed=a.seed or 0, use_twin=a.policy == "prescriptive")
    sinks = [sink]
    if models is not None:
        sinks.append(MonitorSink(models, sink, policy))
    line = ProductionLine(cfg, policy=policy, sinks=sinks, env=env, seed=a.seed)
    print(f"publishing {cfg['line']['name']} to {a.broker}:{a.port}, speed x{a.speed or 'max'}")
    t0 = time.time()
    try:
        kpi = line.run(a.days * 1440)
        print(kpi)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        client.loop_stop()
        client.disconnect()
        print(f"{sink.sent} messages in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
