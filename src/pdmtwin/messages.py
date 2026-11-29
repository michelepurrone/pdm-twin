"""Message format shared by the publisher and the ingestion service.

Topics follow the hierarchy  factory/<line>/<machine>/<kind>  where kind is
one of  scalars | features | events | truth | scores | decisions.
scores and decisions are produced by the monitoring layer (monitor.py), not
by the machines.

Payloads are JSON objects with a timestamp in ISO 8601 UTC and the values.
Ground-truth labels (health, time to failure, injected anomaly) travel on a
separate "truth" topic: in a real plant they would not exist, so keeping them
apart guarantees that no model can use them by mistake.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

TOPIC_ROOT = "factory"
KINDS = ("scalars", "features", "events", "truth", "scores", "decisions")
SIGNAL_FIELDS = {
    "scalars": ("temperature", "current"),
    "features": ("rms", "peak", "crest", "kurtosis", "band_low", "band_mid", "band_high"),
}
UNITS = {"temperature": "degC", "current": "A", "rms": "m/s2", "peak": "m/s2"}
TRUTH_FIELDS = ("health", "anomaly_injected")


def topic(line: str, machine: str, kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(kind)
    return f"{TOPIC_ROOT}/{line}/{machine}/{kind}"


def parse_topic(t: str) -> tuple[str, str, str]:
    parts = t.split("/")
    if len(parts) != 4 or parts[0] != TOPIC_ROOT or parts[3] not in KINDS:
        raise ValueError(f"unexpected topic {t!r}")
    return parts[1], parts[2], parts[3]


def sim_to_utc(t_min: float, start: datetime, scale: float = 1.0) -> str:
    """Timestamp of a simulated instant.

    scale = real minutes per simulated minute: 1 keeps the simulated time
    axis; 1/speed compresses it onto the wall clock for live demos.
    """
    return (start + timedelta(minutes=t_min * scale)).astimezone(timezone.utc).isoformat()


def encode(record: dict) -> bytes:
    return json.dumps(record, separators=(",", ":")).encode()


def decode(payload: bytes) -> dict:
    return json.loads(payload.decode())
