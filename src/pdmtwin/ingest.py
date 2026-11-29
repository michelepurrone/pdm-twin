"""Ingestion service: MQTT -> normalisation -> InfluxDB.

Example:
    python -m pdmtwin.ingest --broker localhost --influx http://localhost:8086

The service subscribes to factory/#, checks and normalises every message
(topic structure, timestamp in UTC, numeric fields, units) and writes one
InfluxDB point per message:

    measurement  scalars | features | events | truth | scores | decisions
    tags         line, machine, state / event / trigger
    fields       the numeric values
    time         the timestamp of the measurement

Invalid messages are counted and discarded, never written.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import time
from datetime import datetime, timezone

from .messages import SIGNAL_FIELDS, TRUTH_FIELDS, decode, parse_topic

log = logging.getLogger("ingest")


class InvalidMessage(ValueError):
    pass


def _ts(value) -> datetime:
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError as e:
        raise InvalidMessage(f"bad timestamp {value!r}") from e
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)        # assume UTC when missing
    return dt.astimezone(timezone.utc)


def _num(name, value) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as e:
        raise InvalidMessage(f"{name} is not numeric: {value!r}") from e
    if not math.isfinite(v):
        raise InvalidMessage(f"{name} is not finite")
    return v


def normalize(topic: str, payload: bytes) -> dict:
    """Turn one MQTT message into a database point (a plain dict)."""
    try:
        line, machine, kind = parse_topic(topic)
        body = decode(payload)
    except (ValueError, UnicodeDecodeError) as e:
        raise InvalidMessage(str(e)) from e
    if "ts" not in body:
        raise InvalidMessage("missing ts")
    point = {"measurement": kind, "time": _ts(body["ts"]),
             "tags": {"line": line, "machine": machine}, "fields": {}}
    if kind in SIGNAL_FIELDS:
        point["tags"]["state"] = str(body.get("state", "unknown"))
        for f in SIGNAL_FIELDS[kind]:
            if f not in body:
                raise InvalidMessage(f"missing field {f}")
            point["fields"][f] = _num(f, body[f])
    elif kind == "events":
        point["tags"]["event"] = str(body.get("event", "unknown"))
        point["fields"]["duration_min"] = _num("duration_min", body.get("duration_min", 0))
    elif kind == "scores":
        point["fields"]["score"] = _num("score", body.get("score"))
        point["fields"]["threshold"] = _num("threshold", body.get("threshold"))
        point["fields"]["alarm"] = int(bool(body.get("alarm", False)))
        point["fields"]["driver"] = str(body.get("driver", ""))
    elif kind == "decisions":
        point["tags"]["trigger"] = str(body.get("trigger", "alarm"))
        point["fields"]["delay_h"] = _num("delay_h", body.get("delay_h"))
        point["fields"]["score"] = _num("score", body.get("score"))
        point["fields"]["driver"] = str(body.get("driver", ""))
    elif kind == "truth":
        point["fields"]["health"] = _num("health", body["health"])
        point["fields"]["anomaly_injected"] = int(bool(body.get("anomaly_injected", False)))
    return point


class Ingestor:
    def __init__(self, writer):
        """writer: callable receiving a normalised point."""
        self.writer = writer
        self.ok = 0
        self.rejected = 0

    def on_message(self, topic: str, payload: bytes) -> None:
        try:
            point = normalize(topic, payload)
        except InvalidMessage as e:
            self.rejected += 1
            log.warning("discarded message on %s: %s", topic, e)
            return
        self.writer(point)
        self.ok += 1


def influx_writer(url: str, token: str, org: str, bucket: str):
    from influxdb_client import InfluxDBClient, Point, WriteOptions

    client = InfluxDBClient(url=url, token=token, org=org)
    api = client.write_api(write_options=WriteOptions(batch_size=500, flush_interval=1000))

    def write(p: dict) -> None:
        pt = Point(p["measurement"]).time(p["time"])
        for k, v in p["tags"].items():
            pt = pt.tag(k, v)
        for k, v in p["fields"].items():
            pt = pt.field(k, v)
        api.write(bucket=bucket, record=pt)

    def close():
        api.close()
        client.close()

    write.close = close
    return write


def main(argv=None):
    import paho.mqtt.client as mqtt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--influx", default="http://localhost:8086")
    ap.add_argument("--token", default=os.environ.get("INFLUX_TOKEN", "pdmtwin-dev-token"))
    ap.add_argument("--org", default="pdmtwin")
    ap.add_argument("--bucket", default="line1")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    writer = influx_writer(a.influx, a.token, a.org, a.bucket)
    ing = Ingestor(writer)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="pdmtwin-ingest")
    client.on_connect = lambda c, u, f, rc, p=None: c.subscribe("factory/#", qos=1)
    client.on_message = lambda c, u, m: ing.on_message(m.topic, m.payload)
    client.connect(a.broker, a.port)
    client.loop_start()
    log.info("listening on %s:%s, writing to %s/%s", a.broker, a.port, a.influx, a.bucket)
    try:
        while True:
            time.sleep(10)
            log.info("written %d points, rejected %d", ing.ok, ing.rejected)
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        writer.close()


if __name__ == "__main__":
    main()
