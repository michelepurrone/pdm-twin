import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from pdmtwin.ingest import Ingestor, InvalidMessage, normalize
from pdmtwin.line import ProductionLine
from pdmtwin.messages import parse_topic, topic
from pdmtwin.publisher import MqttSink
from pdmtwin.run import load_config

CFG = load_config(Path(__file__).parents[1] / "config" / "line.yaml")
START = datetime(2026, 1, 1, tzinfo=timezone.utc)


class FakeClient:
    """Stands in for the MQTT client: keeps what would be published."""

    def __init__(self):
        self.out = []

    def publish(self, t, p, qos=0):
        self.out.append((t, p))


def test_topic_roundtrip():
    t = topic("line1", "M2", "features")
    assert t == "factory/line1/M2/features"
    assert parse_topic(t) == ("line1", "M2", "features")
    with pytest.raises(ValueError):
        parse_topic("factory/line1/M2")


def test_normalize_scalars():
    p = normalize("factory/line1/M1/scalars",
                  json.dumps({"ts": "2026-01-01T10:00:00+01:00", "state": "busy",
                              "temperature": "41.5", "current": 8.9}).encode())
    assert p["measurement"] == "scalars"
    assert p["time"] == datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)   # converted to UTC
    assert p["tags"] == {"line": "line1", "machine": "M1", "state": "busy"}
    assert p["fields"] == {"temperature": 41.5, "current": 8.9}


@pytest.mark.parametrize("payload,msg", [
    (b"not json", "Expecting value"),
    (b'{"state":"busy","temperature":1,"current":1}', "missing ts"),
    (b'{"ts":"yesterday","temperature":1,"current":1}', "bad timestamp"),
    (b'{"ts":"2026-01-01T00:00:00","temperature":1}', "missing field current"),
    (b'{"ts":"2026-01-01T00:00:00","temperature":"hot","current":1}', "not numeric"),
    (b'{"ts":"2026-01-01T00:00:00","temperature":NaN,"current":1}', "not finite"),
])
def test_normalize_rejects_bad_messages(payload, msg):
    with pytest.raises(InvalidMessage, match=msg):
        normalize("factory/line1/M1/scalars", payload)


def test_ingestor_counts_and_discards():
    written = []
    ing = Ingestor(written.append)
    ing.on_message("factory/line1/M1/scalars",
                   b'{"ts":"2026-01-01T00:00:00Z","state":"busy","temperature":40,"current":9}')
    ing.on_message("factory/line1/M1/scalars", b"garbage")
    ing.on_message("wrong/topic", b"{}")
    assert (ing.ok, ing.rejected, len(written)) == (1, 2, 1)


def test_publisher_to_ingestion_end_to_end():
    """One simulated day: every message produced by the line is accepted."""
    client = FakeClient()
    sink = MqttSink(client, "line1", START)
    ProductionLine(CFG, sinks=[sink], seed=1).run(1440)
    written = []
    ing = Ingestor(written.append)
    for t, p in client.out:
        ing.on_message(t, p)
    assert ing.rejected == 0
    kinds = {p["measurement"] for p in written}
    assert {"scalars", "features", "truth"} <= kinds
    per_kind = {k: sum(p["measurement"] == k for p in written) for k in kinds}
    assert per_kind["scalars"] == 3 * 1439          # one per machine per minute
    assert per_kind["features"] == 3 * 143          # one every 10 minutes
    # labels never travel with the signals
    assert all("health" not in p["fields"] for p in written if p["measurement"] != "truth")


def test_publisher_can_omit_truth():
    client = FakeClient()
    ProductionLine(CFG, sinks=[MqttSink(client, "line1", START, with_truth=False)], seed=1).run(60)
    assert client.out and not any(t.endswith("/truth") for t, _ in client.out)


def test_monitor_publishes_scores_and_decisions():
    """Scores and decisions of a scored policy reach the database like any other point."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_prescriptive import _models
    from pdmtwin.monitor import MonitorSink
    from pdmtwin.prescriptive import PredictivePolicy

    models = _models(threshold=-1.0)                     # every score is an alarm
    client = FakeClient()
    sink = MqttSink(client, "line1", START)
    pol = PredictivePolicy(models)
    mon = MonitorSink(models, sink, pol)
    ProductionLine(CFG, policy=pol, sinks=[sink, mon], seed=2).run(2 * 1440)
    written = []
    ing = Ingestor(written.append)
    for t, p in client.out:
        ing.on_message(t, p)
    assert ing.rejected == 0
    scores = [p for p in written if p["measurement"] == "scores"]
    decisions = [p for p in written if p["measurement"] == "decisions"]
    assert scores and all(p["fields"]["alarm"] == 1 for p in scores)
    from pdmtwin.dataset import INPUTS
    assert all(p["fields"]["driver"] in INPUTS for p in scores)
    assert len(decisions) == len(pol.log) > 0
    # the monitor scores exactly like the policy it watches: each decision was
    # taken on the score that the monitor published at the same instant
    published = {(p["tags"]["machine"], p["time"]): p["fields"]["score"] for p in scores}
    for p in decisions:
        assert published[(p["tags"]["machine"], p["time"])] == pytest.approx(p["fields"]["score"])
