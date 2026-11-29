"""Run a simulation and save the generated data.

Example:
    python -m pdmtwin.run --config config/line.yaml --days 30 --out data/run1
    python -m pdmtwin.run --days 180 --policy preventive --interval 7000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .line import Collector, CorrectivePolicy, PreventivePolicy, ProductionLine


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def add_time_to_failure(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Label each sample with the minutes to the next failure of its machine.

    The value is NaN when the next renewal of the machine is a planned
    intervention (or nothing happens before the end of the run): in those
    cases the time to failure is unknown, i.e. right-censored.
    """
    df = df.copy()
    df["ttf"] = np.nan
    if events.empty:
        return df
    starts = events[events["event"].isin(["corrective", "preventive"])]
    for mid, g in df.groupby("machine"):
        ev = starts[starts["machine"] == mid].sort_values("t")
        if ev.empty:
            continue
        times = ev["t"].to_numpy()
        kinds = ev["event"].to_numpy()
        idx = np.searchsorted(times, g["t"].to_numpy(), side="left")
        ok = idx < len(times)
        ttf = np.full(len(g), np.nan)
        nxt = np.where(ok, idx, 0)
        is_fail = ok & (kinds[nxt] == "corrective")
        ttf[is_fail] = times[nxt[is_fail]] - g["t"].to_numpy()[is_fail]
        df.loc[g.index, "ttf"] = ttf
    return df


def simulate(cfg: dict, days: float, policy=None, anomalies=None, seed=None):
    col = Collector()
    line = ProductionLine(cfg, policy=policy, sinks=[col], anomalies=anomalies, seed=seed)
    kpi = line.run(days * 1440)
    ev = pd.DataFrame(col.data["event"], columns=["t", "machine", "event", "health_before", "duration"])
    sc = add_time_to_failure(pd.DataFrame(col.data["scalar"]), ev)
    fe = add_time_to_failure(pd.DataFrame(col.data["features"]), ev)
    return kpi, sc, fe, ev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/line.yaml")
    ap.add_argument("--days", type=float, default=30)
    ap.add_argument("--policy", choices=["corrective", "preventive"], default="corrective")
    ap.add_argument("--interval", type=float, default=7000,
                    help="operating minutes between planned actions (preventive policy)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="data/run")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    policy = PreventivePolicy(a.interval) if a.policy == "preventive" else CorrectivePolicy()
    kpi, sc, fe, ev = simulate(cfg, a.days, policy, seed=a.seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc.to_csv(out / "scalars.csv", index=False)
    fe.to_csv(out / "features.csv", index=False)
    ev.to_csv(out / "events.csv", index=False)
    (out / "kpi.json").write_text(json.dumps(kpi, indent=2))
    print(json.dumps(kpi, indent=2))
    print(f"saved {len(sc)} scalar rows, {len(fe)} feature rows, {len(ev)} events to {out}")


if __name__ == "__main__":
    main()
