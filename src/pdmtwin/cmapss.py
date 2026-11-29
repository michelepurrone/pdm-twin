"""Validation of the detectors on the NASA C-MAPSS benchmark (subset FD001).

FD001 contains 100 turbofan engines run until failure under one operating
condition and one fault mode (Saxena et al., 2008). The same protocol used
for the simulated line is applied, translated to engines:

* engines 1-70 provide training data; as for the line, only the first
  30 flight cycles of each engine are treated as healthy;
* engines 71-100 are the test set, with their full run-to-failure history;
* a window is positive when the failure is less than 30 cycles away; alarms
  raised more than 60 cycles before the failure are false alarms.

Inputs are the 14 sensors that vary in FD001; the other 7 are constant and
are dropped, as is common in the literature.

Download the data once with:
    git clone https://github.com/edwardzjl/CMAPSSData.git data/cmapss

Example:
    python -m pdmtwin.cmapss --data data/cmapss --out results/cmapss
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluate import evaluate

SENSORS = [f"s{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
COLUMNS = ["unit", "cycle_n", "op1", "op2", "op3", *[f"s{i}" for i in range(1, 22)]]


def load(data_dir: str | Path, subset: str = "FD001") -> pd.DataFrame:
    """Return the training trajectories in the format used by the evaluation."""
    d = pd.read_csv(Path(data_dir) / f"train_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    d["ttf"] = d.groupby("unit")["cycle_n"].transform("max") - d["cycle_n"]  # remaining useful life
    return pd.DataFrame({
        "machine": subset,
        "cycle": d["unit"],                       # each engine is one run-to-failure cycle
        "t": d["unit"] * 1000 + d["cycle_n"],     # monotone time: engines one after another
        "since_renewal": d["cycle_n"],
        **{s: d[s] for s in SENSORS},
        "ttf": d["ttf"].astype(float),
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/cmapss")
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--out", default="results/cmapss")
    ap.add_argument("--train-units", type=int, default=70)
    ap.add_argument("--healthy-cycles", type=int, default=30)
    ap.add_argument("--horizon", type=float, default=30)
    ap.add_argument("--max-lead", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=5, help="training seeds, results as mean and std")
    a = ap.parse_args(argv)

    df = load(a.data, a.subset)
    train = df[df["cycle"] <= a.train_units]
    test = df[df["cycle"] > a.train_units]
    normal = train[train["since_renewal"] <= a.healthy_cycles]
    runs = []
    for r in range(a.repeats):
        res_r, test_f, *_ = evaluate(train, test, a.horizon, a.max_lead, a.seed + r, inputs=SENSORS,
                                     normal=normal, ttf_per_unit=1, row_units=1, smooth_window=5)
        runs.append(res_r.assign(seed=a.seed + r))
    res = pd.concat(runs, ignore_index=True)
    res = res.rename(columns={"lead_time_median_h": "lead_time_median_cycles",
                              "lead_time_min_h": "lead_time_min_cycles",
                              "false_alarms_per_1000h": "false_alarms_per_1000_cycles",
                              "failures": "engines"})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "metrics_all_seeds.csv", index=False)
    summary = res.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary.to_csv(out / "metrics.csv")
    meta = {"subset": a.subset, "train_engines": a.train_units, "test_engines": int(test["cycle"].nunique()),
            "normal_rows": len(normal), "test_rows": len(test_f), "horizon_cycles": a.horizon,
            "max_lead_cycles": a.max_lead}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    pd.set_option("display.width", 250)
    cols = ["precision", "recall", "f1", "average_precision", "detection_rate",
            "lead_time_median_cycles", "false_alarms_per_1000_cycles"]
    show = pd.DataFrame({c: summary[f"{c}_mean"].round(3).astype(str) + " ± " +
                         summary[f"{c}_std"].round(3).astype(str) for c in cols})
    print(show.T.to_string())
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
