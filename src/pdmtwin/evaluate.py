"""Train the detectors and evaluate them on an independent test run.

Example:
    python -m pdmtwin.evaluate --train data/train --test data/test --out results/detection

Protocol
--------
* Training data: the first 48 hours after every maintenance action in the
  training run, the only time a machine is known to be healthy. No failure
  label is used to train the models or to set their thresholds.
* Threshold: 99.5th percentile of the smoothed score on held-out normal data.
* Test data: a separate run with a different random seed, restricted to the
  maintenance cycles that end with a failure (so the time to failure is known).

Metrics
-------
* sample level: a window is positive when the failure is less than
  `horizon` hours away; precision, recall and F1 at the threshold, and the
  average precision (area under the precision-recall curve), which does not
  depend on the threshold;
* event level: a failure is detected if at least one alarm is raised in the
  `horizon` hours before it; the lead time is how long before the failure
  the first alarm of the last `max_lead` hours was raised; false alarms are
  alarm episodes that start when the failure is more than `max_lead` hours
  away, per 1000 hours of running time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from .dataset import INPUTS, build, failure_cycles, normal_mask
from .models import DETECTORS, Pipeline


def event_metrics(df: pd.DataFrame, alarm: np.ndarray, horizon_h: float, max_lead_h: float,
                  ttf_per_unit: float = 60, row_units: float = 10 / 60) -> dict:
    """Event-level metrics.

    Times are expressed in a generic unit: hours for the simulated line
    (ttf in minutes, so ttf_per_unit = 60, one row = 10 min = 1/6 h), flight
    cycles for C-MAPSS (ttf_per_unit = 1, one row = 1 cycle).
    """
    d = df.assign(alarm=alarm, ttf_h=df["ttf"] / ttf_per_unit)
    detected, leads = 0, []
    false_episodes, healthy_hours = 0, 0.0
    n_fail = 0
    for _, c in d.groupby(["machine", "cycle"]):
        c = c.sort_values("t")
        n_fail += 1
        near = c[c["ttf_h"] <= max_lead_h]
        if (near.loc[near["ttf_h"] <= horizon_h, "alarm"]).any():
            detected += 1
            leads.append(float(near.loc[near["alarm"], "ttf_h"].max()))
        far = c[c["ttf_h"] > max_lead_h]
        healthy_hours += len(far) * row_units
        a = far["alarm"].to_numpy()
        false_episodes += int(a[0]) + int(np.sum(a[1:] & ~a[:-1])) if len(a) else 0
    out = {
        "failures": n_fail,
        "detection_rate": detected / n_fail if n_fail else np.nan,
        "lead_time_median_h": float(np.median(leads)) if leads else np.nan,
        "lead_time_min_h": float(np.min(leads)) if leads else np.nan,
        "false_alarms_per_1000h": 1000 * false_episodes / healthy_hours if healthy_hours else np.nan,
    }
    if "health" in d and d["health"].notna().all():
        out.update(health_metrics(d, row_units))
    return out


def health_metrics(d: pd.DataFrame, row_units: float, healthy: float = 0.8) -> dict:
    """Metrics that need the true health, available only in simulation.

    A fixed time horizon cannot tell a false alarm from an early detection on
    a unit that simply lives longer than average. With the true health:
    * a false alarm is an alarm episode that starts while health > `healthy`;
    * the health at the first alarm of each cycle measures how early the
      degradation is noticed (higher = earlier).
    """
    first, episodes, hours = [], 0, 0.0
    for _, c in d.groupby(["machine", "cycle"]):
        c = c.sort_values("t")
        a, h = c["alarm"].to_numpy(), c["health"].to_numpy()
        if a.any():
            first.append(float(h[np.argmax(a)]))
        start = a & np.r_[True, ~a[:-1]]
        episodes += int(np.sum(start & (h > healthy)))
        hours += float(np.sum(h > healthy)) * row_units
    return {"health_at_first_alarm_median": float(np.median(first)) if first else np.nan,
            "false_alarms_healthy_per_1000h": 1000 * episodes / hours if hours else np.nan}


def evaluate(train: pd.DataFrame, test: pd.DataFrame, horizon_h: float = 72,
             max_lead_h: float = 168, seed: int = 0, inputs: list[str] = INPUTS,
             normal: pd.DataFrame | None = None, ttf_per_unit: float = 60,
             row_units: float = 10 / 60, smooth_window: int = 6):
    normal = train[normal_mask(train)] if normal is None else normal
    test_f = failure_cycles(test)
    y = (test_f["ttf"] / ttf_per_unit <= horizon_h).to_numpy()
    rows, scores, pipes = [], {}, {}
    for key, cls in DETECTORS.items():
        det = cls(seed=seed) if key != "zscore" else cls()
        pipe = Pipeline(det, inputs, smooth_window=smooth_window).fit(normal)
        s = pipe.score(test_f)
        s = np.where(np.isnan(s), np.nanmin(s), s)   # windows without a score never alarm
        a = s > pipe.threshold
        row = {"model": det.name,
               "precision": precision_score(y, a, zero_division=0),
               "recall": recall_score(y, a, zero_division=0),
               "f1": f1_score(y, a, zero_division=0),
               "average_precision": average_precision_score(y, s)}
        row.update(event_metrics(test_f, a, horizon_h, max_lead_h, ttf_per_unit, row_units))
        rows.append(row)
        scores[key], pipes[key] = s, pipe
    return pd.DataFrame(rows), test_f, scores, pipes, len(normal)


def plot_scores(test_f, scores, pipes, out: Path, machine: str = "M2"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = test_f["machine"] == machine
    d = test_f[m]
    fail_t = (d["t"] + d["ttf"]).drop_duplicates() / 1440
    fig, axes = plt.subplots(len(scores), 1, figsize=(10, 2.4 * len(scores)), sharex=True)
    for ax, (key, s) in zip(np.atleast_1d(axes), scores.items()):
        ax.plot(d["t"] / 1440, s[m.to_numpy()], lw=0.7, color="#33658a")
        ax.axhline(pipes[key].threshold, color="#c8553d", lw=1, ls="--", label="threshold")
        for f in fail_t:
            ax.axvline(f, color="#999999", lw=0.8)
        ax.set_ylabel("score")
        ax.set_title(pipes[key].detector.name, loc="left", fontsize=10)
        ax.set_yscale("log")
    np.atleast_1d(axes)[-1].set_xlabel(f"simulated days ({machine}, grey lines = failures)")
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"scores_{machine}.png", dpi=150)
    fig.savefig(out / f"scores_{machine}.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="data/train")
    ap.add_argument("--test", default="data/test")
    ap.add_argument("--out", default="results/detection")
    ap.add_argument("--horizon", type=float, default=72, help="hours before failure counted as positive")
    ap.add_argument("--max-lead", type=float, default=168, help="alarms earlier than this are false alarms")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=5, help="training seeds, results as mean and std")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = build(a.train), build(a.test)
    runs = []
    for r in range(a.repeats):
        res_r, test_f, sc_r, pp_r, n_normal = evaluate(train, test, a.horizon, a.max_lead, a.seed + r)
        runs.append(res_r.assign(seed=a.seed + r))
        if r == 0:
            res, scores, pipes = res_r, sc_r, pp_r
    allruns = pd.concat(runs, ignore_index=True)
    allruns.to_csv(out / "metrics_all_seeds.csv", index=False)
    summary = allruns.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary.to_csv(out / "metrics.csv")
    meta = {"train_rows": len(train), "normal_rows": n_normal, "test_rows": len(test_f),
            "horizon_h": a.horizon, "max_lead_h": a.max_lead,
            "thresholds": {k: p.threshold for k, p in pipes.items()}}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    for mach in sorted(test_f["machine"].unique()):
        plot_scores(test_f, scores, pipes, out, mach)
    pd.set_option("display.width", 250)
    cols = ["precision", "recall", "f1", "average_precision", "detection_rate", "lead_time_median_h",
            "false_alarms_per_1000h", "false_alarms_healthy_per_1000h", "health_at_first_alarm_median"]
    show = pd.DataFrame({c: summary[f"{c}_mean"].round(3).astype(str) + " ± " + summary[f"{c}_std"].round(3).astype(str)
                         for c in cols if f"{c}_mean" in summary})
    print(show.T.to_string())
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
