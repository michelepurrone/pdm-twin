"""Run every experiment of the thesis with one command.

    python -m pdmtwin.campaign --jobs 4

Steps, in order (each one is skipped if its results already exist, so the
command can be stopped and restarted at any time without losing work):

1. fit            detector and prognostic model, trained on data/train
2. final          the seven policies on 10 new replicas (seeds 2001-2010),
                  never used while developing the methods; the baselines with
                  parameters (preventive, opportunistic rule) are tuned first on
                  separate tuning seeds (11-20)
3. margin_low     sensitivity: margin per part halved (27.5 €), 5 replicas
4. margin_high    sensitivity: margin per part doubled (110 €), 5 replicas
5. twin_error_20  sensitivity: Digital Twin with cycle and stop times wrong by up to ±20%
6. twin_error_40  sensitivity: as above, up to ±40%
7. figures and summary tables

Requires data/train (python -m pdmtwin.run --days 120 --seed 101 --out data/train).
Expect a few hours in total: the prescriptive policy takes 10-15 minutes per
replica on one core, and the replicas run in parallel on `--jobs` cores.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

from . import experiments, report, sensitivity

MARGIN = 55.0


def scenarios(n_final: int, n_sens: int):
    return [
        {"name": "final", "dir": "final", "policies": experiments.POLICIES, "replicas": n_final,
         "set": [], "twin_error": 0.0, "tune": True},
        {"name": "margin_low", "dir": "sensitivity/margin_low", "policies": experiments.POLICIES,
         "replicas": n_sens, "set": [f"costs.margin_per_part={MARGIN / 2}"], "twin_error": 0.0, "tune": True},
        {"name": "margin_high", "dir": "sensitivity/margin_high", "policies": experiments.POLICIES,
         "replicas": n_sens, "set": [f"costs.margin_per_part={MARGIN * 2}"], "twin_error": 0.0, "tune": True},
        {"name": "twin_error_20", "dir": "sensitivity/twin_error_20", "policies": ["prescriptive"],
         "replicas": n_final, "set": [], "twin_error": 0.2, "tune": False},
        {"name": "twin_error_40", "dir": "sensitivity/twin_error_40", "policies": ["prescriptive"],
         "replicas": n_final, "set": [], "twin_error": 0.4, "tune": False},
    ]


def complete(out: Path, policies, seeds) -> bool:
    p = out / "policies_done.csv"
    if not p.exists():
        return False
    done = set(zip(*pd.read_csv(p)[["policy", "seed"]].to_numpy().T))
    return all((pol, s) in done for pol in policies for s in seeds)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--results", default="results")
    ap.add_argument("--config", default="config/line.yaml")
    ap.add_argument("--train", default="data/train")
    ap.add_argument("--models", default="models/baseline.pkl")
    ap.add_argument("--days", type=float, default=180)
    ap.add_argument("--replicas", type=int, default=10, help="replicas of the final comparison")
    ap.add_argument("--replicas-sens", type=int, default=5, help="replicas of the cost scenarios")
    ap.add_argument("--tune-seeds", type=int, nargs="+", default=list(range(11, 21)))
    ap.add_argument("--only", nargs="+", help="run only these scenarios (final, margin_low, ...)")
    a = ap.parse_args(argv)

    root = Path(a.results)
    t_start = time.time()
    print(f"campaign: {a.jobs} parallel jobs, results in {root}", flush=True)

    if not Path(a.models).exists():
        print("\n=== fit: detector and prognostic model", flush=True)
        experiments.cmd_fit(experiments.build_parser().parse_args(
            ["fit", "--train", a.train, "--models", a.models]))

    for sc in scenarios(a.replicas, a.replicas_sens):
        if a.only and sc["name"] not in a.only:
            continue
        out = root / sc["dir"]
        seeds = [2001 + i for i in range(sc["replicas"])]
        if complete(out, sc["policies"], seeds):
            print(f"\n=== {sc['name']}: already complete, skipped", flush=True)
            continue
        common = ["--config", a.config, "--models", a.models, "--out", str(out), "--days", str(a.days)]
        for s in sc["set"]:
            common += ["--set", s]
        tune_args = [*common, "--seeds", *map(str, a.tune_seeds), "--jobs", str(a.jobs)]
        if sc["tune"] and not (out / "preventive_best.json").exists():
            print(f"\n=== {sc['name']}: tuning preventive maintenance (common interval)", flush=True)
            experiments.cmd_tune(experiments.build_parser().parse_args(["tune", *tune_args]))
        if sc["tune"] and not (out / "preventive_pm_best.json").exists():
            print(f"\n=== {sc['name']}: tuning preventive maintenance (one interval per machine)", flush=True)
            experiments.cmd_tune_pm(experiments.build_parser().parse_args(["tune-pm", *tune_args]))
        if sc["tune"] and not (out / "opportunistic_best.json").exists():
            print(f"\n=== {sc['name']}: tuning the opportunistic rule", flush=True)
            experiments.cmd_tune_opp(experiments.build_parser().parse_args(["tune-opp", *tune_args]))
        print(f"\n=== {sc['name']}: comparing {', '.join(sc['policies'])} on {len(seeds)} replicas", flush=True)
        experiments.cmd_compare(experiments.build_parser().parse_args(
            ["compare", *common, "--replicas", str(sc["replicas"]), "--first-seed", "2001",
             "--policies", *sc["policies"], "--jobs", str(a.jobs), "--twin-error", str(sc["twin_error"])]))
        print(f"    elapsed so far: {(time.time() - t_start) / 3600:.1f} h", flush=True)

    print("\n=== figures and tables", flush=True)
    if (root / "final" / "policies_done.csv").exists():
        report.main(["--results", str(root / "final"), "--out", str(root / "figures")])
    if (root / "sensitivity").exists():
        sensitivity.main(["--base", str(root / "final"), "--scenarios", str(root / "sensitivity"),
                          "--out", str(root / "figures")])
    print(f"\ncampaign finished in {(time.time() - t_start) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
