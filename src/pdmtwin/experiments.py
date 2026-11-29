"""Comparison of maintenance policies on the simulated line.

Steps (each saves its output, so they can be run separately):

    python -m pdmtwin.experiments fit       --train data/train
    python -m pdmtwin.experiments tune      --out results/final
    python -m pdmtwin.experiments compare   --out results/final --replicas 10 --first-seed 2001

The whole campaign of the thesis (final comparison and sensitivity analysis)
is run by  python -m pdmtwin.campaign.

Protocol
--------
* The detector (statistical baseline) and the prognostic model are trained
  on the training run (seed 101) only.
* Preventive maintenance is given its best possible setting: the interval,
  expressed as a fraction f of each machine's mean life, is chosen by
  simulation on separate tuning seeds (11-20), so that the comparison is made
  with the strongest version of the alternative.
* The policies are then run on the same replicas, with seeds never used while
  developing the methods (2001, 2002, ...), for the same horizon. Using the
  same seed for every policy (common random numbers) makes the comparison sharper.

Options for the sensitivity analysis
------------------------------------
--set KEY=VALUE     change a configuration value, e.g. --set costs.margin_per_part=27.5
--twin-error E      the Digital Twin believes in cycle and stop times wrong by up to ±E

Baselines tuned on the tuning seeds before the comparison
---------------------------------------------------------
tune        preventive, one interval fraction f common to all machines
tune-pm     preventive, one interval per machine (coordinate search from the common f)
tune-opp    no twin + opportunistic rule: the lead-time limit of the rule
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .line import CorrectivePolicy, PreventivePolicy, ProductionLine
from .prescriptive import (DigitalTwinPolicy, Models, OpportunisticPolicy, PredictivePolicy,
                           fit_models)
from .run import load_config

POLICIES = ["corrective", "preventive", "preventive_pm", "predictive", "prognostic", "opportunistic",
            "prescriptive"]
SCORED = ("predictive", "prognostic", "opportunistic", "prescriptive")      # need the trained models
# rough relative run time of one replica, used only to start the longest jobs first
WEIGHT = {"prescriptive": 10, "prognostic": 2, "opportunistic": 2, "predictive": 1.5,
          "preventive": 0.1, "preventive_pm": 0.1, "corrective": 0.1}
OPP_LEADS = [24, 72, 168, float("inf")]                                    # hours, for tune-opp


def parse_overrides(items: list[str] | None) -> dict:
    out = {}
    for it in items or []:
        key, _, val = it.partition("=")
        if not key or not _:
            raise SystemExit(f"--set expects KEY=VALUE, got {it!r}")
        out[key.strip()] = yaml.safe_load(val)
    return out


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    for key, val in overrides.items():
        node = cfg
        *path, last = key.split(".")
        for p in path:
            node = node[p]
        if last not in node:
            raise SystemExit(f"unknown configuration key {key!r}")
        node[last] = val
    return cfg


def make_policy(name: str, cfg: dict, models: Models | None, params: dict, seed: int,
                twin_error: float = 0.0):
    if name == "corrective":
        return CorrectivePolicy(), False
    if name == "preventive":
        return PreventivePolicy({m["id"]: params["f"] * m["mean_life"] for m in cfg["machines"]}), False
    if name == "preventive_pm":
        return PreventivePolicy({m["id"]: params["f_pm"][m["id"]] * m["mean_life"]
                                 for m in cfg["machines"]}), False
    if name == "opportunistic":
        return OpportunisticPolicy(models, seed=seed, opp_lead_h=params["opp_lead_h"]), True
    if name == "predictive":
        return PredictivePolicy(models), True
    if name == "prescriptive":
        return DigitalTwinPolicy(models, seed=seed, twin_error=twin_error), True
    if name == "prognostic":                      # ablation: no Digital Twin
        return DigitalTwinPolicy(models, seed=seed, use_twin=False), True
    raise ValueError(name)


def run_one(args) -> dict:
    name, seed, days, cfg_path, overrides, models_path, params, twin_error = args
    cfg = apply_overrides(load_config(cfg_path), overrides)
    models = Models.load(models_path) if name in SCORED else None
    policy, sensors = make_policy(name, cfg, models, params, seed, twin_error)
    t0 = time.time()
    kpi = ProductionLine(cfg, policy=policy, seed=seed, sensors=sensors).run(days * 1440)
    row = {"policy": name, "seed": seed, **{k: v for k, v in kpi.items() if not isinstance(v, dict)},
           **{f"failures_{m}": v for m, v in kpi["failures_by_machine"].items()},
           **{f"preventive_{m}": v for m, v in kpi["preventive_by_machine"].items()},
           "twin_error": twin_error if name == "prescriptive" else 0.0,
           "runtime_s": time.time() - t0}
    log = pd.DataFrame(getattr(policy, "log", [])).assign(policy=name, seed=seed)
    return {"row": row, "log": log}


# --------------------------------------------------------------------- steps
def cmd_fit(a):
    models = fit_models(a.train)
    models.save(a.models)
    print(f"saved {a.models}; alarm threshold {models.pipe.threshold:.3f}")


def _preventive_cost(args) -> float:
    """Total cost of a preventive policy with given intervals on one seed (for tuning)."""
    cfg_path, overrides, fractions, seed, days = args
    cfg = apply_overrides(load_config(cfg_path), overrides)
    pol = PreventivePolicy({m["id"]: fractions[m["id"]] * m["mean_life"] for m in cfg["machines"]})
    return ProductionLine(cfg, policy=pol, seed=seed, sensors=False).run(days * 1440)["total_cost"]


def _costs(a, candidates: list[dict], pool) -> np.ndarray:
    """Cost of every candidate on every tuning seed, shape (candidates, seeds)."""
    overrides = parse_overrides(a.set)
    jobs = [(a.config, overrides, c, s, a.days) for c in candidates for s in a.seeds]
    return np.array(pool.map(_preventive_cost, jobs)).reshape(len(candidates), len(a.seeds))


def _mean_costs(a, candidates: list[dict], pool) -> list[float]:
    return _costs(a, candidates, pool).mean(axis=1).tolist()


def cmd_tune(a):
    cfg = apply_overrides(load_config(a.config), parse_overrides(a.set))
    ids = [m["id"] for m in cfg["machines"]]
    fractions = np.round(np.arange(0.3, 1.01, 0.05), 2)
    with Pool(a.jobs) as pool:
        costs = _costs(a, [{i: f for i in ids} for f in fractions], pool)
    df = pd.DataFrame([{"f": f, "seed": s, "total_cost": c}
                       for f, row in zip(fractions, costs) for s, c in zip(a.seeds, row)])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "preventive_tuning.csv", index=False)
    summ = df.groupby("f")["total_cost"].mean()
    best = float(summ.idxmin())
    (out / "preventive_best.json").write_text(json.dumps({"f": best, "seeds": a.seeds}, indent=2))
    print(summ.round(0).to_string())
    print(f"best common interval: f = {best} of the mean life")


def cmd_tune_pm(a):
    """Coordinate search of one interval per machine, starting from the common optimum.

    For each machine in turn the interval is varied on a grid with the others
    fixed, and the best value is kept; a second, finer pass refines the result.
    All candidates are evaluated on the same tuning seeds (common random numbers).
    """
    out = Path(a.out)
    cfg = apply_overrides(load_config(a.config), parse_overrides(a.set))
    ids = [m["id"] for m in cfg["machines"]]
    f0 = json.loads((out / "preventive_best.json").read_text())["f"]
    cur = {i: f0 for i in ids}
    history = []
    grids = [np.round(np.arange(0.4, 0.91, 0.05), 3), np.array([-0.025, 0.025])]
    with Pool(a.jobs) as pool:
        best_cost = _mean_costs(a, [cur], pool)[0]
        history.append({"pass": 0, "machine": "-", **cur, "total_cost": best_cost})
        for k, grid in enumerate(grids, start=1):
            for i in ids:
                vals = grid if k == 1 else np.round(cur[i] + grid, 3)
                vals = [v for v in vals if 0.2 <= v <= 1.2 and abs(v - cur[i]) > 1e-9]   # current value known
                cands = [{**cur, i: float(v)} for v in vals]
                costs = _mean_costs(a, cands, pool)
                j = int(np.argmin(costs))
                if costs[j] < best_cost:
                    cur, best_cost = cands[j], costs[j]
                for c, v in zip(cands, costs):
                    history.append({"pass": k, "machine": i, **c, "total_cost": v})
                print(f"  pass {k}, {i}: f = {cur[i]:.3f}  mean cost {best_cost:,.0f}", flush=True)
    pd.DataFrame(history).to_csv(out / "preventive_pm_tuning.csv", index=False)
    (out / "preventive_pm_best.json").write_text(json.dumps(
        {"f_pm": cur, "start_f": f0, "mean_cost": best_cost, "seeds": a.seeds}, indent=2))
    print(f"best per-machine intervals: {cur}")


def cmd_tune_opp(a):
    """Lead-time limit of the opportunistic rule, chosen on the tuning seeds."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = parse_overrides(a.set)
    seeds = a.seeds[:3]                      # policies with sensors are slower: 3 seeds
    jobs = [("opportunistic", s, a.days, a.config, overrides, a.models, {"opp_lead_h": L}, 0.0)
            for L in OPP_LEADS for s in seeds]
    with Pool(min(a.jobs, len(jobs))) as pool:
        res = pool.map(run_one, jobs)
    df = pd.DataFrame([{"opp_lead_h": j[6]["opp_lead_h"], "seed": j[1], "total_cost": r["row"]["total_cost"]}
                       for j, r in zip(jobs, res)])
    summ = df.groupby("opp_lead_h")["total_cost"].mean()
    best = float(summ.idxmin())
    df.to_csv(out / "opportunistic_tuning.csv", index=False)
    (out / "opportunistic_best.json").write_text(json.dumps(
        {"opp_lead_h": best if np.isfinite(best) else "inf", "seeds": seeds}, indent=2))
    print(summ.round(0).to_string())
    print(f"best lead-time limit of the opportunistic rule: {best} h")


def load_params(out: Path, policies) -> dict:
    params = {}
    if "preventive" in policies:
        params["f"] = json.loads((out / "preventive_best.json").read_text())["f"]
    if "preventive_pm" in policies:
        params["f_pm"] = json.loads((out / "preventive_pm_best.json").read_text())["f_pm"]
    if "opportunistic" in policies:
        v = json.loads((out / "opportunistic_best.json").read_text())["opp_lead_h"]
        params["opp_lead_h"] = float(v)
    return params


def _done(out: Path) -> pd.DataFrame:
    p = out / "policies_done.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["policy", "seed"])


def cmd_compare(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = parse_overrides(a.set)
    params = load_params(out, a.policies)
    seeds = [a.first_seed + i for i in range(a.replicas)]
    meta_path = out / "scenario.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"overrides": overrides, "twin_error": a.twin_error, "days": a.days, "seeds": seeds})
    meta.setdefault("params", {}).update(params)
    if "f" in params:
        meta["preventive_f"] = params["f"]
    meta_path.write_text(json.dumps(meta, indent=2, default=str))

    # resume: skip the (policy, seed) pairs already saved by an earlier, interrupted run
    df = _done(out)
    done = set(zip(df["policy"], df["seed"].astype(int)))
    logs_path = out / "decisions_done.csv"
    logs = pd.read_csv(logs_path) if logs_path.exists() else pd.DataFrame()
    jobs = [(p, s, a.days, a.config, overrides, a.models, params, a.twin_error)
            for s in seeds for p in a.policies if (p, s) not in done]
    jobs.sort(key=lambda j: -WEIGHT.get(j[0], 1))
    if done:
        print(f"{len(done)} runs already saved in {out}, {len(jobs)} to go", flush=True)
    if jobs:
        with Pool(min(a.jobs, len(jobs))) as pool:
            for res in pool.imap_unordered(run_one, jobs):
                r = res["row"]
                df = pd.concat([df, pd.DataFrame([r])], ignore_index=True)
                logs = pd.concat([logs, res["log"]], ignore_index=True)
                df.to_csv(out / "policies_done.csv", index=False)     # saved after every run
                logs.to_csv(logs_path, index=False)
                print(f"{r['policy']:12s} seed {r['seed']}: cost {r['total_cost']:>10,.0f}  "
                      f"failures {r['failures']:3d}  planned {r['preventive_actions']:3d}  "
                      f"({r['runtime_s'] / 60:.1f} min)", flush=True)
    df = df.drop_duplicates(["policy", "seed"], keep="last").sort_values(["policy", "seed"])
    df.to_csv(out / "policies_done.csv", index=False)
    summarize(df, out)


def summarize(df: pd.DataFrame, out: Path):
    pols = [p for p in POLICIES if p in set(df["policy"])]
    cols = ["total_cost", "cost_lost_production", "cost_repairs", "cost_preventive", "failures",
            "preventive_actions", "throughput", "downtime_corrective_h", "downtime_preventive_h",
            "health_at_preventive_mean"]
    summ = df.groupby("policy")[cols].agg(["mean", "std"]).reindex(pols)
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ.to_csv(out / "policies_summary.csv")

    def fmt(v, c):
        return "{:,.2f}".format(v) if c.startswith("health") else "{:,.0f}".format(v)
    show = pd.DataFrame({c: summ[f"{c}_mean"].map(lambda v: fmt(v, c)) + " ± " +
                         summ[f"{c}_std"].map(lambda v: fmt(v, c)) for c in cols})
    pd.set_option("display.width", 250)
    print(show.T.to_string())


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fit", "tune", "tune-pm", "tune-opp", "compare"])
    ap.add_argument("--config", default="config/line.yaml")
    ap.add_argument("--train", default="data/train")
    ap.add_argument("--models", default="models/baseline.pkl")
    ap.add_argument("--out", default="results/final")
    ap.add_argument("--days", type=float, default=180)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(11, 21)), help="tuning seeds")
    ap.add_argument("--replicas", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=2001)
    ap.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="configuration override")
    ap.add_argument("--twin-error", type=float, default=0.0)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    {"fit": cmd_fit, "tune": cmd_tune, "tune-pm": cmd_tune_pm, "tune-opp": cmd_tune_opp,
     "compare": cmd_compare}[a.step](a)


if __name__ == "__main__":
    main()
