"""Summary of the sensitivity analysis.

For every scenario, the saving of the prescriptive policy (with Digital Twin)
against the other policies is computed replica by replica (same seeds) and
reported with a 95% confidence interval and the p-value of a paired t-test.

Scenarios that only re-run the prescriptive policy (model mismatch of the
twin) are compared with the other policies of the base scenario, which ran
on the same seeds with the same costs.

Example:
    python -m pdmtwin.sensitivity --base results/final --scenarios results/sensitivity
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

AGAINST = ["preventive_pm", "preventive", "opportunistic", "prognostic", "predictive", "corrective"]


def load(dir_: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(dir_ / "policies_done.csv")
    meta = json.loads((dir_ / "scenario.json").read_text()) if (dir_ / "scenario.json").exists() else {}
    return df, meta


def label(name: str, meta: dict) -> str:
    if name == "base":
        return "Base case"
    ov = meta.get("overrides") or {}
    if "costs.margin_per_part" in ov:
        return f"Margin per part {ov['costs.margin_per_part']:g} €"
    if meta.get("twin_error"):
        return f"Twin model error ±{100 * meta['twin_error']:.0f}%"
    return name


def paired(df: pd.DataFrame, ref: str = "prescriptive") -> list[dict]:
    piv = df.pivot_table(index="seed", columns="policy", values="total_cost")
    rows = []
    for p in [p for p in AGAINST if p in piv and ref in piv]:
        both = piv[[p, ref]].dropna()
        d = both[p] - both[ref]
        n = len(d)
        if n < 2:
            continue
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        base = both[p].mean()
        rows.append({"against": p, "replicas": n,
                     "cost_ref_mean": both[ref].mean(), "cost_against_mean": base,
                     "saving_eur": d.mean(), "ci95_low_eur": d.mean() - half, "ci95_high_eur": d.mean() + half,
                     "saving_pct": 100 * d.mean() / base,
                     "ci95_low_pct": 100 * (d.mean() - half) / base,
                     "ci95_high_pct": 100 * (d.mean() + half) / base,
                     "p_value": stats.ttest_rel(both[p], both[ref]).pvalue,
                     "replicas_ref_cheaper": int((d > 0).sum())})
    return rows


def collect(base_dir: Path, scen_root: Path) -> pd.DataFrame:
    base, base_meta = load(base_dir)
    out = [dict(r, scenario="base", label=label("base", base_meta),
                preventive_f=base_meta.get("preventive_f")) for r in paired(base)]
    order = ["margin_low", "margin_high", "twin_error_20", "twin_error_40"]   # order of the thesis
    rank = lambda p: (order.index(p.name) if p.name in order else len(order), p.name)
    for d in sorted((p for p in scen_root.iterdir() if (p / "policies_done.csv").exists()), key=rank):
        df, meta = load(d)
        if set(df["policy"]) == {"prescriptive"}:
            if meta.get("overrides"):
                raise SystemExit(f"{d}: cannot pair a cost scenario with the base case")
            df = pd.concat([base[base["policy"] != "prescriptive"], df], ignore_index=True)
            meta = {**meta, "preventive_f": base_meta.get("preventive_f")}
        out += [dict(r, scenario=d.name, label=label(d.name, meta), preventive_f=meta.get("preventive_f"))
                for r in paired(df)]
    return pd.DataFrame(out)


def figure(res: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .report import MUTED, SERIES, WIDTH_IN, style

    style()
    comps = [(p, n) for p, n in [("preventive_pm", "vs preventive, per machine"),
                                 ("prognostic", "vs prescriptive without twin"),
                                 ("opportunistic", "vs without twin + opportunistic rule")]
             if p in set(res["against"])]
    if "preventive_pm" not in set(res["against"]):
        comps.insert(0, ("preventive", "vs preventive, common interval"))
    labels = list(dict.fromkeys(res["label"]))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 0.7 * len(labels) + 1.2))
    y = np.arange(len(labels))
    for i, ((p, name), c) in enumerate(zip(comps, SERIES)):
        r = res[res["against"] == p].set_index("label").reindex(labels)
        yy = y + (i - (len(comps) - 1) / 2) * 0.24
        ax.errorbar(r["saving_pct"], yy,
                    xerr=[r["saving_pct"] - r["ci95_low_pct"], r["ci95_high_pct"] - r["saving_pct"]],
                    fmt="o", ms=6, color=c, ecolor=c, elinewidth=1.4, capsize=3, label=name)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Cost saving of the prescriptive policy with Digital Twin [%]  (mean and 95% CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=min(3, len(comps)), fontsize=7.5)
    fig.savefig(out / "sensitivity_savings.pdf")
    fig.savefig(out / "sensitivity_savings.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="results/final")
    ap.add_argument("--scenarios", default="results/sensitivity")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args(argv)
    res = collect(Path(a.base), Path(a.scenarios))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(Path(a.scenarios) / "sensitivity_summary.csv", index=False)
    figure(res, out)
    pd.set_option("display.width", 250)
    cols = ["label", "against", "replicas", "saving_pct", "ci95_low_pct", "ci95_high_pct", "p_value",
            "replicas_ref_cheaper", "preventive_f"]
    print(res[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
