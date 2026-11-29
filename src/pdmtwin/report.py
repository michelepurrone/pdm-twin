"""Thesis figures for the comparison of maintenance policies.

Example:
    python -m pdmtwin.report --results results/policies --out results/figures

Every figure is saved as PDF (vector, for the thesis) and PNG (for slides).
Colours: a colour-blind-safe categorical palette, assigned in fixed order;
every series is also named in the legend and values are written on the bars.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e1"
LABELS = {"corrective": "Corrective", "preventive": "Preventive,\ncommon\ninterval",
          "preventive_pm": "Preventive,\nper\nmachine", "predictive": "Predictive",
          "prognostic": "Prescriptive,\nwithout\ntwin", "opportunistic": "Without twin +\nopportunistic\nrule",
          "prescriptive": "Prescriptive,\nwith Digital\nTwin"}
ORDER = ["corrective", "preventive", "preventive_pm", "predictive", "prognostic", "opportunistic", "prescriptive"]
WIDTH_IN = 6.3          # text width of the thesis template (A4, 3 + 2 cm margins)


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.dpi": 300,
        "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
    })


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def fig_costs(df: pd.DataFrame, out: Path):
    """Stacked bars: where the cost of each policy comes from (mean over replicas)."""
    parts = [("cost_lost_production", "Lost production"), ("cost_repairs", "Corrective repairs"),
             ("cost_preventive", "Planned interventions"), ("cost_scrap", "Scrapped parts")]
    pols = [p for p in ORDER if p in set(df["policy"])]
    g = df.groupby("policy")
    mean, std = g.mean(numeric_only=True).loc[pols], g.std(numeric_only=True).loc[pols]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.4))
    x = np.arange(len(pols))
    bottom = np.zeros(len(pols))
    for (col, lab), c in zip(parts, SERIES):
        v = mean[col].to_numpy() / 1000
        ax.bar(x, v, 0.56, bottom=bottom, color=c, label=lab, edgecolor="white", linewidth=1.5)
        bottom += v
    tot, sd = mean["total_cost"].to_numpy() / 1000, std["total_cost"].to_numpy() / 1000
    ax.errorbar(x, tot, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.9, capsize=3)
    for xi, t, s in zip(x, tot, sd):
        ax.text(xi, t + s + tot.max() * 0.02, f"{t:,.0f}k €", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [LABELS[p] for p in pols])
    ax.tick_params(axis="x", labelsize=6.8)
    ax.set_ylabel("Cost over 180 days [k€]")
    ax.set_ylim(0, (tot + sd).max() * 1.15)
    ax.legend(loc="upper right", ncols=2)
    save(fig, out, "policies_cost_breakdown")


def fig_actions(df: pd.DataFrame, out: Path):
    """Grouped bars: breakdowns and planned interventions per policy."""
    pols = [p for p in ORDER if p in set(df["policy"])]
    g = df.groupby("policy")
    mean, std = g.mean(numeric_only=True).loc[pols], g.std(numeric_only=True).loc[pols]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.9))
    x = np.arange(len(pols))
    w = 0.34
    for i, (col, lab) in enumerate([("failures", "Breakdowns"), ("preventive_actions", "Planned interventions")]):
        xs = x + (i - 0.5) * (w + 0.02)
        ax.bar(xs, mean[col], w, yerr=std[col], color=SERIES[i], label=lab,
               error_kw={"elinewidth": 0.9, "capsize": 2.5, "ecolor": INK})
        for xi, v, s in zip(xs, mean[col], std[col]):
            ax.text(xi, v + s + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [LABELS[p] for p in pols])
    ax.tick_params(axis="x", labelsize=6.8)
    ax.set_ylabel("Events in 180 days")
    ax.legend(loc="upper right")
    save(fig, out, "policies_events")


def fig_tuning(tun: pd.DataFrame, out: Path):
    """Total cost of time-based preventive maintenance against its interval."""
    s = tun.groupby("f")["total_cost"].agg(["mean", "std", "count"])
    ci = 1.96 * s["std"] / np.sqrt(s["count"])
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.7))
    ax.fill_between(s.index, (s["mean"] - ci) / 1000, (s["mean"] + ci) / 1000, color=SERIES[0], alpha=0.15,
                    linewidth=0, label="95% confidence interval")
    ax.plot(s.index, s["mean"] / 1000, color=SERIES[0], lw=2, marker="o", ms=4, label="Mean total cost")
    best = s["mean"].idxmin()
    ax.plot([best], [s.loc[best, "mean"] / 1000], "o", ms=9, mfc="none", mec=INK, mew=1.2)
    ax.annotate(f"optimum f = {best:.2f}", (best, s.loc[best, "mean"] / 1000), xytext=(28, -6),
                textcoords="offset points", ha="left", va="center", fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    ax.set_xlabel("Maintenance interval f (fraction of the mean life of each machine)")
    ax.set_ylabel("Cost over 180 days [k€]")
    ax.set_ylim(top=s["mean"].max() / 1000 * 1.12)
    ax.legend(loc="upper center")
    save(fig, out, "preventive_tuning")


def fig_decisions(dec: pd.DataFrame, out: Path):
    """What the Digital Twin decided, per machine."""
    d = dec[dec["policy"] == "prescriptive"].copy()
    if d.empty:
        return
    trig = d["trigger"].fillna("alarm").astype(str)
    d["kind"] = np.select(
        [(d["delay_h"] == 0) & trig.str.startswith("opportunity"), d["delay_h"] == 0,
         d["delay_h"] <= 24],
        ["Act now, during another stop", "Act now (alarm)", "Wait 6-24 h"], "Wait 48-96 h")
    kinds = ["Act now (alarm)", "Act now, during another stop", "Wait 6-24 h", "Wait 48-96 h"]
    machines = sorted(d["machine"].unique())
    share = (d.groupby("machine")["kind"].value_counts(normalize=True).unstack(fill_value=0)
             .reindex(index=machines, columns=kinds, fill_value=0))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.5))
    left = np.zeros(len(machines))
    for k, c in zip(kinds, SERIES):
        v = share[k].to_numpy() * 100
        ax.barh(machines, v, left=left, color=c, edgecolor="white", linewidth=1.5, label=k, height=0.6)
        for yi, (l, vv) in enumerate(zip(left, v)):
            if vv >= 6:
                ax.text(l + vv / 2, yi, f"{vv:.0f}%", ha="center", va="center", fontsize=8, color="white")
        left += v
    ax.set_xlabel(f"Share of Digital Twin decisions [%]  ({d['seed'].nunique()} replicas of 180 days)")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=2)
    save(fig, out, "twin_decisions")


def paired_tests(df: pd.DataFrame, out: Path, ref: str = "prescriptive") -> pd.DataFrame:
    """Saving of `ref` against every other policy, replica by replica (same seeds).

    Paired t-test on the per-replica differences of total cost, with a 95%
    confidence interval of the mean saving.
    """
    from scipy import stats
    piv = df.pivot(index="seed", columns="policy", values="total_cost")
    rows = []
    for p in [p for p in ORDER if p in piv and p != ref]:
        d = (piv[p] - piv[ref]).dropna()
        n = len(d)
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        rows.append({"against": p, "replicas": n, "mean_saving": d.mean(), "ci95_low": d.mean() - half,
                     "ci95_high": d.mean() + half, "saving_pct": 100 * d.mean() / piv[p].mean(),
                     "p_value": stats.ttest_rel(piv[p].loc[d.index], piv[ref].loc[d.index]).pvalue,
                     "replicas_where_ref_cheaper": int((d > 0).sum())})
    res = pd.DataFrame(rows)
    res.to_csv(out / "paired_tests.csv", index=False)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/policies")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args(argv)
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    df = pd.read_csv(res / "policies_done.csv")
    fig_costs(df, out)
    pt = paired_tests(df, out)
    pd.set_option("display.width", 200)
    print(pt.round(3).to_string(index=False))
    fig_actions(df, out)
    if (res / "preventive_tuning.csv").exists():
        fig_tuning(pd.read_csv(res / "preventive_tuning.csv"), out)
    if (res / "decisions_done.csv").exists():
        fig_decisions(pd.read_csv(res / "decisions_done.csv"), out)
    print("figures saved to", out)


if __name__ == "__main__":
    main()
