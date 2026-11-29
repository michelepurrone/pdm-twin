"""Build the model-ready dataset from the simulator outputs.

One row per vibration snapshot taken while the machine was processing a
part (10-minute windows). Each row contains:

* model inputs: the vibration features of the snapshot, plus the mean
  temperature and current measured while running in the same window;
* bookkeeping: machine, time, maintenance cycle, time since the last renewal;
* evaluation labels (never model inputs): health and time to failure.

Snapshots taken while a machine is idle are excluded: condition monitoring
compares measurements taken under the same operating condition. For the
same reason, only windows at thermal steady state are kept: after a stop
(a repair, or hours spent waiting for an upstream machine) the machine
restarts cold and needs about three thermal time constants to settle, so a
window is used only if the machine worked for at least `min_busy` of the
previous `steady_minutes`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES

INPUTS = [*FEATURE_NAMES, "temperature", "current"]
LABELS = ["health", "ttf"]


def _cycles(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add the maintenance cycle index and the time since the last renewal."""
    df = df.copy()
    df["cycle"] = -1
    df["since_renewal"] = np.nan
    ends = events[events["event"].isin(["corrective_end", "preventive_end"])]
    for mid, g in df.groupby("machine"):
        t_end = np.sort(ends.loc[ends["machine"] == mid, "t"].to_numpy())
        if len(t_end) == 0:                     # no maintenance yet on this machine
            continue
        idx = np.searchsorted(t_end, g["t"].to_numpy(), side="right")   # renewals before t
        df.loc[g.index, "cycle"] = idx                                    # 0 = before the first renewal
        last = np.where(idx > 0, t_end[np.maximum(idx - 1, 0)], np.nan)
        df.loc[g.index, "since_renewal"] = g["t"].to_numpy() - last
    return df


def build(run_dir: str | Path, window: int = 10, steady_minutes: int = 45,
          min_busy: float = 0.75) -> pd.DataFrame:
    run_dir = Path(run_dir)
    sc = pd.read_csv(run_dir / "scalars.csv")
    fe = pd.read_csv(run_dir / "features.csv")
    ev = pd.read_csv(run_dir / "events.csv")

    # share of the previous `steady_minutes` spent processing parts
    sc = sc.sort_values(["machine", "t"])
    sc["busy_frac"] = (sc["state"] == "busy").astype(float).groupby(sc["machine"]).transform(
        lambda x: x.rolling(steady_minutes, min_periods=steady_minutes).mean())
    steady = sc.loc[sc["busy_frac"] >= min_busy, ["machine", "t"]]

    # mean temperature and current while running, over the window that ends at the snapshot
    busy = sc[sc["state"] == "busy"].copy()
    busy["t_win"] = np.ceil(busy["t"] / window) * window
    agg = busy.groupby(["machine", "t_win"], as_index=False)[["temperature", "current"]].mean()

    fe = fe[fe["state"] == "busy"].drop(columns=["state"])
    fe = fe.merge(steady, on=["machine", "t"], how="inner")
    df = fe.merge(agg, left_on=["machine", "t"], right_on=["machine", "t_win"], how="inner")
    df = df.drop(columns=["t_win"]).sort_values(["machine", "t"]).reset_index(drop=True)
    df = _cycles(df, ev)
    return df[["machine", "t", "cycle", "since_renewal", *INPUTS, "anomaly_injected", *LABELS]]


def normal_mask(df: pd.DataFrame, hours: float = 48) -> pd.Series:
    """Samples considered healthy without looking at any label.

    In a plant, the only moment when a machine is known to be healthy is
    right after maintenance: the first `hours` after each renewal are used
    as normal operating data for training.
    """
    return (df["cycle"] > 0) & (df["since_renewal"] <= hours * 60)


def failure_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """Rows belonging to maintenance cycles that end with a failure (ttf known)."""
    known = df.groupby(["machine", "cycle"])["ttf"].transform(lambda s: s.notna().all())
    return df[known & (df["cycle"] > 0)]
