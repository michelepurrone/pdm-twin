"""Anomaly detection models.

All detectors share the same interface:

    det.fit(X_normal)     learn the normal behaviour from healthy data only
    det.score(X)          anomaly score, higher = more anomalous

Inputs are first standardised per machine with the statistics of its own
normal data, so that one detector can serve machines with different
nominal levels. Raw scores are then smoothed over time (rolling median)
and compared with a threshold calibrated on held-out normal data, so no
failure label is ever used to train or tune a model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor


class MachineScaler:
    """Per-machine standardisation fitted on normal data."""

    def fit(self, df: pd.DataFrame, cols: list[str]) -> "MachineScaler":
        self.cols = cols
        g = df.groupby("machine")[cols]
        self.mean = g.mean()
        self.std = g.std().replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        m = self.mean.loc[df["machine"]].to_numpy()
        s = self.std.loc[df["machine"]].to_numpy()
        return (df[self.cols].to_numpy() - m) / s


# --------------------------------------------------------------------- detectors
class ZScoreDetector:
    """Statistical baseline: the largest absolute z-score among the inputs.

    Equivalent to setting an independent control limit on every signal, as
    a maintenance engineer would do with fixed alarm thresholds.
    """
    name = "Statistical baseline"

    def fit(self, X: np.ndarray) -> "ZScoreDetector":
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.abs(X).max(axis=1)


class IForestDetector:
    name = "Isolation Forest"

    def __init__(self, n_estimators: int = 200, seed: int = 0):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed)

    def fit(self, X: np.ndarray) -> "IForestDetector":
        self.model.fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)        # higher = more anomalous


class AutoencoderDetector:
    """Dense autoencoder: score = reconstruction error.

    The network compresses the inputs through a 3-unit bottleneck and is
    trained to reproduce normal data; patterns it has never seen, such as
    those of a degraded machine, are reconstructed poorly.
    """
    name = "Autoencoder"

    def __init__(self, hidden=(16, 3, 16), seed: int = 0):
        self.model = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh",
                                  alpha=1e-4, learning_rate_init=1e-3, max_iter=500,
                                  early_stopping=True, validation_fraction=0.15,
                                  n_iter_no_change=20, random_state=seed)

    def fit(self, X: np.ndarray) -> "AutoencoderDetector":
        self.model.fit(X, X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.mean((self.model.predict(X) - X) ** 2, axis=1)


DETECTORS = {"zscore": ZScoreDetector, "iforest": IForestDetector, "autoencoder": AutoencoderDetector}


# --------------------------------------------------------------------- scoring pipeline
def smooth(df: pd.DataFrame, raw: np.ndarray, window: int = 6) -> np.ndarray:
    """Rolling median of the score within each machine and maintenance cycle.

    window = 6 snapshots of running time (about one hour): a single noisy
    snapshot cannot raise an alarm on its own. The score is defined only once
    the window is full (NaN before): right after a maintenance the machine is
    still warming up, and a partial window would let one cold snapshot raise
    an alarm on a new unit.
    """
    s = pd.Series(raw, index=df.index)
    keys = [df["machine"], df["cycle"]]
    return s.groupby(keys).transform(lambda x: x.rolling(window, min_periods=window).median()).to_numpy()


class Pipeline:
    def __init__(self, detector, inputs: list[str], smooth_window: int = 6, quantile: float = 0.995):
        self.detector = detector
        self.inputs = inputs
        self.smooth_window = smooth_window
        self.quantile = quantile

    def fit(self, normal: pd.DataFrame, val_frac: float = 0.25) -> "Pipeline":
        """Train on the first part of the normal data, calibrate the threshold on the rest."""
        normal = normal.sort_values("t")
        cut = normal["t"].quantile(1 - val_frac)
        train, val = normal[normal["t"] <= cut], normal[normal["t"] > cut]
        self.scaler = MachineScaler().fit(train, self.inputs)
        self.detector.fit(self.scaler.transform(train))
        val_score = self.score(val)
        self.threshold = float(np.nanquantile(val_score, self.quantile))
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.detector.score(self.scaler.transform(df))
        return smooth(df, raw, self.smooth_window)

    def alarms(self, df: pd.DataFrame) -> np.ndarray:
        s = self.score(df)
        return np.nan_to_num(s, nan=-np.inf) > self.threshold
