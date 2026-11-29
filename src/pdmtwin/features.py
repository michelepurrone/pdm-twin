"""Feature extraction from vibration snapshots.

Time domain: RMS, peak, crest factor, kurtosis.
Frequency domain: energy in three bands, computed with the FFT.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

BANDS = {"band_low": (0, 200), "band_mid": (200, 1000), "band_high": (1000, None)}
FEATURE_NAMES = ["rms", "peak", "crest", "kurtosis", *BANDS]


def extract_features(x: np.ndarray, fs: float) -> dict:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    feats = {
        "rms": rms,
        "peak": peak,
        "crest": peak / rms if rms > 0 else 0.0,
        # Pearson definition: 3 for a Gaussian signal, higher for impulsive ones.
        "kurtosis": float(kurtosis(x, fisher=False)),
    }
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    total = spec.sum() or 1.0
    for name, (lo, hi) in BANDS.items():
        hi = fs / 2 if hi is None else hi
        feats[name] = float(spec[(freqs >= lo) & (freqs < hi)].sum() / total)
    return feats
