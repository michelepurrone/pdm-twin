"""Generation of sensor signals from the internal state of a machine.

Scalar signals (temperature, current) are produced every minute; vibration
is produced as short high-frequency snapshots, as in the IMS bearing
experiments, so that time- and frequency-domain features can be extracted.
"""
from __future__ import annotations

import numpy as np


def wear_severity(health: float) -> float:
    """Map health to a 0..1 severity that grows slowly at first, then faster.

    Many faults stay almost invisible in the signals for most of the life of
    a component and become evident only in the last part of it; a quadratic
    shape reproduces this behaviour.
    """
    return (1.0 - health) ** 2


class ThermalModel:
    """First-order thermal model: temperature moves towards a target value."""

    def __init__(self, ambient: float, tau: float):
        self.temp = ambient
        self.tau = tau

    def step(self, target: float, dt: float) -> float:
        self.temp += (target - self.temp) * (1.0 - np.exp(-dt / self.tau))
        return self.temp


class SignalGenerator:
    def __init__(self, sig_cfg: dict, machine_cfg: dict, sampling_cfg: dict,
                 rng: np.random.Generator, unit_cv: float = 0.0):
        self.c = sig_cfg
        self.unit_cv = unit_cv
        self.m = machine_cfg
        self.fs = sampling_cfg["vibration_fs"]
        self.n = sampling_cfg["vibration_samples"]
        self.rng = rng
        self.thermal = ThermalModel(sig_cfg["ambient_temp"], sig_cfg["thermal_tau"])
        self.new_unit()

    def new_unit(self) -> None:
        """A renewed component shows its wear with a slightly different strength."""
        if self.unit_cv > 0:
            s2 = np.log(1 + self.unit_cv ** 2)
            self.gain = float(self.rng.lognormal(-s2 / 2, np.sqrt(s2)))
        else:
            self.gain = 1.0

    def scalars(self, health: float, load: float, dt: float,
                temp_offset: float = 0.0) -> dict:
        """load: 0 when the machine is not processing, about 1 at nominal load."""
        c = self.c
        sev = wear_severity(health) * self.gain
        load = float(load)
        target = c["ambient_temp"] + load * c["load_temp_rise"] + load * c["wear_temp_rise"] * sev
        temp = self.thermal.step(target, dt) + temp_offset + self.rng.normal(0, c["temp_noise"])
        current = (c["idle_current"]
                   + load * (c["load_current"] - c["idle_current"]) * (1 + c["wear_current_gain"] * sev)
                   + self.rng.normal(0, c["current_noise"]))
        return {"temperature": float(temp), "current": float(current)}

    def vibration_snapshot(self, health: float, load: float,
                           spike_prob: float = 0.0) -> np.ndarray:
        """Return a vibration waveform of n samples at fs Hz.

        Both the running vibration and the defect impulses scale with the
        load of the part being processed.
        """
        c, m = self.c, self.m
        t = np.arange(self.n) / self.fs
        x = self.rng.normal(0, c["vib_noise"], self.n)
        load = float(load)
        if load <= 0:
            return x * 0.3

        f_r = m["shaft_hz"]
        phase = self.rng.uniform(0, 2 * np.pi, 2)
        x += load * c["vib_shaft_amp"] * np.sin(2 * np.pi * f_r * t + phase[0])
        x += 0.3 * load * c["vib_shaft_amp"] * np.sin(2 * np.pi * 2 * f_r * t + phase[1])

        # Localised defect: a train of impulses at the defect frequency, each
        # exciting a structural resonance that decays quickly (classic model
        # of a bearing fault, see Randall 2011).
        sev = wear_severity(health) * self.gain
        if sev > 0.005:
            x += self._impulse_train(t, m["fault_hz"], load * c["vib_fault_amp"] * sev)

        # Injected anomaly: random isolated shocks, unrelated to wear.
        if spike_prob > 0 and self.rng.random() < spike_prob:
            k = self.rng.integers(1, 4)
            x += self._impulse_train(t, None, 4 * c["vib_fault_amp"], n_random=k)
        return x

    def _impulse_train(self, t, freq, amp, n_random=0):
        fs, fres = self.fs, self.c["vib_resonance_hz"]
        dur = int(0.01 * fs)                      # 10 ms ring-down
        tau = np.arange(dur) / fs
        kernel = np.exp(-tau * 600.0) * np.sin(2 * np.pi * fres * tau)
        pulses = np.zeros_like(t)
        if freq is not None:
            period = fs / freq
            start = self.rng.uniform(0, period)
            idx = np.arange(start, len(t), period)
            idx = (idx + self.rng.normal(0, 0.01 * period, len(idx))).astype(int)  # slip
        else:
            idx = self.rng.integers(0, len(t), n_random)
        idx = idx[(idx >= 0) & (idx < len(t))]
        pulses[idx] = amp * self.rng.uniform(0.7, 1.3, len(idx))
        return np.convolve(pulses, kernel)[: len(t)]
