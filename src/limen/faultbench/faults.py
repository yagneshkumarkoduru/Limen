"""Electrode fault injector with three severity levels.

All faults start at a given onset sample and persist to the end of the
trial. Amplitudes are expressed relative to each channel's own clean scale
(standard deviation over the trial), so the same severity means the same
thing on 8-bit Myo counts, millivolts and microvolts.

Fault types (``FAULT_TYPES``):

- ``dropout``: electrode disconnect; the channel collapses to a low noise
  floor (1 percent of its clean scale).
- ``flatline``: amplifier stuck; the channel holds the value it had at onset.
- ``saturation``: gain error into the rails; ``clip(g * x, -R, R)`` with R the
  channel's clean 99th-percentile magnitude.
- ``motion``: motion-artifact bursts; smooth high-amplitude transients
  (Hann envelope with a 2-8 Hz oscillation) shared across a set of channels
  with per-channel weights, Poisson arrivals, first burst at onset.
- ``gain_drift``: contact-impedance drift; per-channel gain moves
  log-linearly from 1 to g_end (or 1 / g_end) over 2 s after onset.

Severity table (channel fraction, magnitude):

| type       | s1             | s2            | s3             |
|------------|----------------|---------------|----------------|
| dropout    | 12.5% ch       | 25% ch        | 50% ch         |
| flatline   | 12.5% ch       | 25% ch        | 50% ch         |
| saturation | 25% ch, g=2    | 50% ch, g=4   | 100% ch, g=10  |
| motion     | 50% ch, 3x, 0.5/s | 100% ch, 6x, 1/s | 100% ch, 12x, 2/s |
| gain_drift | 25% ch, x2     | 50% ch, x4    | 100% ch, x10   |

At least one channel is always affected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FAULT_TYPES = ("dropout", "flatline", "saturation", "motion", "gain_drift")
SEVERITIES = (1, 2, 3)

_CH_FRAC = {
    "dropout": {1: 0.125, 2: 0.25, 3: 0.5},
    "flatline": {1: 0.125, 2: 0.25, 3: 0.5},
    "saturation": {1: 0.25, 2: 0.5, 3: 1.0},
    "motion": {1: 0.5, 2: 1.0, 3: 1.0},
    "gain_drift": {1: 0.25, 2: 0.5, 3: 1.0},
}
_SAT_GAIN = {1: 2.0, 2: 4.0, 3: 10.0}
_MOTION_AMP = {1: 3.0, 2: 6.0, 3: 12.0}
_MOTION_RATE = {1: 0.5, 2: 1.0, 3: 2.0}
_DRIFT_GAIN = {1: 2.0, 2: 4.0, 3: 10.0}


@dataclass(frozen=True)
class ADC:
    """Optional ADC model applied after injection (e.g. 8-bit Myo counts)."""

    lo: float
    hi: float
    step: float


def n_affected(fault: str, severity: int, n_channels: int) -> int:
    return int(min(n_channels, max(1, round(_CH_FRAC[fault][severity] * n_channels))))


def inject(
    emg: NDArray,
    fault: str,
    severity: int,
    onset: int,
    fs: float,
    rng: np.random.Generator,
    adc: ADC | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Return (faulted copy of emg [T, C], affected-channel mask [C])."""
    if fault not in FAULT_TYPES:
        raise ValueError(f"unknown fault {fault!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"unknown severity {severity!r}")
    x = np.asarray(emg, dtype=np.float64).copy()
    T, C = x.shape
    onset = int(np.clip(onset, 0, T))
    k = n_affected(fault, severity, C)
    chans = np.sort(rng.choice(C, size=k, replace=False))
    mask = np.zeros(C, dtype=bool)
    mask[chans] = True
    scale = x.std(axis=0) + 1e-12
    n_post = T - onset
    if n_post <= 0:
        return x.astype(np.float32), mask

    if fault == "dropout":
        for c in chans:
            x[onset:, c] = rng.normal(0.0, 0.01 * scale[c], size=n_post)
    elif fault == "flatline":
        for c in chans:
            x[onset:, c] = x[onset, c]
    elif fault == "saturation":
        g = _SAT_GAIN[severity]
        for c in chans:
            rail = np.percentile(np.abs(x[:, c]), 99.0) + 1e-12
            x[onset:, c] = np.clip(g * x[onset:, c], -rail, rail)
    elif fault == "motion":
        amp = _MOTION_AMP[severity]
        rate = _MOTION_RATE[severity]
        weights = rng.uniform(0.5, 1.0, size=k)
        t = onset  # the first burst starts at onset
        while t < T:
            dur = int(round(rng.uniform(0.15, 0.40) * fs))
            dur = max(dur, 4)
            seg = np.arange(dur) / fs
            env = np.hanning(dur)
            f = rng.uniform(2.0, 8.0)
            wave = env * (1.0 + 0.5 * np.sin(2 * np.pi * f * seg + rng.uniform(0, 2 * np.pi)))
            sign = rng.choice([-1.0, 1.0])
            end = min(T, t + dur)
            for w, c in zip(weights, chans):
                x[t:end, c] += sign * w * amp * scale[c] * wave[: end - t]
            t = end + int(round(rng.exponential(1.0 / rate) * fs))
    elif fault == "gain_drift":
        g_end = _DRIFT_GAIN[severity]
        ramp = np.clip(np.arange(n_post) / (2.0 * fs), 0.0, 1.0)
        for c in chans:
            direction = rng.choice([-1.0, 1.0])
            x[onset:, c] *= np.exp(direction * np.log(g_end) * ramp)

    if adc is not None:
        x[onset:] = np.clip(np.round(x[onset:] / adc.step) * adc.step, adc.lo, adc.hi)
    return x.astype(np.float32), mask


def condition_list() -> list[tuple[str, int]]:
    """Clean plus every (fault, severity) pair, in a fixed order."""
    return [("clean", 0)] + [(f, s) for f in FAULT_TYPES for s in SEVERITIES]
