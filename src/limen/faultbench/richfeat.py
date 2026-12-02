"""Multi-scale causal per-channel features for the calibration-curve encoder.

Every decision window (``window_s`` long, every ``stride_s``) gets per-channel
features at two causal scales that END at the same sample:

- the decision window itself (250 ms in the FaultBench protocol), and
- a context window of ``context_s`` (1 s) ending at the same sample, so the
  decision uses the last second of signal and nothing after it. Near the
  start of a trial, where less than ``context_s`` of history exists, the
  context scale is computed on the history that exists (causal).

Per channel and scale (``N_RICH`` = 14 features):

    0-5   the FaultBench features (log RMS, log waveform length, zero-crossing
          rate, slope-sign-change rate, Hjorth mobility, Hjorth complexity),
          so index 0 of the decision scale is still log RMS of the decision
          window (the FaultBench methods read it)
    6-9   log fraction of power in four bands of the Hann-windowed spectrum,
          as fractions of the Nyquist band: [0, 0.1), [0.1, 0.2), [0.2, 0.4),
          [0.4, 1.0]
    10-13 AR(4) coefficients (Yule-Walker, Levinson-Durbin)

Feature layout of a window: ``[C, 2 * N_RICH]``, decision scale first.
Indices 0, 1, 14, 15 are log-amplitude features (shift additively under a
channel gain change); every other feature is gain invariant.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .features import N_FEAT, compute_window_stats, window_ends, window_view

N_RICH = 14
N_SCALES = 2
GAIN_IDX = (0, 1, N_RICH, N_RICH + 1)
BANDS = ((0.0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.0001))
AR_ORDER = 4
EPS = 1e-8


def _levinson(r: NDArray, order: int) -> NDArray:
    """r: [..., order+1] autocorrelation -> AR coefficients [..., order]."""
    shape = r.shape[:-1]
    r = r.reshape(-1, r.shape[-1])
    n = r.shape[0]
    a = np.zeros((n, order))
    err = r[:, 0].copy() + EPS
    for i in range(order):
        acc = r[:, i + 1] - np.einsum("nj,nj->n", a[:, :i], r[:, i:0:-1]) if i > 0 else r[:, 1].copy()
        k = acc / err
        k = np.clip(k, -0.999, 0.999)
        a_new = a.copy()
        a_new[:, i] = k
        if i > 0:
            a_new[:, :i] = a[:, :i] - k[:, None] * a[:, i - 1 :: -1][:, :i]
        a = a_new
        err = err * (1.0 - k * k) + EPS
    return a.reshape(*shape, order)


def scale_features(w: NDArray, fs: float) -> NDArray[np.float32]:
    """w: [W, L, C] raw windows -> [W, C, N_RICH]."""
    base, _, _ = compute_window_stats(w, fs)  # [W, C, 6]
    x = np.asarray(w, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    W, L, C = x.shape
    spec = np.abs(np.fft.rfft(x * np.hanning(L)[None, :, None], axis=1)) ** 2  # [W, Lf, C]
    freqs = np.linspace(0.0, 1.0, spec.shape[1])
    tot = spec.sum(axis=1) + EPS
    bands = []
    for lo, hi in BANDS:
        sel = (freqs >= lo) & (freqs < hi)
        bands.append(np.log(spec[:, sel, :].sum(axis=1) / tot + 1e-6))
    band = np.stack(bands, axis=-1)  # [W, C, 4]
    r = np.stack([np.mean(x[:, : L - lag, :] * x[:, lag:, :], axis=1) for lag in range(AR_ORDER + 1)], axis=-1)
    ar = _levinson(r, AR_ORDER)  # [W, C, 4]
    out = np.concatenate([base.astype(np.float64), band, ar], axis=-1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def trial_rich_windows(emg: NDArray, labels: NDArray, fs: float, window_s: float, stride_s: float,
                       context_s: float = 1.0, chunk: int = 128):
    """One trial -> (feat [W, C, 2*N_RICH], label [W], end_sample [W])."""
    win = int(round(window_s * fs))
    stride = int(round(stride_s * fs))
    ctx = int(round(context_s * fs))
    ends = window_ends(emg.shape[0], win, stride)
    C = emg.shape[1]
    if ends.size == 0:
        return np.zeros((0, C, N_SCALES * N_RICH), np.float32), np.zeros(0, np.int16), ends
    short = window_view(emg, win, stride)
    full = ends >= ctx  # windows with a full context of history
    feats = []
    for i in range(0, ends.size, chunk):
        feats.append(scale_features(short[i : i + chunk], fs))
    a = np.concatenate(feats)
    b = np.empty_like(a)
    if full.any():
        first = int(np.argmax(full))
        long_ = window_view(emg[ends[first] - ctx :], ctx, stride)[: ends.size - first]
        b[first:] = np.concatenate([scale_features(long_[i : i + chunk], fs) for i in range(0, len(long_), chunk)])
    for j in np.flatnonzero(~full):  # start of the trial: context is the history that exists
        b[j] = scale_features(emg[None, : ends[j]], fs)[0]
    feat = np.concatenate([a, b], axis=-1)
    lab = labels[ends - 1].astype(np.int16)
    return feat, lab, ends


assert N_FEAT == 6
