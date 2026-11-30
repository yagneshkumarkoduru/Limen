"""Windowing, classifier features and label-free signal-quality statistics.

Classifier features, per channel (F = 6):
    log RMS, log waveform length, zero-crossing rate, slope-sign-change rate,
    Hjorth mobility, Hjorth complexity.
ZC and SSC use a dead band proportional to the window RMS, and the Hjorth
terms are ratios, so four of the six features are invariant to channel gain;
the two log-amplitude features shift additively under a gain change, which
lets the classifier be trained with exact gain augmentation in feature space.

Quality statistics, per channel (Q = 4), computed on the raw window:
    q_ext   excess fraction of samples sitting at the window max or min
            (clipping / railing piles samples onto the extremes)
    q_stuck fraction of exactly repeated consecutive samples (flatline)
    q_lf    power fraction surviving a 50 ms moving average (motion artifact)
    q_dc    log(|mean| / RMS), large for a stuck DC level
and one window-level statistic, the implied common-mode coupling across
channels (Limen's motion-burst detector).
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

N_FEAT = 6
N_QUAL = 4
EPS = 1e-8


def window_view(x: NDArray, win: int, stride: int) -> NDArray:
    """[T, C] -> [W, win, C] (copy-free view)."""
    if x.shape[0] < win:
        return np.zeros((0, win, x.shape[1]), dtype=x.dtype)
    v = sliding_window_view(x, win, axis=0)[::stride]  # [W, C, win]
    return np.swapaxes(v, 1, 2)


def window_ends(n_samples: int, win: int, stride: int) -> NDArray[np.int64]:
    n = 0 if n_samples < win else 1 + (n_samples - win) // stride
    return np.arange(n, dtype=np.int64) * stride + win


def compute_window_stats(w: NDArray, fs: float) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """w: [W, L, C] raw windows -> (feat [W, C, F], qual [W, C, Q], wq [W, 1])."""
    w = np.asarray(w, dtype=np.float64)
    W, L, C = w.shape
    mean = w.mean(axis=1, keepdims=True)
    d = w - mean
    var = np.mean(d * d, axis=1)  # [W, C]
    rms = np.sqrt(var)
    dx = np.diff(w, axis=1)
    wl = np.mean(np.abs(dx), axis=1)
    thr = 0.05 * rms[:, None, :]
    # zero crossings with dead band
    s0, s1 = d[:, :-1, :], d[:, 1:, :]
    zc = np.mean(((s0 * s1) < 0) & (np.abs(s1 - s0) >= thr), axis=1)
    # slope sign changes with dead band
    a, b = dx[:, :-1, :], dx[:, 1:, :]
    ssc = np.mean(((a * b) < 0) & ((np.abs(a) >= thr) | (np.abs(b) >= thr)), axis=1)
    var_dx = np.var(dx, axis=1)
    ddx = np.diff(dx, axis=1)
    var_ddx = np.var(ddx, axis=1)
    mob = np.sqrt(var_dx / (var + EPS))
    mob_dx = np.sqrt(var_ddx / (var_dx + EPS))
    comp = mob_dx / (mob + EPS)
    feat = np.stack([np.log(rms + EPS), np.log(wl + EPS), zc, ssc, mob, comp], axis=-1)

    wmax = w.max(axis=1, keepdims=True)
    wmin = w.min(axis=1, keepdims=True)
    n_ext = np.sum(w == wmax, axis=1) + np.sum(w == wmin, axis=1)
    q_ext = np.clip((n_ext - 2.0) / L, 0.0, 1.0)
    q_stuck = np.mean(dx == 0.0, axis=1)
    k = max(2, int(round(fs / 20.0)))
    if k < L:
        cs = np.cumsum(d, axis=1)
        sm = (cs[:, k:, :] - cs[:, :-k, :]) / k
        sm = sm - sm.mean(axis=1, keepdims=True)
        q_lf = np.mean(sm * sm, axis=1) / (var + EPS)
    else:
        q_lf = np.ones((W, C))
    q_dc = np.log(np.abs(mean[:, 0, :]) + EPS) - np.log(rms + EPS)
    qual = np.stack([q_ext, q_stuck, np.clip(q_lf, 0.0, 1.0), np.clip(q_dc, -10.0, 15.0)], axis=-1)

    # implied common-mode coupling (Limen SignalQualityGate)
    lone = var.mean(axis=1) / max(C, 1) + 1e-12
    shared = d.mean(axis=2)
    ratio = np.mean(shared * shared, axis=1) / lone
    rho = (ratio - 1.0) / max(1, C - 1)
    wq = rho[:, None]
    return feat.astype(np.float32), qual.astype(np.float32), wq.astype(np.float32)


def trial_windows(emg: NDArray, labels: NDArray, fs: float, window_s: float, stride_s: float, chunk: int = 256):
    """Return per-window (feat, qual, wq, label, end_sample) for one trial."""
    win = int(round(window_s * fs))
    stride = int(round(stride_s * fs))
    ends = window_ends(emg.shape[0], win, stride)
    view = window_view(emg, win, stride)
    feats, quals, wqs = [], [], []
    for i in range(0, view.shape[0], chunk):
        f, q, wq = compute_window_stats(view[i : i + chunk], fs)
        feats.append(f)
        quals.append(q)
        wqs.append(wq)
    if not feats:
        C = emg.shape[1]
        return (np.zeros((0, C, N_FEAT), np.float32), np.zeros((0, C, N_QUAL), np.float32),
                np.zeros((0, 1), np.float32), np.zeros(0, np.int16), ends)
    lab = labels[ends - 1]
    return np.concatenate(feats), np.concatenate(quals), np.concatenate(wqs), lab.astype(np.int16), ends
