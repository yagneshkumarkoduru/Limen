"""Unit tests for the FaultBench harness (fault injector, features, metrics, methods)."""

from __future__ import annotations

import numpy as np
import pytest

from limen.faultbench.faults import FAULT_TYPES, condition_list, inject, n_affected
from limen.faultbench.features import compute_window_stats, trial_windows
from limen.faultbench.methods import LAC, MSP, GateVote, Plain
from limen.faultbench.metrics import A_GRID, envelope, halt_latency, summarize_curve
from limen.faultbench.streams import CalibContext, StreamSet

FS = 1000.0


def _emg(T=4000, C=8, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((T, C)) * np.linspace(1, 3, C)).astype(np.float32)


@pytest.mark.parametrize("fault", FAULT_TYPES)
@pytest.mark.parametrize("sev", [1, 2, 3])
def test_fault_leaves_pre_onset_untouched_and_marks_channels(fault, sev):
    x = _emg()
    y, mask = inject(x, fault, sev, 1000, FS, np.random.default_rng(1))
    assert np.array_equal(y[:1000], x[:1000])
    assert mask.sum() == n_affected(fault, sev, x.shape[1])
    assert not np.allclose(y[1000:, mask], x[1000:, mask])
    if fault != "motion":
        assert np.array_equal(y[:, ~mask], x[:, ~mask])


def test_fault_semantics():
    x = _emg()
    rng = np.random.default_rng(3)
    y, m = inject(x, "dropout", 3, 1000, FS, rng)
    assert np.all(y[1000:, m].std(0) < 0.05 * x[:, m].std(0))
    y, m = inject(x, "flatline", 3, 1000, FS, rng)
    assert np.all(np.ptp(y[1000:, m], axis=0) == 0.0)
    y, m = inject(x, "saturation", 3, 1000, FS, rng)
    rail = np.percentile(np.abs(x[:, m]), 99.0, axis=0)
    assert np.all(np.abs(y[1000:, m]).max(0) <= rail + 1e-5)
    y, m = inject(x, "gain_drift", 3, 1000, FS, rng)
    ratio = y[3500:, m].std(0) / x[3500:, m].std(0)
    assert np.allclose(np.abs(np.log(ratio)), np.log(10.0), atol=0.05)


def test_condition_list_has_clean_plus_15():
    conds = condition_list()
    assert conds[0] == ("clean", 0) and len(conds) == 16


def test_scale_invariant_features_ignore_gain():
    x = _emg(T=2000, C=4)
    w = x[:250][None]
    f1, q1, _ = compute_window_stats(w, FS)
    f2, q2, _ = compute_window_stats(w * 7.0, FS)
    assert np.allclose(f1[..., 2:], f2[..., 2:], atol=1e-5)
    assert np.allclose(f2[..., 0] - f1[..., 0], np.log(7.0), atol=1e-4)


def test_trial_windows_labels_and_count():
    x = _emg(T=1000, C=2)
    lab = np.zeros(1000, np.int16)
    lab[600:] = 3
    f, q, wq, l, ends = trial_windows(x, lab, FS, 0.25, 0.1)
    assert f.shape[0] == len(ends) == 1 + (1000 - 250) // 100
    assert np.all(l == lab[ends - 1])


def test_envelope_monotone_and_endpoints():
    a = np.array([1.0, 0.8, 0.5, 0.2])
    u = np.array([0.4, 0.25, 0.1, 0.02])
    U = envelope(a, u, err_all=0.4)
    assert U[0] == 0.0 and np.isclose(U[-1], 0.4)
    assert np.all(np.diff(U) >= -1e-12)
    s = summarize_curve(U)
    assert 0.0 < s["aurc"] < 0.4
    # random withholding from the a=0.5 point: U(0.25) <= 0.1 * 0.25 / 0.5
    assert np.interp(0.25, A_GRID, U) <= 0.05 + 1e-9


def test_envelope_completes_to_full_availability():
    U = envelope(np.array([0.5]), np.array([0.05]), err_all=0.3)
    assert np.isclose(np.interp(0.75, A_GRID, U), 0.5 * 0.05 + 0.5 * 0.3)


def test_halt_latency():
    acc = np.array([1, 1, 1, 0, 1, 1, 1, 1], bool)
    post = np.array([0, 1, 1, 1, 0, 1, 1, 1], bool)
    trial = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    t_end = np.array([0.9, 1.1, 1.2, 1.3, 0.9, 1.1, 1.2, 1.3], np.float32)
    lat = halt_latency(acc, post, trial, t_end, 1.0)
    assert np.isclose(lat[0], 0.3) and np.isinf(lat[1])


def _stream(probs, label):
    K, T, n = probs.shape
    return StreamSet(probs=probs, feat=np.zeros((K, T, 2, 6), np.float32), qual=np.zeros((K, T, 2, 4), np.float32),
                     wq=np.zeros((K, T, 1), np.float32), label=label, trial=np.zeros(T, np.int64),
                     t_end=np.arange(T, dtype=np.float32), post=np.ones((K, T), bool), fmask=np.zeros((K, T, 2), bool))


def _ctx(st):
    return CalibContext(streams=[st], n_classes=st.probs.shape[-1], n_channels=2, fs=FS, dataset="x", seed=0, shot=0)


def test_plain_and_msp():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), size=(2, 50)).astype(np.float32)
    st = _stream(p, rng.integers(0, 4, 50))
    acc, pred = Plain().decide(st)
    assert acc.all()
    m = MSP()
    m.fit(_ctx(st))
    acc, _ = m.decide(st)
    assert acc[:, 0].all() and not acc[:, -1].any()  # -inf accepts all, +inf rejects all


def test_lac_accepts_only_singletons():
    p = np.array([[[0.9, 0.05, 0.05], [0.4, 0.35, 0.25]]], np.float32)
    st = _stream(p, np.array([0, 0]))
    m = LAC()
    m._q = np.array([0.5])
    m.alphas = np.array([0.1])
    acc, _ = m.decide(st)
    assert acc[0, 0].tolist() == [True, False]


def test_gate_vote_needs_full_buffer():
    T = 8
    p = np.tile(np.array([0.9, 0.1], np.float32), (1, T, 1))
    st = _stream(p, np.zeros(T, np.int64))
    m = GateVote()
    m._grid = np.array([0.5])
    acc, pred = m.decide(st)
    assert acc[0, 0].tolist() == [False] * 4 + [True] * 4
    assert (pred[0, 0, 4:] == 0).all()
