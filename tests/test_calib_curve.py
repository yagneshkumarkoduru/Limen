"""Fast checks of the multi-scale features, encoder and nested calibration-curve driver."""

from __future__ import annotations

import json

import numpy as np

from limen.faultbench import calib_curve, encoder
from limen.faultbench.features import compute_window_stats
from limen.faultbench.richfeat import N_RICH, _levinson, scale_features, trial_rich_windows


def test_levinson_recovers_ar2():
    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    e = rng.standard_normal(20000)
    for t in range(2, len(x)):
        x[t] = 0.6 * x[t - 1] - 0.3 * x[t - 2] + e[t]
    r = np.array([np.mean(x[: len(x) - k] * x[k:]) for k in range(5)])
    a = _levinson(r[None], 4)[0]
    assert np.allclose(a[:2], [0.6, -0.3], atol=0.03)
    assert np.all(np.abs(a[2:]) < 0.03)


def test_rich_features_layout_and_causality():
    rng = np.random.default_rng(1)
    emg = rng.standard_normal((1000, 3)).astype(np.float32)
    lab = np.zeros(1000, np.int16)
    f, y, ends = trial_rich_windows(emg, lab, 200.0, 0.25, 0.1, 1.0)
    assert f.shape == (len(ends), 3, 2 * N_RICH)
    base, _, _ = compute_window_stats(np.swapaxes(np.lib.stride_tricks.sliding_window_view(emg, 50, axis=0)[::20], 1, 2), 200.0)
    assert np.allclose(f[:, :, :6], base, atol=1e-5)
    # changing samples after a window's end never changes that window's features
    emg2 = emg.copy()
    emg2[ends[5]:] += 100.0
    f2, _, _ = trial_rich_windows(emg2, lab, 200.0, 0.25, 0.1, 1.0)
    assert np.allclose(f[:6], f2[:6])
    assert np.all(np.isfinite(scale_features(np.zeros((2, 50, 3)), 200.0)))


def test_nested_fold_runs_and_never_reads_target_test_reps(tmp_path, monkeypatch):
    spec = calib_curve.SPECS["db5"]
    rng = np.random.default_rng(2)
    C, F, K = 16, 2 * N_RICH, spec.n_classes
    centers = rng.standard_normal((K, C, F)).astype(np.float32)
    d = tmp_path / "feats" / "db5"
    d.mkdir(parents=True)
    for si, s in enumerate(spec.subjects):
        feats, labs, reps, trials = [], [], [], []
        t = 0
        for rep in range(1, 7):
            for k in range(K):
                n = 4
                feats.append(centers[k] + 0.3 * rng.standard_normal((n, C, F)).astype(np.float32) + 0.1 * si)
                labs.append(np.full(n, k, np.int16))
                reps.append(np.full(n, rep, np.int16))
                trials.append(np.full(n, t, np.int32))
                t += 1
        np.savez(d / f"{s}_s1.npz", feat=np.concatenate(feats).astype(np.float16), label=np.concatenate(labs),
                 rep=np.concatenate(reps), trial=np.concatenate(trials), t_end=np.zeros(sum(map(len, labs)), np.float32))
    small = encoder.TrainCfg(hidden=32, emb=16, epochs=2, rot_groups=(tuple(range(8)), tuple(range(8, 16))))
    monkeypatch.setitem(calib_curve.DATASET_CFG, "db5", dict(n_pseudo=2, cfg=small))
    monkeypatch.setattr(calib_curve, "ADAPT_GRID", [{"kind": "norm_only"}, {"kind": "proto", "tau": 10.0, "lam": 0.5},
                                                    {"kind": "ft", "lr": 1e-3, "steps": 5, "replay": 0.5},
                                                    {"kind": "ft_lda", "lr": 1e-3, "steps": 5, "replay": 0.0,
                                                     "shrink": 0.5, "w": 1.0},
                                                    {"kind": "emb_lda", "shrink": 0.5, "w": 1.0}])
    monkeypatch.setattr(calib_curve, "WS_MLP_GRID", [{"kind": "ws_mlp", "steps": 5, "wd": 1e-4}])
    monkeypatch.setattr(calib_curve, "WS_LDA_GRID", [{"kind": "ws_lda", "shrink": 0.5}])

    store = calib_curve.Store(tmp_path / "feats", "db5")
    reads = []
    orig_acc = calib_curve._acc

    def spy(model, dd, sel):
        reads.append((id(dd), int(sel.sum())))
        return orig_acc(model, dd, sel)

    monkeypatch.setattr(calib_curve, "_acc", spy)
    msg = calib_curve.run_fold("db5", store, tmp_path / "work", "s1", 0, [0, 1, 2])
    assert "seed0" in msg
    out = json.loads((tmp_path / "work" / "folds" / "db5_s1_seed0.json").read_text())
    assert "s1" not in out["pseudo_targets"] and "s1" not in out["inner_train"]
    assert set(out["test"]["1"]["0"]) == {"zeroshot_strict", "zeroshot_labelfree"}
    assert set(out["test"]["1"]["2"]) == {"calibrated", "within_mlp", "within_lda", "norm_only"}
    target = store.get("s1", 1)
    # the target's data is scored exactly once per (k, method): 2 + 4 + 4 = 10 reads
    assert sum(1 for i, _ in reads if i == id(target)) == 10
    agg = calib_curve.aggregate("db5", tmp_path / "work")
    assert agg["n_folds"] == 1


def test_faultbench_runner_encoder_path_end_to_end(tmp_path, monkeypatch):
    """Rich cache build + FaultBench fold with the encoder on a tiny synthetic 5-subject set."""
    import dataclasses

    from limen.faultbench import cache, data, runner
    from limen.faultbench.data import Trial

    spec = dataclasses.replace(data.UCI_SPEC, test_reps=(3,), shot_reps=(1, 2))
    monkeypatch.setitem(data.SPECS, "uci", spec)
    rng = np.random.default_rng(3)

    def fake_load(sp, root, subject):
        trials = []
        for rep in (1, 2, 3):
            for g in range(6):
                t = np.arange(1000) / 500.0
                x = np.stack([np.sin(2 * np.pi * (20 + 10 * g) * t), np.sin(2 * np.pi * (60 - 5 * g) * t)], 1)
                x = (x * (1 + g) + 0.3 * rng.standard_normal(x.shape)).astype(np.float32)
                trials.append(Trial(emg=x, labels=np.full(1000, g, np.int16), rep=rep, fs=500.0))
        return trials

    monkeypatch.setattr(cache, "load_subject", fake_load)
    for s in spec.subjects:
        cache.build_subject("uci", "unused", str(tmp_path / "cache"), s, [0], rich=True)
    monkeypatch.setitem(calib_curve.DATASET_CFG, "uci", dict(n_pseudo=1, cfg=encoder.TrainCfg(hidden=32, emb=16, epochs=2)))
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"selected_configs": {"female_1_seed0": {
        "1": {"calibrated": {"config": {"kind": "ft_lda", "lr": 1e-3, "steps": 5, "replay": 0.5,
                                         "shrink": 0.5, "w": 1.0}}}}}}))
    msg = runner.run_fold("uci", str(tmp_path / "cache"), str(tmp_path / "work"), "female_1", 0, [0, 1], "full", 1,
                          classifier="encoder", adapt_configs=str(sel))
    assert "female_1_seed0" in msg
    out = json.loads((tmp_path / "work" / "folds" / "uci_female_1_seed0.json").read_text())
    assert out["info"]["classifier"] == "encoder"
    assert {r["shot"] for r in out["rows"]} == {0, 1}
    assert {"limen_v2", "plain", "limen_v2+xpred", "limen_v2-onecls+xpred"} <= {r["method"] for r in out["rows"]}


def test_xpred_consensus_flags_the_drifting_channel_only():
    from limen.faultbench.methods import xpred_fit, xpred_residual

    rng = np.random.default_rng(5)
    T, C = 4000, 8
    effort = rng.normal(0, 1, (T, 1))
    pattern = rng.normal(0, 0.5, (1, C))
    feat = np.zeros((T, C, 6))
    feat[..., 0] = effort + pattern + 0.1 * rng.standard_normal((T, C))
    feat[..., 1] = feat[..., 0] - 1.0 + 0.1 * rng.standard_normal((T, C))
    a, b = xpred_fit([feat[:2000]])
    clean = np.abs(xpred_residual(feat[2000:], a, b)).max(-1)
    bad = feat[2000:].copy()
    bad[:, 3, :2] += np.log(4.0)  # gain x4 on channel 3 only
    r = np.abs(xpred_residual(bad, a, b)).max(-1)
    cut = np.quantile(clean, 0.999)
    assert np.mean(r[:, 3] > cut) > 0.95
    assert np.mean(np.delete(r, 3, axis=1) > cut) < 0.01
