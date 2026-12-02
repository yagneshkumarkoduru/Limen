"""Per-subject feature cache for FaultBench.

For every subject the cache stores three window sets:

- ``clean``: every trial, no fault.
- ``aug``: every trial with one random fault (type, severity, onset in
  [0.5, 2.0] s) drawn from an augmentation RNG stream. Only ever used when
  the subject serves as a calibration subject, never as the test subject.
- ``test``: the protocol's test repetitions under the clean condition and
  all 15 (fault, severity) conditions, onset at ``spec.onset_s`` in every
  trial, one fault draw per seed from a test RNG stream that is disjoint
  from the augmentation stream.

Usage:
    python -m limen.faultbench.cache --dataset db5 --root <DB5 extracted dir> \
        --out <cache dir> --seeds 0 1 2 --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import SPECS, DatasetSpec, load_subject
from .faults import ADC, FAULT_TYPES, SEVERITIES, condition_list, inject
from .features import trial_windows
from .richfeat import trial_rich_windows

RICH_CONTEXT_S = 1.0

CACHE_VERSION = 1


def _rng(*parts: object) -> np.random.Generator:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _adc(spec: DatasetSpec) -> ADC | None:
    return ADC(-128.0, 127.0, 1.0) if spec.name in ("db5", "db5dev") else None


def _windows_for(trials, spec, faults=None, rich=False):
    """faults: list per trial of (fault, severity, onset_sample, rng) or None."""
    F, Q, WQ, LAB, TR, REP, TEND, POST, FMASK, FTYPE = ([] for _ in range(10))
    for ti, tr in enumerate(trials):
        emg = tr.emg
        cmask = np.zeros(emg.shape[1], bool)
        onset = None
        ftype = -1
        if faults is not None and faults[ti] is not None:
            fault, sev, onset, rng = faults[ti]
            emg, cmask = inject(emg, fault, sev, onset, tr.fs, rng, _adc(spec))
            ftype = FAULT_TYPES.index(fault) * 3 + (sev - 1)
        f, q, wq, lab, ends = trial_windows(emg, tr.labels, tr.fs, spec.window_s, spec.stride_s)
        if rich:  # multi-scale classifier features; quality statistics stay on the decision window
            f, _, _ = trial_rich_windows(emg, tr.labels, tr.fs, spec.window_s, spec.stride_s, RICH_CONTEXT_S)
        win = int(round(spec.window_s * tr.fs))
        starts = ends - win
        post = np.zeros(len(ends), bool) if onset is None else starts >= onset
        F.append(f); Q.append(q); WQ.append(wq); LAB.append(lab)
        TR.append(np.full(len(ends), ti, np.int32)); REP.append(np.full(len(ends), tr.rep, np.int16))
        TEND.append((ends / tr.fs).astype(np.float32)); POST.append(post)
        FMASK.append(np.repeat(cmask[None], len(ends), 0)); FTYPE.append(np.full(len(ends), ftype if onset is not None else -1, np.int16))
    cat = np.concatenate
    return dict(feat=cat(F), qual=cat(Q), wq=cat(WQ), label=cat(LAB), trial=cat(TR), rep=cat(REP),
                t_end=cat(TEND), post=cat(POST), fmask=cat(FMASK), ftype=cat(FTYPE))


def build_subject(spec_name: str, root: str, out: str, subject: str, seeds: list[int], rich: bool = False) -> str:
    spec = SPECS[spec_name]
    t0 = time.time()
    trials = load_subject(spec, Path(root), subject)
    arrays: dict[str, np.ndarray] = {}
    clean = _windows_for(trials, spec, rich=rich)
    for k, v in clean.items():
        if k in ("post", "fmask", "ftype"):
            continue
        arrays[f"clean_{k}"] = v

    rng_aug = _rng("aug", spec.name, subject)
    aug_faults = []
    for tr in trials:
        fault = FAULT_TYPES[rng_aug.integers(len(FAULT_TYPES))]
        sev = int(SEVERITIES[rng_aug.integers(len(SEVERITIES))])
        onset = int(round(rng_aug.uniform(0.5, 2.0) * tr.fs))
        aug_faults.append((fault, sev, onset, np.random.default_rng(rng_aug.integers(2**63))))
    aug = _windows_for(trials, spec, aug_faults, rich=rich)
    for k in ("feat", "qual", "wq", "post", "fmask", "ftype"):
        arrays[f"aug_{k}"] = aug[k]

    test_trials = [tr for tr in trials if tr.rep in spec.test_reps]
    conds = condition_list()
    test_meta = None
    for seed in seeds:
        stack = {k: [] for k in ("feat", "qual", "wq", "post", "fmask")}
        for ci, (fault, sev) in enumerate(conds):
            if fault == "clean":
                per = [None] * len(test_trials)
            else:
                per = []
                for ti, tr in enumerate(test_trials):
                    onset = int(round(spec.onset_s * tr.fs))
                    per.append((fault, sev, onset, _rng("test", spec.name, subject, seed, fault, sev, ti)))
            w = _windows_for(test_trials, spec, per, rich=rich)
            if fault == "clean":
                # same window grid; mark windows after the nominal onset so clean
                # and faulted conditions are scored over identical windows
                win = int(round(spec.window_s * spec.fs))
                starts = (w["t_end"] * spec.fs).round().astype(np.int64) - win
                w["post"] = starts >= int(round(spec.onset_s * spec.fs))
            for k in stack:
                stack[k].append(w[k])
            if test_meta is None:
                test_meta = {k: w[k] for k in ("label", "trial", "rep", "t_end")}
        for k, v in stack.items():
            arrays[f"test{seed}_{k}"] = np.stack(v)
    for k, v in test_meta.items():
        arrays[f"test_{k}"] = v
    out_dir = Path(out) / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{subject}.npz", **arrays)
    return f"{subject}: {len(trials)} trials, {arrays['clean_label'].shape[0]} clean windows, {time.time() - t0:.1f}s"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SPECS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--rich", action="store_true", help="multi-scale classifier features (richfeat) for the encoder")
    args = ap.parse_args()
    spec = SPECS[args.dataset]
    subjects = args.subjects or list(spec.subjects)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(build_subject, spec.name, args.root, args.out, s, args.seeds, args.rich) for s in subjects]
        for f in futs:
            print(f.result(), flush=True)
    meta = {"cache_version": CACHE_VERSION, "dataset": spec.name, "seeds": args.seeds,
            "conditions": condition_list(), "subjects": subjects,
            "features": "rich" if args.rich else "base"}
    (Path(args.out) / spec.name / "meta.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
