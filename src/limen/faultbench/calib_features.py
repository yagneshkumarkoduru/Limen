"""Build the clean multi-scale feature files used by the calibration curve.

One file per subject and session: ``<out>/<dataset>/<subject>_s<session>.npz``
with ``feat`` [W, C, 28] (float16), ``label``, ``rep``, ``trial`` and
``t_end`` (seconds since trial start). No faults are injected here.

Usage:
    python -m limen.faultbench.calib_features --dataset db5 --root <DB5 dir> --out <dir> --workers 8
    python -m limen.faultbench.calib_features --dataset grabmyo --root <GRABMyo dir> --out <dir> \
        --sessions 1 2 3 --workers 16
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import SPECS, load_db5_subject, load_grabmyo_subject, load_hyser_subject, load_uci_subject
from .richfeat import N_RICH, N_SCALES, trial_rich_windows

CONTEXT_S = 1.0


def build(dataset: str, root: str, out: str, subject: str, session: int) -> str:
    spec = SPECS[dataset]
    t0 = time.time()
    if dataset in ("db5", "db5dev"):
        trials = load_db5_subject(Path(root), subject)
    elif dataset == "grabmyo":
        trials = load_grabmyo_subject(Path(root), subject, session=session)
    elif dataset == "hyser":
        trials = load_hyser_subject(Path(root), subject, session=session)
    else:
        trials = load_uci_subject(Path(root), subject)
    F, LAB, REP, TR, TEND = [], [], [], [], []
    for ti, tr in enumerate(trials):
        f, lab, ends = trial_rich_windows(tr.emg, tr.labels, tr.fs, spec.window_s, spec.stride_s, CONTEXT_S)
        F.append(f.astype(np.float16))
        LAB.append(lab)
        REP.append(np.full(len(ends), tr.rep, np.int16))
        TR.append(np.full(len(ends), ti, np.int32))
        TEND.append((ends / tr.fs).astype(np.float32))
    d = Path(out) / dataset
    d.mkdir(parents=True, exist_ok=True)
    cat = np.concatenate
    np.savez(d / f"{subject}_s{session}.npz", feat=cat(F), label=cat(LAB), rep=cat(REP), trial=cat(TR), t_end=cat(TEND))
    return f"{dataset} {subject} s{session}: {len(trials)} trials, {sum(len(x) for x in LAB)} windows, {time.time() - t0:.1f}s"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["db5", "grabmyo", "uci", "hyser"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, nargs="+", default=[1])
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    spec = SPECS[args.dataset]
    subjects = args.subjects or list(spec.subjects)
    jobs = [(args.dataset, args.root, args.out, s, ses) for ses in args.sessions for s in subjects]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for msg in ex.map(build, *zip(*jobs)):
            print(msg, flush=True)
    meta = {"dataset": args.dataset, "sessions": args.sessions, "subjects": subjects, "context_s": CONTEXT_S,
            "window_s": spec.window_s, "stride_s": spec.stride_s, "n_feat_per_scale": N_RICH, "n_scales": N_SCALES}
    (Path(args.out) / args.dataset / "meta.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
