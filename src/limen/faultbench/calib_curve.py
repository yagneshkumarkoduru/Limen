"""Nested leave-one-subject-out calibration curve.

For every held-out person (outer fold) and seed:

1. INNER (training subjects only): ``m`` pseudo-target subjects are drawn
   from the training subjects; an encoder is pretrained on the remaining
   training subjects; for every k, every calibration configuration
   (``encoder.ADAPT_GRID``) and every within-subject baseline configuration
   (``WS_MLP_GRID``, ``WS_LDA_GRID``) is fitted on each pseudo-target's
   first k repetitions and scored on that pseudo-target's test repetitions.
   Per k and family, the configuration with the best mean pseudo-target
   accuracy is selected.
2. OUTER: encoders are pretrained on ALL training subjects (per-subject
   normalization; and a global-normalization twin for strict zero-shot).
   The held-out person is then scored on its test repetitions, which are
   read once per (k, method):
   - k = 0 ``zeroshot_strict``: global-normalization encoder, no data of the
     person at all;
   - k = 0 ``zeroshot_labelfree``: per-subject encoder normalized with the
     person's repetitions 1-5 WITHOUT labels (a label-free calibration
     recording; the test repetitions are not used);
   - k >= 1 ``calibrated`` (the inner-selected calibration), ``norm_only``
     (label-free re-normalization from the same k repetitions),
     ``within_mlp`` and ``within_lda`` (inner-selected within-subject
     baselines trained on the same k repetitions only).
   For GRABMyo the person's sessions 2 and 3 are also scored with the
   session-1 calibration (cross-day), with and without a label-free
   re-normalization from that day's repetitions 1-5.

Metrics: window accuracy (every decision window of the test repetitions)
and a causally smoothed accuracy (mean probability of the last 5 decision
windows, 0.5 s, inside the trial).

Usage:
    python -m limen.faultbench.calib_curve run --dataset db5 --feats <dir> --work <dir> \
        --seeds 0 1 2 3 4 --shots 0 1 2 3 4 5 [--subjects s1 s2]
    python -m limen.faultbench.calib_curve aggregate --dataset db5 --work <dir> --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .data import SPECS
from .encoder import (ADAPT_GRID, DEVICE, WS_LDA_GRID, WS_MLP_GRID, TrainCfg, build_candidate, causal_smooth,
                      cfg_name, pretrain, subject_stats)

SMOOTH_N = 5
TARGET = 0.80

DATASET_CFG = {
    "db5": dict(n_pseudo=3, cfg=TrainCfg(epochs=40, rot_groups=(tuple(range(8)), tuple(range(8, 16))))),
    "grabmyo": dict(n_pseudo=5, cfg=TrainCfg(epochs=15, batch=1024, max_windows_per_subject=3000)),
    "uci": dict(n_pseudo=1, cfg=TrainCfg(epochs=40)),
    "hyser": dict(n_pseudo=3, cfg=TrainCfg(epochs=40)),
}


class Store:
    def __init__(self, root: Path, dataset: str) -> None:
        self.dir = Path(root) / dataset
        self.cache: dict = {}

    def sessions(self, subject: str) -> list[int]:
        return sorted(int(p.stem.rsplit("_s", 1)[1]) for p in self.dir.glob(f"{subject}_s*.npz"))

    def get(self, subject: str, session: int) -> dict:
        key = (subject, session)
        if key not in self.cache:
            with np.load(self.dir / f"{subject}_s{session}.npz") as z:
                self.cache[key] = {k: z[k] for k in z.files}
        return self.cache[key]


def _acc(model, d: dict, sel: np.ndarray) -> dict:
    p = model.predict_proba(d["feat"][sel])
    y = d["label"][sel]
    ps = causal_smooth(p, d["trial"][sel], SMOOTH_N)
    return {"acc": float(np.mean(p.argmax(1) == y)), "acc_smooth": float(np.mean(ps.argmax(1) == y))}


def _shot_sel(d: dict, spec, k: int) -> np.ndarray:
    return np.isin(d["rep"], spec.shot_reps[:k])


def _test_sel(d: dict, spec) -> np.ndarray:
    return np.isin(d["rep"], spec.test_reps)


def _sources(store: Store, subjects: list[str]) -> list:
    out = []
    for s in subjects:
        for ses in store.sessions(s):
            d = store.get(s, ses)
            out.append((d["feat"], d["label"].astype(np.int64)))
    return out


GRID_VARIANTS = {
    "full": lambda: ADAPT_GRID,
    # ablation: the same pipeline without any LDA-based calibration candidate (no within-subject LDA product of
    # experts, no embedding LDA); everything else (encoder, inner selection, baselines, seeds) is identical
    "no_lda": lambda: [c for c in ADAPT_GRID if c["kind"] not in ("ft_lda", "emb_lda")],
}


def run_fold(dataset: str, store: Store, work: Path, target: str, seed: int, shots: list[int],
             grid: str = "full") -> str:
    spec = SPECS[dataset]
    dcfg = DATASET_CFG[dataset]
    cfg: TrainCfg = dcfg["cfg"]
    out_path = work / "folds" / f"{dataset}_{target}_seed{seed}.json"
    if out_path.exists():
        return f"skip {out_path.name}"
    t0 = time.time()
    K = spec.n_classes
    fold_index = spec.subjects.index(target)
    train = [s for s in spec.subjects if s != target]
    rng = np.random.default_rng([seed, fold_index, 20261202])
    pseudo = sorted(rng.choice(train, size=dcfg["n_pseudo"], replace=False).tolist())
    inner_train = [s for s in train if s not in pseudo]
    kpos = [k for k in shots if k > 0]
    base_seed = seed * 1000 + fold_index

    # ---------------- inner selection (training subjects only) ----------------
    pre_in = pretrain(_sources(store, inner_train), K, cfg, base_seed + 1, norm="subject")
    t_inner_pre = time.time() - t0
    grids = {"calibrated": GRID_VARIANTS[grid](), "within_mlp": WS_MLP_GRID, "within_lda": WS_LDA_GRID}
    inner: dict = {str(k): {fam: {} for fam in grids} for k in kpos}
    for p in pseudo:
        d = store.get(p, 1)
        te = _test_sel(d, spec)
        for k in kpos:
            sh = _shot_sel(d, spec, k)
            for fam, grid in grids.items():
                for c in grid:
                    m = build_candidate(c, pre_in, d["feat"][sh], d["label"][sh].astype(np.int64), K, cfg,
                                        base_seed + 17 * k + 3)
                    inner[str(k)][fam].setdefault(cfg_name(c), []).append(_acc(m, d, te)["acc"])
    selected = {}
    for k in kpos:
        selected[str(k)] = {}
        for fam, grid in grids.items():
            scores = {name: float(np.mean(v)) for name, v in inner[str(k)][fam].items()}
            best = max(grid, key=lambda c: scores[cfg_name(c)])
            selected[str(k)][fam] = {"config": best, "inner_acc": scores[cfg_name(best)]}
            inner[str(k)][fam] = scores
    del pre_in
    t_inner = time.time() - t0

    # ---------------- outer: pretrain on all training subjects ----------------
    src = _sources(store, train)
    pre = pretrain(src, K, cfg, base_seed + 2, norm="subject")
    pre_g = pretrain(src, K, cfg, base_seed + 2, norm="global")
    del src
    test: dict = {}
    sessions = store.sessions(target)
    d1 = store.get(target, 1)
    lf_mu, lf_sd = subject_stats(d1["feat"][_shot_sel(d1, spec, len(spec.shot_reps))])
    adapted: dict = {}
    for k in shots:
        if k == 0:
            adapted["0"] = {"zeroshot_strict": pre_g, "zeroshot_labelfree": pre.for_subject(lf_mu, lf_sd)}
            continue
        sh = _shot_sel(d1, spec, k)
        fs, ls = d1["feat"][sh], d1["label"][sh].astype(np.int64)
        row = {}
        for fam in grids:
            row[fam] = build_candidate(selected[str(k)][fam]["config"], pre, fs, ls, K, cfg, base_seed + 17 * k + 3)
        row["norm_only"] = build_candidate({"kind": "norm_only"}, pre, fs, ls, K, cfg, 0)
        adapted[str(k)] = row
    for ses in sessions:
        d = store.get(target, ses)
        te = _test_sel(d, spec)
        day_mu, day_sd = subject_stats(d["feat"][_shot_sel(d, spec, len(spec.shot_reps))])
        res: dict = {}
        for k, row in adapted.items():
            res[k] = {}
            for name, m in row.items():
                if ses != 1 and name == "zeroshot_labelfree":
                    res[k][name] = _acc(m.for_subject(day_mu, day_sd), d, te)
                    continue
                res[k][name] = _acc(m, d, te)
                if ses != 1 and name in ("calibrated", "norm_only", "within_mlp") and hasattr(m, "for_subject"):
                    res[k][name + "+day_renorm"] = _acc(m.for_subject(day_mu, day_sd), d, te)
        test[str(ses)] = res
    out = {"dataset": dataset, "test_subject": target, "seed": seed, "pseudo_targets": pseudo,
           "inner_train": inner_train, "selected": selected, "inner_scores": inner, "test": test,
           "adapt_grid_variant": grid, "n_test_windows": int(_test_sel(d1, spec).sum()), "environment": _env(),
           "time_s": {"inner_pretrain": round(t_inner_pre, 1), "inner_total": round(t_inner, 1),
                      "total": round(time.time() - t0, 1)}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, out_path)
    return f"{out_path.name} {time.time() - t0:.0f}s (inner {t_inner:.0f}s)"


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _env() -> dict:
    commit = os.environ.get("CODE_COMMIT", "")
    if not commit:
        try:
            here = Path(__file__).resolve().parent
            commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=here).stdout.strip()
        except OSError:
            commit = ""
    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "device": str(DEVICE), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "platform": platform.platform(), "git_commit": commit or "unknown"}


def aggregate(dataset: str, work: Path) -> dict:
    spec = SPECS[dataset]
    folds = [json.loads(p.read_text()) for p in sorted((work / "folds").glob(f"{dataset}_*_seed*.json"))]
    seeds = sorted({f["seed"] for f in folds})
    vals: dict = {}  # (session, k, method, metric) -> seed -> subject -> value
    for f in folds:
        for ses, res in f["test"].items():
            for k, row in res.items():
                for name, mets in row.items():
                    for met, v in mets.items():
                        vals.setdefault((ses, k, name, met), {}).setdefault(f["seed"], {})[f["test_subject"]] = v
    rows = []
    for (ses, k, name, met), per_seed in sorted(vals.items(), key=lambda x: (x[0][0], int(x[0][1]), x[0][2], x[0][3])):
        complete = {sd: v for sd, v in per_seed.items() if len(v) == len(spec.subjects)}
        if not complete:
            continue
        seed_means = {str(sd): float(np.mean(list(v.values()))) for sd, v in complete.items()}
        subj = sorted(spec.subjects)
        per_subject = {s: float(np.mean([complete[sd][s] for sd in complete])) for s in subj}
        rows.append({"session": int(ses), "k": int(k), "method": name, "metric": met,
                     "mean": float(np.mean(list(seed_means.values()))),
                     "std_over_seeds": float(np.std(list(seed_means.values()))),
                     "std_over_subjects": float(np.std(list(per_subject.values()))),
                     "frac_subjects_ge_target": float(np.mean([v >= TARGET for v in per_subject.values()])),
                     "n_seeds": len(complete), "per_seed": seed_means, "per_subject": per_subject})
    # headline: smallest k reaching the target, and gain over the stronger within-subject baseline
    head = {}
    for ses in sorted({r["session"] for r in rows}):
        for met in ("acc", "acc_smooth"):
            get = {(r["k"], r["method"]): r for r in rows if r["session"] == ses and r["metric"] == met}
            ks = sorted({k for k, _ in get})
            curve = {}
            for k in ks:
                c = get.get((k, "calibrated"))
                ws = [get[(k, m)] for m in ("within_mlp", "within_lda") if (k, m) in get]
                if c is None:
                    continue
                best_ws = max(ws, key=lambda r: r["mean"]) if ws else None
                diffs = None
                if best_ws:
                    diffs = [c["per_subject"][s] - best_ws["per_subject"][s] for s in c["per_subject"]]
                curve[str(k)] = {"calibrated": c["mean"], "calibrated_std_over_seeds": c["std_over_seeds"],
                                 "within_best": best_ws["mean"] if best_ws else None,
                                 "within_best_method": best_ws["method"] if best_ws else None,
                                 "gain_over_within": float(np.mean(diffs)) if diffs else None,
                                 "subjects_where_calibrated_wins": int(np.sum(np.array(diffs) > 0)) if diffs else None}
            zs = {m: get[(0, m)]["mean"] for m in ("zeroshot_strict", "zeroshot_labelfree") if (0, m) in get}
            reach = [int(k) for k, v in curve.items() if v["calibrated"] >= TARGET]
            head[f"session{ses}_{met}"] = {"zero_shot": zs, "curve": curve,
                                           "smallest_k_reaching_target": min(reach) if reach else None}
    return {"seeds": seeds, "n_folds": len(folds), "headline": head, "rows": rows,
            "selected_configs": {f"{f['test_subject']}_seed{f['seed']}": f["selected"] for f in folds},
            "time_s_per_fold": float(np.mean([f["time_s"]["total"] for f in folds])) if folds else None,
            "fold_environments": sorted({json.dumps(f.get("environment", {}), sort_keys=True) for f in folds})}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "aggregate"])
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_CFG))
    ap.add_argument("--feats", default=None)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--grid", default="full", choices=sorted(GRID_VARIANTS),
                    help="calibration candidate set; no_lda is the ablation without LDA-based candidates")
    args = ap.parse_args()
    work = Path(args.work)
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.mode == "run":
        store = Store(Path(args.feats), args.dataset)
        subjects = args.subjects or list(SPECS[args.dataset].subjects)
        for sd in args.seeds:
            for s in subjects:
                print(run_fold(args.dataset, store, work, s, sd, args.shots, args.grid), flush=True)
        return 0
    agg = aggregate(args.dataset, work)
    spec = SPECS[args.dataset]
    cmd = "python -m limen.faultbench.calib_curve " + " ".join(
        a if not os.path.isabs(a) else f"<{Path(a).name}>" for a in sys.argv[1:])
    result = {
        "experiment": "calibration_curve",
        "label": "MEASURED",
        "dataset": args.dataset,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": cmd,
        "protocol": {
            "outer": "leave-one-subject-out over every subject",
            "inner": f"{DATASET_CFG[args.dataset]['n_pseudo']} pseudo-target training subjects per fold "
                     "(seeded), encoder pretrained on the other training subjects; configuration per k and "
                     "family chosen by mean pseudo-target test-repetition accuracy",
            "test_reps": list(spec.test_reps), "shot_reps_in_order": list(spec.shot_reps),
            "window_s": spec.window_s, "stride_s": spec.stride_s, "context_s": 1.0,
            "smoothing": f"causal mean of the last {SMOOTH_N} decision windows within the trial",
            "target": TARGET,
        },
        "train_cfg": asdict(DATASET_CFG[args.dataset]["cfg"]),
        "adapt_grid": GRID_VARIANTS[args.grid](), "adapt_grid_variant": args.grid, "ws_mlp_grid": WS_MLP_GRID, "ws_lda_grid": WS_LDA_GRID,
        "aggregation_environment": _env(),
        **agg,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["headline"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
