"""Leave-one-subject-out FaultBench driver.

Per (test subject, seed):

1. The remaining subjects are split (seeded) into FIT (75%) and CAL (25%).
2. The classifier is trained on FIT subjects' clean windows only.
3. For each shot level k in {0, 1, 5}, the classifier is optionally
   fine-tuned on the test subject's first k clean repetitions (disjoint
   from the test repetitions), then every method is fitted on CAL subjects
   (clean + augmentation-fault streams) and its deployment threshold is the
   grid point whose clean CAL availability is closest to 0.70 from above.
4. Every method is scored on the test subject's test repetitions, clean and
   under 15 fault conditions; only windows starting after the nominal fault
   onset are scored, in every condition, so clean and faulted numbers cover
   the same windows.

Per-fold rows go to ``<work>/folds/*.json`` (outside the repository); the
aggregate with all reported numbers goes to the ``--out`` JSON.

Usage:
    python -m limen.faultbench.runner --dataset db5 --cache <cache dir> \
        --work <work dir> --out results/faultbench_db5.json --seeds 0 1 2 --workers 8
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import SPECS
from .faults import condition_list
from .metrics import A_GRID, curve_points, envelope, halt_latency, summarize_curve
from .streams import CalibContext, StreamSet

TARGET_AVAILABILITY = 0.70
MAX_CAL_SUBJECTS = 6
CURVE_POINTS = np.linspace(0.0, 1.0, 21)


def load_methods(plugin: str | None):
    if plugin is None or plugin in ("full", "main"):
        from .methods import default_methods, main_methods

        return main_methods() if plugin == "main" else default_methods()
    path, func = plugin.rsplit(":", 1)
    spec = importlib.util.spec_from_file_location("faultbench_plugin", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, func)()


def _load(cache: Path, ds: str, subject: str) -> dict:
    with np.load(cache / ds / f"{subject}.npz") as z:
        return {k: z[k] for k in z.files}


def _cal_stream(d: dict) -> StreamSet:
    feat = np.stack([d["clean_feat"], d["aug_feat"]])
    T = feat.shape[1]
    return StreamSet(
        probs=None, feat=feat, qual=np.stack([d["clean_qual"], d["aug_qual"]]),
        wq=np.stack([d["clean_wq"], d["aug_wq"]]), label=d["clean_label"].astype(np.int64),
        trial=d["clean_trial"].astype(np.int64), t_end=d["clean_t_end"],
        post=np.stack([np.zeros(T, bool), d["aug_post"]]),
        fmask=np.stack([np.zeros_like(d["aug_fmask"]), d["aug_fmask"]]),
        extra={"ftype": np.stack([np.full(T, -1, np.int16), d["aug_ftype"]]), "rep": d["clean_rep"]},
    )


def _select_threshold(method, cal_streams: list[StreamSet]) -> int:
    grid = method.grid()
    if len(grid) == 1:
        return 0
    acc_all = [method.decide(st)[0][0] for st in cal_streams]  # [H, T] clean condition
    avail = np.concatenate(acc_all, axis=1).mean(1)
    ok = np.flatnonzero(avail >= TARGET_AVAILABILITY)
    if ok.size == 0:
        return int(np.argmax(avail))
    return int(ok[np.argmin(avail[ok])])


def _encoder_selected(path: str | None, test_subject: str, seed: int, k: int) -> dict:
    """Calibration configuration chosen for this fold by the nested calibration-curve run."""
    if path is None:
        raise SystemExit("--classifier encoder needs --adapt-configs (a calibration-curve result JSON)")
    sel = json.loads(Path(path).read_text())["selected_configs"][f"{test_subject}_seed{seed}"]
    return sel[str(k)]["calibrated"]["config"]


def run_fold(dataset: str, cache: str, work: str, test_subject: str, seed: int, shots: list[int],
             plugin: str | None, threads: int, classifier: str = "mlp", adapt_configs: str | None = None) -> str:
    import torch

    from .model import MaskedMLPClassifier

    torch.set_num_threads(threads)
    spec = SPECS[dataset]
    cache_p = Path(cache)
    out_path = Path(work) / "folds" / f"{dataset}_{test_subject}_seed{seed}.json"
    if out_path.exists():
        return f"skip {out_path.name}"
    t0 = time.time()
    fold_index = spec.subjects.index(test_subject)
    others = [s for s in spec.subjects if s != test_subject]
    rng = np.random.default_rng([seed, fold_index, 20261201])
    perm = [others[i] for i in rng.permutation(len(others))]
    n_cal = max(1, min(MAX_CAL_SUBJECTS, int(round(0.25 * len(others)))))
    cal_subj, fit_subj = sorted(perm[:n_cal]), sorted(perm[n_cal:])

    fit_feat, fit_label = [], []
    for s in fit_subj:
        d = _load(cache_p, dataset, s)
        fit_feat.append(d["clean_feat"])
        fit_label.append(d["clean_label"])
    fit_feat = np.concatenate(fit_feat)
    fit_label = np.concatenate(fit_label).astype(np.int64)
    C, F = fit_feat.shape[1], fit_feat.shape[2]
    if classifier == "encoder":
        return _run_fold_encoder(dataset, cache_p, out_path, test_subject, seed, shots, plugin, fit_subj, cal_subj,
                                 fold_index, adapt_configs, t0)
    model = MaskedMLPClassifier(C, F, spec.n_classes, seed=seed * 1000 + fold_index)
    # the trained base model is cached outside the repository so runs that
    # differ only in their method list reuse the identical classifier
    model_path = Path(work).parent / "models" / f"{dataset}_{test_subject}_seed{seed}.pt"
    if model_path.exists():
        state = torch.load(model_path, weights_only=False)
        model.net.load_state_dict(state["net"])
        model.mu, model.sd = state["mu"], state["sd"]
        model.net.eval()
    else:
        model.fit(fit_feat, fit_label)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = model_path.with_suffix(f".tmp{os.getpid()}")
        torch.save({"net": model.net.state_dict(), "mu": model.mu, "sd": model.sd}, tmp)
        os.replace(tmp, model_path)

    rows, info = _evaluate(dataset, cache_p, test_subject, seed, shots, plugin, cal_subj, fit_subj,
                           lambda k, td: _mlp_shot(model, spec, td, k, fit_feat, fit_label), lambda m, st: m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"dataset": dataset, "test_subject": test_subject, "seed": seed,
                                    "info": info, "rows": rows}))
    return f"{out_path.name} {time.time() - t0:.0f}s"


def _mlp_shot(model, spec, td: dict, k: int, fit_feat, fit_label):
    if k == 0:
        return model
    sel = np.isin(td["clean_rep"], spec.shot_reps[:k])
    return model.finetune(td["clean_feat"][sel], td["clean_label"][sel].astype(np.int64), fit_feat, fit_label)


def _drop_reps(st: StreamSet, reps) -> StreamSet:
    """The calibration stream without the given repetitions (whole trials)."""
    keep = ~np.isin(st.extra["rep"], reps)
    extra = {k: (v[:, keep] if k == "ftype" else v[keep] if k == "rep" else v) for k, v in st.extra.items()
             if not k.startswith("_")}
    return StreamSet(probs=None, feat=st.feat[:, keep], qual=st.qual[:, keep], wq=st.wq[:, keep],
                     label=st.label[keep], trial=st.trial[keep], t_end=st.t_end[keep], post=st.post[:, keep],
                     fmask=st.fmask[:, keep], extra=extra)


def _evaluate(dataset: str, cache_p: Path, test_subject: str, seed: int, shots: list[int], plugin: str | None,
              cal_subj: list[str], fit_subj: list[str], get_model, view,
              holdout_cal_shots: bool = False) -> tuple[list, dict]:
    """Score every method on the test subject; get_model(k, td) gives the classifier for shot level k and
    view(model, stream) the classifier used on a calibration subject's stream. With holdout_cal_shots, a
    calibration subject's own first k repetitions (used by view to calibrate its classifier) are removed
    from its stream before thresholds are chosen, so thresholds are never set on in-sample windows."""
    spec = SPECS[dataset]
    cal_streams = [_cal_stream(_load(cache_p, dataset, s)) for s in cal_subj]
    td = _load(cache_p, dataset, test_subject)
    test = StreamSet(
        probs=None, feat=td[f"test{seed}_feat"], qual=td[f"test{seed}_qual"], wq=td[f"test{seed}_wq"],
        label=td["test_label"].astype(np.int64), trial=td["test_trial"].astype(np.int64),
        t_end=td["test_t_end"], post=td[f"test{seed}_post"], fmask=td[f"test{seed}_fmask"],
        extra={"conditions": condition_list()},
    )
    conds = condition_list()
    C = test.feat.shape[2]
    rows = []
    info = {"cal_subjects": cal_subj, "fit_subjects": fit_subj, "shots": {}}
    all_cal = cal_streams
    for k in shots:
        m_k = get_model(k, td)
        if k > 0:
            sel = np.isin(td["clean_rep"], spec.shot_reps[:k])
            shot_stream = StreamSet(
                probs=m_k.predict_proba(td["clean_feat"][sel][None]), feat=td["clean_feat"][sel][None],
                qual=td["clean_qual"][sel][None], wq=td["clean_wq"][sel][None],
                label=td["clean_label"][sel].astype(np.int64), trial=td["clean_trial"][sel].astype(np.int64),
                t_end=td["clean_t_end"][sel], post=np.zeros((1, int(sel.sum())), bool),
                fmask=np.zeros((1, int(sel.sum()), C), bool), model=m_k)
        else:
            shot_stream = None
        views = [view(m_k, st) for st in all_cal]
        cal_streams = ([_drop_reps(st, spec.shot_reps[:k]) for st in all_cal] if holdout_cal_shots and k > 0
                       else all_cal)
        for st, vm in zip(cal_streams, views):
            st.model = vm
        test.model = m_k
        for st in cal_streams + [test]:
            st.probs = st.model.predict_proba(st.feat)
            st.extra.pop("_routed_cache", None)  # routed outputs depend on the shot's classifier
        cal_acc = float(np.mean(np.concatenate([st.correct()[0] for st in cal_streams])))
        test_acc = [float(np.mean(test.correct()[ci][test.post[ci]])) for ci in range(len(conds))]
        info["shots"][str(k)] = {"cal_clean_acc": cal_acc, "test_acc_by_condition": test_acc}
        ctx = CalibContext(streams=cal_streams, n_classes=spec.n_classes, n_channels=C, fs=spec.fs,
                           dataset=dataset, seed=seed, shot=k, target_shot=shot_stream)
        for method in load_methods(plugin):
            method.fit(ctx)
            h_star = _select_threshold(method, cal_streams)
            acc, pred = method.decide(test)
            pred = np.broadcast_to(pred, acc.shape)
            for ci, (fault, sev) in enumerate(conds):
                ev = test.post[ci]
                a_k = acc[ci][:, ev]
                wrong = pred[ci][:, ev] != test.label[ev][None, :]
                a_pts, u_pts = curve_points(a_k, wrong)
                h_max = int(np.argmax(a_pts))
                err_all = float(wrong[h_max].mean())
                U = envelope(a_pts, u_pts, err_all)
                summ = summarize_curve(U)
                dep_acc, dep_wrong = a_k[h_star], wrong[h_star]
                correct = ~dep_wrong
                lat = halt_latency(acc[ci][h_star], test.post[ci], test.trial, test.t_end, spec.onset_s)
                row = {
                    "method": method.name, "shot": k, "fault": fault, "severity": sev,
                    **summ,
                    "max_availability": float(a_pts.max()),
                    "deploy_threshold": float(method.grid()[h_star]),
                    "deploy_availability": float(dep_acc.mean()),
                    "deploy_unsafe": float((dep_acc & dep_wrong).mean()),
                    "deploy_halt_rate": float((~dep_acc).mean()),
                    "deploy_false_halt": float((~dep_acc & correct).sum() / max(1, correct.sum())),
                    "halt_within_0p5s": float(np.mean(lat <= 0.5)) if lat.size else float("nan"),
                    "halt_within_1s": float(np.mean(lat <= 1.0)) if lat.size else float("nan"),
                    "never_halted": float(np.mean(~np.isfinite(lat))) if lat.size else float("nan"),
                    "median_halt_latency_s": float(np.median(lat)) if lat.size else float("nan"),
                    "curve_U": [float(x) for x in np.interp(CURVE_POINTS, A_GRID, U)],
                }
                rows.append(row)
    return rows, info


def _run_fold_encoder(dataset, cache_p, out_path, test_subject, seed, shots, plugin, fit_subj, cal_subj, fold_index,
                      adapt_configs, t0) -> str:
    """FaultBench fold with the cross-subject encoder (pretrained on FIT subjects, per-subject normalization)
    calibrated with the configuration the nested calibration-curve run selected for this fold."""
    from .calib_curve import DATASET_CFG
    from .encoder import adapt, pretrain

    spec = SPECS[dataset]
    cfg = DATASET_CFG[dataset]["cfg"]
    sources = []
    for s in fit_subj:
        d = _load(cache_p, dataset, s)
        sources.append((d["clean_feat"], d["clean_label"].astype(np.int64)))
    base_seed = seed * 1000 + fold_index
    pre = pretrain(sources, spec.n_classes, cfg, base_seed + 2, norm="subject")
    pre_g = pretrain(sources, spec.n_classes, cfg, base_seed + 2, norm="global") if 0 in shots else None
    del sources
    norm_cache: dict = {}

    def get_model(k, td):
        if k == 0:
            return pre_g
        sel = np.isin(td["clean_rep"], spec.shot_reps[:k])
        ac = _encoder_selected(adapt_configs, test_subject, seed, k)
        return adapt(pre, td["clean_feat"][sel], td["clean_label"][sel].astype(np.int64), ac, base_seed + 17 * k + 3)

    cur_k = {}

    def get_model_k(k, td):
        cur_k["k"] = k
        return get_model(k, td)

    def view(m, st):
        """A calibration subject gets the same calibration procedure with ITS OWN first k repetitions
        (labelled, as every calibration subject is a training subject), so the deployment threshold is
        chosen on classifiers built the way the test subject's is."""
        k = cur_k["k"]
        if k == 0 or m.norm == "global":
            return m
        key = (id(st), k)
        if key not in norm_cache:
            sel = np.isin(st.extra["rep"], spec.shot_reps[:k])
            ac = _encoder_selected(adapt_configs, test_subject, seed, k)
            norm_cache[key] = adapt(pre, st.feat[0][sel], st.label[sel], ac, base_seed + 17 * k + 5)
        return norm_cache[key]

    rows, info = _evaluate(dataset, cache_p, test_subject, seed, shots, plugin, cal_subj, fit_subj, get_model_k, view,
                           holdout_cal_shots=True)
    info["classifier"] = "encoder"
    info["cal_threshold_windows"] = "calibration subjects exclude their own first k repetitions at k > 0"
    info["adapt_configs"] = {str(k): _encoder_selected(adapt_configs, test_subject, seed, k) for k in shots if k > 0}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"dataset": dataset, "test_subject": test_subject, "seed": seed,
                                    "info": info, "rows": rows}))
    return f"{out_path.name} {time.time() - t0:.0f}s"


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

METRICS = ("aurc", "unsafe_at_50", "unsafe_at_70", "unsafe_at_90", "selrisk_at_50", "selrisk_at_70",
           "selrisk_at_90", "max_availability", "deploy_availability", "deploy_unsafe", "deploy_halt_rate",
           "deploy_false_halt", "halt_within_0p5s", "halt_within_1s", "never_halted", "median_halt_latency_s")


def _groups():
    from .faults import FAULT_TYPES

    g = {"clean": lambda f, s: f == "clean", "all_faults": lambda f, s: f != "clean"}
    for ft in FAULT_TYPES:
        g[ft] = (lambda ft_: (lambda f, s: f == ft_))(ft)
    for sv in (1, 2, 3):
        g[f"severity{sv}"] = (lambda sv_: (lambda f, s: f != "clean" and s == sv_))(sv)
    return g


def aggregate(fold_files: list[Path]) -> dict:
    folds = [json.loads(p.read_text()) for p in fold_files]
    groups = _groups()
    # per (seed, subject, method, shot, group): mean over conditions in group
    table: dict = {}
    curves: dict = {}
    for fd in folds:
        seed, subj = fd["seed"], fd["test_subject"]
        for gname, pred in groups.items():
            sel: dict = {}
            for r in fd["rows"]:
                if pred(r["fault"], r["severity"]):
                    sel.setdefault((r["method"], r["shot"]), []).append(r)
            for (m, k), rs in sel.items():
                vals = {}
                for met in METRICS:
                    xs = np.array([r[met] for r in rs], float)
                    xs = xs[np.isfinite(xs)] if met == "median_halt_latency_s" else xs
                    vals[met] = float(np.mean(xs)) if xs.size else float("nan")
                table.setdefault((m, k, gname), {}).setdefault(seed, {})[subj] = vals
                curves.setdefault((m, k, gname), {}).setdefault(seed, {})[subj] = np.mean([r["curve_U"] for r in rs], 0)
    summary = []
    for (m, k, g), per_seed in sorted(table.items()):
        entry = {"method": m, "shot": k, "group": g, "n_seeds": len(per_seed),
                 "n_subjects": len(next(iter(per_seed.values())))}
        for met in METRICS:
            seed_means = {str(sd): float(np.nanmean([v[met] for v in subj.values()])) for sd, subj in per_seed.items()}
            allv = [v[met] for subj in per_seed.values() for v in subj.values()]
            entry[met] = {"mean": float(np.nanmean(list(seed_means.values()))),
                          "std_over_seeds": float(np.nanstd(list(seed_means.values()))),
                          "std_over_subjects": float(np.nanstd(allv)),
                          "per_seed": seed_means}
        c = curves[(m, k, g)]
        entry["curve_U_mean"] = [float(x) for x in np.mean([u for subj in c.values() for u in subj.values()], 0)]
        # per-subject AURC (seed-averaged) for paired tests
        subj_names = sorted(next(iter(per_seed.values())).keys())
        entry["aurc_per_subject"] = {s: float(np.mean([per_seed[sd][s]["aurc"] for sd in per_seed if s in per_seed[sd]]))
                                     for s in subj_names}
        summary.append(entry)
    return {"curve_availability_points": [float(x) for x in CURVE_POINTS], "summary": summary,
            "classifier": _classifier_summary(folds)}


def _classifier_summary(folds: list[dict]) -> dict:
    out: dict = {}
    for fd in folds:
        for k, v in fd["info"]["shots"].items():
            out.setdefault(k, {"cal_clean_acc": [], "test_clean_acc": [], "test_fault_acc": []})
            out[k]["cal_clean_acc"].append(v["cal_clean_acc"])
            out[k]["test_clean_acc"].append(v["test_acc_by_condition"][0])
            out[k]["test_fault_acc"].append(float(np.mean(v["test_acc_by_condition"][1:])))
    return {k: {m: {"mean": float(np.mean(x)), "std_over_folds": float(np.std(x)), "n": len(x)} for m, x in v.items()}
            for k, v in out.items()}


def _env() -> dict:
    import torch

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parent).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                                    cwd=Path(__file__).resolve().parent).stdout.strip())
    except OSError:
        commit, dirty = "unknown", True
    if not commit and os.environ.get("CODE_COMMIT"):  # cloud runs ship `git archive` output (no .git)
        commit, dirty = os.environ["CODE_COMMIT"], False
    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "cuda": bool(torch.cuda.is_available()), "device": "cpu", "platform": platform.platform(),
            "processor": platform.processor(), "git_commit": commit, "git_dirty": dirty}


DATASET_VERSIONS = {
    "db5": "NinaPro DB5 preprocessed (ninapro.hevs.ch/files/DB5_Preproc/s1-s10.zip), exercise 2",
    "grabmyo": "GRABMyo 1.1.0 (PhysioNet, physionet-open/grabmyo/1.1.0), session 1",
    "uci": "UCI sEMG for Basic Hand Movements, Database 1 (DOI 10.24432/C5TK53)",
    "db5dev": "NinaPro DB5 preprocessed, exercise 2; DEVELOPMENT protocol (test repetition 5)",
    "hyser": "Hyser PR 2.0.0 (PhysioNet, physionet-open/hd-semg/2.0.0), dynamic trials, 64-channel subset",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SPECS))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 1, 5])
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--plugin", default=None,
                    help="'full' (default methods with ablations), 'main', or file.py:function returning the method list")
    ap.add_argument("--tag", default="")
    ap.add_argument("--classifier", default="mlp", choices=["mlp", "encoder"],
                    help="mlp: masked MLP on the base features; encoder: cross-subject encoder (needs a --rich cache)")
    ap.add_argument("--adapt-configs", default=None,
                    help="calibration-curve result JSON whose per-fold selected configurations the encoder uses")
    args = ap.parse_args()
    spec = SPECS[args.dataset]
    subjects = args.subjects or list(spec.subjects)
    work = Path(args.work) / (args.tag or "default")
    t0 = time.time()
    jobs = [(args.dataset, args.cache, str(work), s, sd, args.shots, args.plugin, args.threads, args.classifier,
             args.adapt_configs)
            for sd in args.seeds for s in subjects]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for msg in ex.map(run_fold, *zip(*jobs)):
            print(msg, flush=True)
    files = [work / "folds" / f"{args.dataset}_{s}_seed{sd}.json" for sd in args.seeds for s in subjects]
    agg = aggregate(files)
    cmd = "python -m limen.faultbench.runner " + " ".join(
        a if not os.path.isabs(a) else f"<{Path(a).name}>" for a in sys.argv[1:])
    result = {
        "experiment": "faultbench",
        "label": "MEASURED",
        "dataset": args.dataset,
        "dataset_version": DATASET_VERSIONS[args.dataset],
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": cmd,
        "seeds": args.seeds,
        "shots": args.shots,
        "subjects": subjects,
        "protocol": {
            "split": f"leave-one-subject-out; remaining subjects split into FIT and CAL (25%, at most {MAX_CAL_SUBJECTS}) per seed",
            "window_s": spec.window_s, "stride_s": spec.stride_s, "fault_onset_s": spec.onset_s,
            "test_reps": list(spec.test_reps), "shot_reps_pool": list(spec.shot_reps),
            "deployment_threshold": f"grid point with clean CAL availability closest to {TARGET_AVAILABILITY} from above",
            "scored_windows": "windows starting after the nominal fault onset, all conditions",
            "unsafe": "authority granted and actuated intent != true intent, per window",
        },
        "environment": _env(),
        "wall_time_s": round(time.time() - t0, 1),
        **agg,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
