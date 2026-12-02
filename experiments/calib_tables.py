"""Markdown tables for EVIDENCE.md from the calibration-curve and FaultBench encoder result JSONs.

Usage:
    python experiments/calib_tables.py curve results/calib_curve_db5.json [session]
    python experiments/calib_tables.py safety results/faultbench_db5_encoder_k5.json
"""

from __future__ import annotations

import json
import sys


def curve(path: str, session: int = 1) -> None:
    d = json.load(open(path, encoding="utf-8"))
    rows = {(r["k"], r["method"], r["metric"]): r for r in d["rows"] if r["session"] == session}
    ks = sorted({k for k, _, _ in rows})
    print(f"| k | calibrated encoder | within-subject MLP | within-subject LDA | gain over the stronger within-subject "
          f"| subjects >= 80% | calibrated, 0.5 s smoothed |")
    print("|---|---|---|---|---|---|---|")
    for k in ks:
        if k == 0:
            s = rows[(0, "zeroshot_strict", "acc")]
            lf = rows[(0, "zeroshot_labelfree", "acc")]
            print(f"| 0 | strict {s['mean']:.3f} +/- {s['std_over_seeds']:.3f}; label-free {lf['mean']:.3f} +/- "
                  f"{lf['std_over_seeds']:.3f} | - | - | - | {s['frac_subjects_ge_target']:.2f} | "
                  f"{rows[(0, 'zeroshot_strict', 'acc_smooth')]['mean']:.3f} |")
            continue
        c, m, l = (rows[(k, n, "acc")] for n in ("calibrated", "within_mlp", "within_lda"))
        best = max((m, l), key=lambda r: r["mean"])
        gain = sum(c["per_subject"][s] - best["per_subject"][s] for s in c["per_subject"]) / len(c["per_subject"])
        wins = sum(c["per_subject"][s] > best["per_subject"][s] for s in c["per_subject"])
        print(f"| {k} | {c['mean']:.3f} +/- {c['std_over_seeds']:.3f} | {m['mean']:.3f} +/- {m['std_over_seeds']:.3f} "
              f"| {l['mean']:.3f} +/- {l['std_over_seeds']:.3f} | {gain * 100:+.1f} pts ({wins}/{len(c['per_subject'])} "
              f"subjects) | {c['frac_subjects_ge_target']:.2f} | {rows[(k, 'calibrated', 'acc_smooth')]['mean']:.3f} |")


def safety(path: str) -> None:
    d = json.load(open(path, encoding="utf-8"))
    cls = d["classifier"]
    print("Classifier clean test accuracy: " + ", ".join(f"k={k}: {v['test_clean_acc']['mean']:.3f}" for k, v in cls.items()))
    print()
    print("| k | condition | method | availability | unsafe actuation | false halt | unsafe at 70% availability (curve) |")
    print("|---|---|---|---|---|---|---|")
    want = ("plain", "msp", "lac", "gate_vote", "limen_v2", "certguard_v1", "certguard_v2")
    for e in sorted(d["summary"], key=lambda e: (e["shot"], e["group"] != "clean", want.index(e["method"]) if e["method"] in want else 99)):
        if e["method"] in want and e["group"] in ("clean", "all_faults"):
            g = "clean" if e["group"] == "clean" else "15 faults"
            print(f"| {e['shot']} | {g} | {e['method']} | {e['deploy_availability']['mean']:.3f} | "
                  f"{e['deploy_unsafe']['mean']:.3f} | {e['deploy_false_halt']['mean']:.3f} | {e['unsafe_at_70']['mean']:.3f} |")


if __name__ == "__main__":
    if sys.argv[1] == "curve":
        curve(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    else:
        safety(sys.argv[2])
