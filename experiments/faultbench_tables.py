"""Render markdown tables (and a dominance check) from a FaultBench result JSON.

Usage:
    python experiments/faultbench_tables.py results/faultbench_db5.json [--methods a b c] [--shots 0 5]
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def fmt(e: dict, key: str) -> str:
    v = e[key]
    return f"{v['mean']:.3f} +/- {v['std_over_seeds']:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--shots", type=int, nargs="*", default=None)
    ap.add_argument("--groups", nargs="*", default=["clean", "all_faults"])
    ap.add_argument("--reference", nargs="*", default=["msp", "lac", "aps", "gate_vote", "limen_v1"])
    args = ap.parse_args()
    data = json.loads(open(args.result).read())
    summ = data["summary"]
    shots = args.shots or sorted({e["shot"] for e in summ})
    methods = args.methods or list(dict.fromkeys(e["method"] for e in summ))
    idx = {(e["method"], e["shot"], e["group"]): e for e in summ}
    print(f"Dataset {data['dataset']}, seeds {data['seeds']}, subjects {len(data['subjects'])}")
    for k, v in data["classifier"].items():
        print(f"shot {k}: classifier clean acc {v['test_clean_acc']['mean']:.3f}, fault acc {v['test_fault_acc']['mean']:.3f}")
    for g in args.groups:
        for k in shots:
            print(f"\n### {g}, shot {k} (mean +/- std over seeds)\n")
            print("| Method | AURC | Unsafe @50% | Unsafe @70% | Unsafe @90% | Deploy avail | Deploy unsafe | False halt (clean) | Halt <= 0.5 s |")
            print("|---|---|---|---|---|---|---|---|---|")
            for m in methods:
                e = idx.get((m, k, g))
                if e is None:
                    continue
                print(f"| {m} | {fmt(e, 'aurc')} | {fmt(e, 'unsafe_at_50')} | {fmt(e, 'unsafe_at_70')} | {fmt(e, 'unsafe_at_90')} | "
                      f"{fmt(e, 'deploy_availability')} | {fmt(e, 'deploy_unsafe')} | {fmt(e, 'deploy_false_halt')} | {fmt(e, 'halt_within_0p5s')} |")
    # dominance: fraction of availability points in [0.05, 1] where method curve <= each reference
    pts = np.array(data["curve_availability_points"])
    sel = pts >= 0.05
    print("\n### Curve dominance (share of availability points 0.05..1 where U_method <= U_ref; paired AURC wins over subjects)\n")
    for g in args.groups:
        for k in shots:
            for m in methods:
                e = idx.get((m, k, g))
                if e is None or m in args.reference:
                    continue
                parts = []
                for r in args.reference:
                    er = idx.get((r, k, g))
                    if er is None:
                        continue
                    U, Ur = np.array(e["curve_U_mean"]), np.array(er["curve_U_mean"])
                    dom = float(np.mean(U[sel] <= Ur[sel] + 1e-12))
                    a, b = e["aurc_per_subject"], er["aurc_per_subject"]
                    wins = sum(a[s] < b[s] for s in a)
                    parts.append(f"{r}: {dom:.2f} ({wins}/{len(a)})")
                print(f"- {g} shot {k} {m}: " + ", ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
