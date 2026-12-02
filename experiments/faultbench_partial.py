"""Aggregate the fold files of an interrupted FaultBench run into a PARTIAL record.

The runner writes one JSON per (test subject, seed) fold and only aggregates
when every fold has finished. This script aggregates whatever folds exist:
the method summary uses only seeds whose folds cover every subject (so seed
means are over the same subject set), and the classifier summary is reported
both over those complete seeds and over every fold present.

Usage:
    python experiments/faultbench_partial.py --dataset db5 --folds <fold dir> \
        --out results/faultbench_db5_partial.json --code-commit <sha> --note "..."
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from limen.faultbench.data import SPECS
from limen.faultbench.runner import DATASET_VERSIONS, _classifier_summary, aggregate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SPECS))
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-commit", required=True, help="commit the folds were computed at")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    spec = SPECS[args.dataset]
    pat = re.compile(rf"^{args.dataset}_(.+)_seed(\d+)\.json$")
    present: dict[int, set[str]] = {}
    files = sorted(Path(args.folds).glob(f"{args.dataset}_*_seed*.json"))
    for p in files:
        m = pat.match(p.name)
        if m:
            present.setdefault(int(m.group(2)), set()).add(m.group(1))
    complete = sorted(sd for sd, subj in present.items() if subj == set(spec.subjects))
    comp_files = [Path(args.folds) / f"{args.dataset}_{s}_seed{sd}.json" for sd in complete for s in spec.subjects]
    agg = aggregate(comp_files) if comp_files else {"summary": [], "classifier": {}}
    all_folds = [json.loads(p.read_text()) for p in files]
    per_fold = [{"subject": f["test_subject"], "seed": f["seed"],
                 "test_clean_acc": {k: v["test_acc_by_condition"][0] for k, v in f["info"]["shots"].items()}}
                for f in all_folds]
    result = {
        "experiment": "faultbench",
        "label": "MEASURED (PARTIAL: run interrupted before every fold finished)",
        "dataset": args.dataset,
        "dataset_version": DATASET_VERSIONS[args.dataset],
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "folds_code_commit": args.code_commit,
        "note": args.note,
        "folds_present": {str(sd): sorted(s) for sd, s in sorted(present.items())},
        "complete_seeds_used_for_summary": complete,
        "classifier_all_folds": _classifier_summary(all_folds),
        "classifier_complete_seeds": agg.get("classifier", {}),
        "per_fold_test_clean_acc": per_fold,
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
        **{k: v for k, v in agg.items() if k != "classifier"},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(f"wrote {args.out}: {len(files)} folds, complete seeds {complete}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
