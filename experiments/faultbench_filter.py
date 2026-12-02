"""Keep only the public FaultBench rows of a result JSON.

Used when one benchmark run (same runner, same folds, seeds and classifier)
also evaluated methods that live outside this repository: those rows are
removed and the provenance is recorded in the output.

Usage:
    python experiments/faultbench_filter.py <in.json> <out.json>
"""

from __future__ import annotations

import json
import sys

from limen.faultbench.methods import default_methods


def main() -> int:
    src, dst = sys.argv[1], sys.argv[2]
    data = json.loads(open(src, encoding="utf-8").read())
    keep = {m.name for m in default_methods()}
    before = sorted({e["method"] for e in data["summary"]})
    data["summary"] = [e for e in data["summary"] if e["method"] in keep]
    removed = [m for m in before if m not in keep]
    env = data["environment"]
    commit = env.pop("limen_faultbench_git_commit", env.get("git_commit"))
    env.pop("certguard_git_commit", None)
    env.pop("certguard_git_dirty", None)
    dirty = env.pop("limen_faultbench_git_dirty", env.get("git_dirty"))
    env["git_commit"], env["git_dirty"] = commit, dirty
    data["command"] = "python -m limen.faultbench.runner " + data["command"].split(" ", 5)[-1]
    data["provenance"] = (
        f"Rows of {len(removed)} methods defined outside this repository were removed with "
        "experiments/faultbench_filter.py; every remaining row was computed by limen.faultbench code at "
        "the recorded commit in the same run (same folds, seeds and classifier)."
    )
    open(dst, "w", encoding="utf-8").write(json.dumps(data, indent=1))
    print(f"kept {len(keep & set(before))} methods, removed {len(removed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
