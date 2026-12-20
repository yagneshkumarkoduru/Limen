"""Estimate cloud spend per run from the cloud-runner ledger (read-only, no AWS calls).

Inputs (downloaded beforehand with `aws s3 sync s3://<bucket>/research/ledger/ <ledger_dir>` and
`aws s3 ls --recursive s3://<bucket>/research/<project>/ > <listing>`):

    python tools/spend_from_ledger.py --ledger <ledger_dir> --listing <listing.txt> \
        --project certguard --out results/spend_ledger.json [--listing-utc-offset 5.5]

For every run with a `launch` record: price per hour and instance type come from the launch record
(spot price from describe-spot-price-history at launch, or the on-demand list price); the running time is
from the `start` event to the first terminal event (`end`, `spot-interruption`, `hardstop`). When no
terminal event exists, the last object written under the run's S3 prefix is used as the end (flagged).
Cost = price x hours. This is an estimate: it ignores the minutes between instance launch and the start
event, EBS and S3 charges, and per-second billing granularity.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


# us-east-1 Linux on-demand list prices (USD per hour) for runs whose ledger records "on-demand" instead of a
# number. c7a is priced per vCPU-size linearly (c7a.xlarge 0.20528).
ON_DEMAND_LIST_USD_H = {"g4dn.xlarge": 0.526, "c7a.4xlarge": 0.82112, "c7a.8xlarge": 1.64224}


def _t(s: str) -> datetime:
    s = s.replace("Z", "+00:00")
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--project", required=True, help="run-id suffix, e.g. certguard or limen-calib")
    ap.add_argument("--out", required=True)
    ap.add_argument("--listing-utc-offset", type=float, default=0.0,
                    help="hours: `aws s3 ls` prints local time; e.g. 5.5 for a listing taken in IST")
    a = ap.parse_args()
    led = Path(a.ledger)
    last_obj: dict[str, datetime] = {}
    for line in Path(a.listing).read_text().splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        key = parts[3]
        run = key.split("/")[2] if key.count("/") >= 3 else None
        if not run:
            continue
        t = _t(f"{parts[0]}T{parts[1]}+00:00") - timedelta(hours=a.listing_utc_offset)
        if run not in last_obj or t > last_obj[run]:
            last_obj[run] = t
    rows = []
    for lf in sorted(led.glob(f"*-{a.project}-launch.json")):
        run = lf.name[: -len("-launch.json")]
        launch = json.loads(lf.read_text())
        ev = {}
        for kind in ("start", "end", "spot-interruption", "hardstop"):
            p = led / f"{run}-{kind}.json"
            if p.exists():
                ev[kind] = _t(json.loads(p.read_text())["utc"])
        start = ev.get("start")
        ends = [ev[k] for k in ("end", "spot-interruption", "hardstop") if k in ev]
        flag = None
        if start is None:
            hours, end = 0.0, None
            flag = "no start event (instance never started or no record)"
        else:
            if ends:
                end = min(ends)
            elif run in last_obj:
                end, flag = last_obj[run], "no terminal event; end = last S3 object"
            else:
                end, flag = start, "no terminal event and no S3 output"
            hours = max(0.0, (end - start).total_seconds() / 3600.0)
        raw = launch.get("price_per_h", 0.0)
        try:
            price, price_src = float(raw), "ledger (spot price at launch)"
        except (TypeError, ValueError):
            price = ON_DEMAND_LIST_USD_H.get(launch.get("instance_type"), 0.0)
            price_src = "on-demand list price (us-east-1, Linux), see ON_DEMAND_LIST_USD_H"
        rows.append({"run_id": run, "instance_type": launch.get("instance_type"), "market": launch.get("market"),
                     "price_per_h": price, "price_source": price_src, "hours": round(hours, 3), "cost_usd": round(price * hours, 3),
                     "terminal_event": next((k for k in ("end", "spot-interruption", "hardstop") if k in ev), None),
                     "reason": launch.get("reason"), "flag": flag})
    total = round(sum(r["cost_usd"] for r in rows), 2)
    out = {"label": "MODEL (cost estimate from ledger prices and event times)", "project": a.project,
           "method": __doc__.strip().splitlines()[0], "n_runs": len(rows), "total_usd": total,
           "total_hours": round(sum(r["hours"] for r in rows), 2), "runs": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{a.project}: {len(rows)} runs, {out['total_hours']} h, about USD {total}")
    for r in rows:
        print(f"  {r['run_id']} {r['instance_type']} {r['market']} {r['price_per_h']:.4f} {r['hours']:.2f} h "
              f"{r['cost_usd']:.2f} {r['terminal_event']} {r['flag'] or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
