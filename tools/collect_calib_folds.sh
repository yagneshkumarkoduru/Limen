#!/bin/bash
# Collect calibration-curve fold JSONs from the S3 outputs of one or more cloud runs into a local work
# directory (outside the repository) and aggregate them into results/calib_curve_<dataset>.json.
# Usage: tools/collect_calib_folds.sh <dataset> <run-id> [<run-id> ...]
#   CALIB_WORK  work root (default: <repo>/../../data/limen_calib_work)
#   PY          python interpreter with numpy and torch (default: python)
set -euo pipefail
DS=$1; shift
REPO="$(cd "$(dirname "$0")/.." && pwd)"
B=s3://esfa-shd-runs-969739653654/research/limen-calib
W="${CALIB_WORK:-$REPO/../../data/limen_calib_work}/$DS"
mkdir -p "$W/folds"
for r in "$@"; do
  aws s3 sync "$B/$r/out/curve_$DS/folds" "$W/folds" --only-show-errors --exclude "*.tmp"
done
echo "$(ls "$W/folds" | wc -l) fold files in $W/folds"
cd "$REPO"
PYTHONPATH=src "${PY:-python}" -m limen.faultbench.calib_curve aggregate \
  --dataset "$DS" --work "$W" --out "results/calib_curve_$DS.json"
