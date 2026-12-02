#!/bin/bash
# Fourth dataset: Hyser PR (PhysioNet hd-semg 2.0.0, official open-data bucket), dynamic trials of both
# days, 64-channel subset. Builds features, then the nested LOSO calibration curve (seeds 0-2) and its
# no-LDA ablation, on CPU (8 processes x 4 threads).
set -euo pipefail
source cloud/common.sh
T0=$(date +%s)
aws s3 sync s3://physionet-open/hd-semg/2.0.0/pr_dataset/ "$RUN_DATA/hyser_raw/pr_dataset/" --no-sign-request \
  --only-show-errors --exclude "*" --include "*/dynamic_preprocess_*" --include "*/label_dynamic.txt"
echo "hyser fetched in $(( $(date +%s) - T0 ))s, $(du -sh "$RUN_DATA/hyser_raw" | cut -f1)"
python3 -m limen.faultbench.calib_features --dataset hyser --root "$RUN_DATA/hyser_raw" --out "$RUN_DATA" \
  --sessions 1 2 --workers "$NPROC"
rm -rf "$RUN_DATA/hyser_raw"
mkdir -p "$RUN_OUT/feats" && cp -r "$RUN_DATA/hyser" "$RUN_OUT/feats/"
DS=hyser
SEEDS="0 1 2"
SUBJECTS="s01 s02 s03 s04 s05 s06 s07 s08 s09 s10 s11 s12 s13 s14 s15 s16 s17 s18 s19 s20"
PAR=8
THREADS=4
source cloud/calib_curve_body.sh
cp "$RUN_OUT/summary.json" "$RUN_OUT/summary_full.json"
GRID=no_lda
WORK_SUFFIX=_no_lda
source cloud/calib_curve_body.sh
