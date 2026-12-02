#!/bin/bash
# Third dataset: UCI sEMG Basic Hand Movements DB1 (5 subjects, 2 channels, 6 grasps). Builds the multi-scale
# features, then the nested LOSO calibration curve (seeds 0-4) and its no-LDA ablation, on CPU.
set -euo pipefail
source cloud/common.sh
tar xzf "$RUN_DATA/uci_semg.tgz" -C "$RUN_DATA"
python3 -m limen.faultbench.calib_features --dataset uci --root "$RUN_DATA/uci_semg/Database 1" --out "$RUN_DATA" --workers 5
DS=uci
SEEDS="0 1 2 3 4"
SUBJECTS="female_1 female_2 female_3 male_1 male_2"
PAR=5
THREADS=3
source cloud/calib_curve_body.sh
cp "$RUN_OUT/summary.json" "$RUN_OUT/summary_full.json"
GRID=no_lda
WORK_SUFFIX=_no_lda
source cloud/calib_curve_body.sh
