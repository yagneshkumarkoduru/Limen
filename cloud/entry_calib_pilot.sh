#!/bin/bash
# Pilot: build the multi-scale feature files (DB5; GRABMyo sessions 1-3) and time one nested
# calibration-curve fold per dataset on the GPU.
set -euo pipefail
source cloud/common.sh
T0=$(date +%s)
unpack_db5
python3 -m limen.faultbench.calib_features --dataset db5 --root "$DB5_ROOT" --out "$RUN_OUT/feats" --workers "$NPROC"
T_DB5=$(( $(date +%s) - T0 ))
fetch_grabmyo 1 2 3
T1=$(date +%s)
python3 -m limen.faultbench.calib_features --dataset grabmyo --root "$RUN_DATA/grabmyo" --out "$RUN_OUT/feats" \
  --sessions 1 2 3 --workers "$NPROC"
T_GRAB=$(( $(date +%s) - T1 ))
rm -rf "$RUN_DATA/grabmyo"
T2=$(date +%s)
python3 -m limen.faultbench.calib_curve run --dataset db5 --feats "$RUN_OUT/feats" --work "$RUN_OUT/curve_db5" \
  --seeds 0 --subjects s1
T_FOLD_DB5=$(( $(date +%s) - T2 ))
T3=$(date +%s)
timeout 3600 python3 -m limen.faultbench.calib_curve run --dataset grabmyo --feats "$RUN_OUT/feats" \
  --work "$RUN_OUT/curve_grabmyo" --seeds 0 --subjects p1 || echo "grabmyo fold did not finish"
T_FOLD_GRAB=$(( $(date +%s) - T3 ))
cat > "$RUN_OUT/summary.json" <<JSON
{"pilot": true, "feat_db5_s": $T_DB5, "feat_grabmyo_s": $T_GRAB, "fold_db5_s": $T_FOLD_DB5,
 "fold_grabmyo_s": $T_FOLD_GRAB, "nproc": $NPROC, "total_s": $(( $(date +%s) - T0 ))}
JSON
cat "$RUN_OUT/summary.json"
