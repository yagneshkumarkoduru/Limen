#!/bin/bash
# Pilot 2 (rerun of the fold-timing half of the pilot, which was cut by a spot interruption after the
# feature files had been built and synced): time one nested calibration-curve fold per dataset on the
# GPU, using the feature files of run 20261202-051917-limen-calib (fetched with --data-prefix).
set -euo pipefail
source cloud/common.sh
T0=$(date +%s)
python3 -m limen.faultbench.calib_curve run --dataset db5 --feats "$RUN_DATA" --work "$RUN_OUT/curve_db5" \
  --seeds 0 --subjects s1
T_FOLD_DB5=$(( $(date +%s) - T0 ))
T3=$(date +%s)
timeout 3600 python3 -m limen.faultbench.calib_curve run --dataset grabmyo --feats "$RUN_DATA" \
  --work "$RUN_OUT/curve_grabmyo" --seeds 0 --subjects p1 || echo "grabmyo fold did not finish"
T_FOLD_GRAB=$(( $(date +%s) - T3 ))
printf '{"pilot": 2, "fold_db5_s": %s, "fold_grabmyo_s": %s, "code_commit": "%s"}\n' \
  "$T_FOLD_DB5" "$T_FOLD_GRAB" "$CODE_COMMIT" > "$RUN_OUT/summary.json"
cat "$RUN_OUT/summary.json"
