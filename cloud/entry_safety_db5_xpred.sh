#!/bin/bash
# Cross-channel consensus detector (limen_v2+xpred) with every ablation row: FaultBench re-run on NinaPro DB5 with the calibrated encoder at k = 0 and the chosen k
# (k = 5: no k <= 5 reached 80% on DB5 in results/calib_curve_db5.json; Limen gate and CertGuard rows in one run, CertGuard code fetched with --data).
set -euo pipefail
DS=db5
K=5
SEEDS="0 1 2"
CURVE=results/calib_curve_db5.json
PLUGIN="$PWD/experiments/faultbench_plugin_all.py:methods"  # Limen v2 and CertGuard ablation rows
OUT_SUFFIX=_xpred
CG_TGZ=certguard-6471c7c.tgz
source cloud/safety_body.sh
