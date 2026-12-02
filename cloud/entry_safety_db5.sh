#!/bin/bash
# FaultBench safety re-run on NinaPro DB5 with the calibrated encoder at k = 0 and the chosen k
# (Limen gate and CertGuard rows in one run, CertGuard code fetched with --data).
set -euo pipefail
DS=db5
K=__K__
SEEDS="0 1 2"
CURVE=results/calib_curve_db5.json
CG_TGZ=certguard-6471c7c.tgz
source cloud/safety_body.sh
