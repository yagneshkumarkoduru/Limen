#!/bin/bash
# FaultBench safety re-run on GRABMyo (session 1) with the calibrated encoder at k = 0 and the chosen k
# (Limen gate and CertGuard rows in one run, CertGuard code fetched with --data).
set -euo pipefail
DS=grabmyo
K=__K__
SEEDS="0 1 2"
CACHE_WORKERS=10  # GRABMyo raw trials at 2048 Hz: a few GB per cache worker
CURVE=results/calib_curve_grabmyo.json
CG_TGZ=certguard-6471c7c.tgz
source cloud/safety_body.sh
