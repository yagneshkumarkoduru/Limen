#!/bin/bash
# Calibration curve, NinaPro DB5, every subject, seeds 0-4, 3 concurrent processes.
set -euo pipefail
DS=db5
SEEDS="0 1 2 3 4"
SUBJECTS="s1 s2 s3 s4 s5 s6 s7 s8 s9 s10"
PAR=3
source cloud/calib_curve_body.sh
