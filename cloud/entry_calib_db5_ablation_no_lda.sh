#!/bin/bash
# ABLATION: calibration curve on NinaPro DB5 without the LDA-based calibration candidates (grid no_lda),
# seeds 0-2, every subject; compare with the same seeds of results/calib_curve_db5.json.
set -euo pipefail
DS=db5
SEEDS="0 1 2"
SUBJECTS="s1 s2 s3 s4 s5 s6 s7 s8 s9 s10"
PAR=3
GRID=no_lda
WORK_SUFFIX=_no_lda
source cloud/calib_curve_body.sh
