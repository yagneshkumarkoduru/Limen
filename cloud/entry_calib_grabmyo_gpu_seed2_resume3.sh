#!/bin/bash
# Calibration curve, GRABMyo (pretraining on sessions 1-3 of the training subjects), every subject, seed 2, 3 concurrent processes on one GPU; resumes runs 20261202-072334 and 20261202-105751 and 20261202-120740 (all spot-interrupted)
set -euo pipefail
DS=grabmyo
SEEDS="2"
SUBJECTS="p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 p16 p17 p18 p19 p20 p21 p22 p23 p24 p25 p26 p27 p28 p29 p30 p31 p32 p33 p34 p35 p36 p37 p38 p39 p40 p41 p42 p43"
PAR=3
RESUME_PREFIXES="research/limen-calib/20261202-072334-limen-calib/out/curve_grabmyo/folds research/limen-calib/20261202-105751-limen-calib/out/curve_grabmyo/folds research/limen-calib/20261202-120740-limen-calib/out/curve_grabmyo/folds"
source cloud/calib_curve_body.sh
