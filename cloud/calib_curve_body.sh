# Body of a calibration-curve shard (sourced by entry_calib_<dataset>*.sh, which sets DS, SEEDS, SUBJECTS and
# PAR, the number of concurrent processes; subjects are dealt round-robin to the processes).
# Feature files come from the first pilot run via --data-prefix ".../out/feats/<DS>" (lands in $RUN_DATA/<DS>).
source cloud/common.sh
# one BLAS/OpenMP pool per process of THREADS threads (run 20261202-061259 oversubscribed: 8 processes each
# with a BLAS pool of every core)
export OMP_NUM_THREADS="${THREADS:-1}" OPENBLAS_NUM_THREADS="${THREADS:-1}" MKL_NUM_THREADS="${THREADS:-1}"
T0=$(date +%s)
# resume after a spot interruption: folds already written by earlier runs (same fold code) are skipped
for p in ${RESUME_PREFIXES:-}; do
  aws s3 sync "s3://esfa-shd-runs-969739653654/$p" "$RUN_OUT/curve_${DS}${WORK_SUFFIX:-}/folds" --only-show-errors || true
done
read -r -a SUBJ_ARR <<< "$SUBJECTS"
PIDS=()
for (( w=0; w<PAR; w++ )); do
  MINE=()
  for (( i=w; i<${#SUBJ_ARR[@]}; i+=PAR )); do MINE+=("${SUBJ_ARR[$i]}"); done
  [ ${#MINE[@]} -eq 0 ] && continue
  python3 -m limen.faultbench.calib_curve run --dataset "$DS" --feats "$RUN_DATA" --work "$RUN_OUT/curve_${DS}${WORK_SUFFIX:-}" \
    --seeds $SEEDS --subjects "${MINE[@]}" --threads "${THREADS:-1}" --grid "${GRID:-full}" > "$RUN_OUT/worker$w.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
N=$(ls "$RUN_OUT/curve_${DS}${WORK_SUFFIX:-}/folds" | wc -l)
printf '{"dataset": "%s", "seeds": "%s", "subjects": "%s", "par": %s, "folds_written": %s, "worker_failure": %s, "wall_s": %s, "code_commit": "%s"}\n' \
  "$DS" "$SEEDS" "$SUBJECTS" "$PAR" "$N" "$FAIL" "$(( $(date +%s) - T0 ))" "$CODE_COMMIT" > "$RUN_OUT/summary.json"
cat "$RUN_OUT/summary.json"
