# Body of a calibration-curve shard (sourced by entry_calib_<dataset>_<shard>.sh, which sets DS, SEEDS, SUBJECTS).
# Feature files come from the pilot run via --data-prefix ".../out/feats/<DS>" (lands in $RUN_DATA/<DS>).
source cloud/common.sh
T0=$(date +%s)
python3 -m limen.faultbench.calib_curve run --dataset "$DS" --feats "$RUN_DATA" --work "$RUN_OUT/curve_$DS" \
  --seeds $SEEDS --subjects $SUBJECTS
N=$(ls "$RUN_OUT/curve_$DS/folds" | wc -l)
printf '{"dataset": "%s", "seeds": "%s", "subjects": "%s", "folds_written": %s, "wall_s": %s, "code_commit": "%s"}\n' \
  "$DS" "$SEEDS" "$SUBJECTS" "$N" "$(( $(date +%s) - T0 ))" "$CODE_COMMIT" > "$RUN_OUT/summary.json"
cat "$RUN_OUT/summary.json"
