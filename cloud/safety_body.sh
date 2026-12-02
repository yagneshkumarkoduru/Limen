# Body of the FaultBench safety re-run with the calibrated encoder (sourced by entry_safety_<dataset>.sh,
# which sets DS, K, SEEDS, CURVE (calibration-curve result JSON in this repo) and CG_TGZ (basename of the
# CertGuard `git archive` fetched with --data)).
source cloud/common.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2  # matches --threads 2 per worker
T0=$(date +%s)
if [ "$DS" = db5 ]; then
  unpack_db5; ROOT="$DB5_ROOT"
else
  fetch_grabmyo 1; ROOT="$RUN_DATA/grabmyo"
fi
python3 -m limen.faultbench.cache --dataset "$DS" --root "$ROOT" --out "$RUN_DATA/fbcache" --seeds $SEEDS \
  --workers "${CACHE_WORKERS:-$NPROC}" --rich
T_CACHE=$(( $(date +%s) - T0 ))
mkdir -p "$RUN_DATA/certguard" && tar xzf "$RUN_DATA/$CG_TGZ" -C "$RUN_DATA/certguard"
CG_COMMIT=$(python3 -c "import tarfile; print(tarfile.open('$RUN_DATA/$CG_TGZ').pax_headers.get('comment', 'unknown'))")
mkdir -p "$RUN_OUT/results"
OUT="$RUN_OUT/results/faultbench_${DS}_encoder_k${K}${OUT_SUFFIX:-}.json"
python3 "$RUN_DATA/certguard/experiments/run_faultbench.py" --limen-src "$PWD/src" --dataset "$DS" \
  --cache "$RUN_DATA/fbcache" --work "$RUN_OUT/fb_work" --out "$OUT" --seeds $SEEDS --shots 0 "$K" \
  --workers $(( NPROC / 2 )) --threads 2 --classifier encoder --adapt-configs "$CURVE" \
  --plugin "$RUN_DATA/certguard/experiments/faultbench_plugin.py:${PLUGIN_FN:-main}" --tag "encoder_k$K${OUT_SUFFIX:-}"
python3 - "$OUT" "$CODE_COMMIT" "$CG_COMMIT" <<'PY'
import json, sys
p, lc, cc = sys.argv[1:]
d = json.load(open(p))
d["environment"]["limen_faultbench_git_commit"] = lc
d["environment"]["certguard_git_commit"] = cc
d["environment"]["limen_faultbench_git_dirty"] = d["environment"]["certguard_git_dirty"] = False
json.dump(d, open(p, "w"), indent=1)
PY
printf '{"dataset": "%s", "k": %s, "cache_s": %s, "wall_s": %s, "limen_commit": "%s", "certguard_commit": "%s"}\n' \
  "$DS" "$K" "$T_CACHE" "$(( $(date +%s) - T0 ))" "$CODE_COMMIT" "$CG_COMMIT" > "$RUN_OUT/summary.json"
cat "$RUN_OUT/summary.json"
