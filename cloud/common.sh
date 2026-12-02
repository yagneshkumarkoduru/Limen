# Shared setup for the Limen calibration-curve cloud entries (sourced, LF endings).
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1
if ! python3 -c "import scipy, numpy, torch" 2>/dev/null; then
  # plain Ubuntu image: a venv avoids clashing with Debian-managed packages (typing_extensions)
  apt-get update -y >/dev/null; DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv python3-pip >/dev/null
  python3 -m venv /opt/venv
  . /opt/venv/bin/activate
  pip install --quiet numpy scipy torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
fi
python3 -c "import scipy" 2>/dev/null || pip install --quiet scipy
python3 -c "import sys, numpy, scipy, torch; print(sys.version.split()[0], numpy.__version__, scipy.__version__, torch.__version__, torch.cuda.is_available())"
NPROC=$(nproc)

fetch_grabmyo() {  # official PhysioNet open-data bucket (GRABMyo 1.1.0), sessions given as args
  local t0=$(date +%s)
  for s in "$@"; do
    aws s3 sync "s3://physionet-open/grabmyo/1.1.0/Session$s/" "$RUN_DATA/grabmyo/Session$s/" --no-sign-request --only-show-errors
  done
  echo "grabmyo sessions $* fetched in $(( $(date +%s) - t0 ))s, $(du -sh "$RUN_DATA/grabmyo" | cut -f1)"
}

unpack_db5() {
  tar xzf "$RUN_DATA/ninapro_db5.tgz" -C "$RUN_DATA"
  DB5_ROOT="$RUN_DATA/ninapro_db5/extracted"
}
# commit of the shipped code (git archive stores it in the pax header)
export CODE_COMMIT=$(python3 -c "import tarfile; print(tarfile.open('/opt/run/code.tgz').pax_headers.get('comment', 'unknown'))" 2>/dev/null || echo unknown)
echo "code commit $CODE_COMMIT"
