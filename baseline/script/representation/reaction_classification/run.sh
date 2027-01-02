#!/bin/bash
# From the checkout root: bash baseline/script/representation/reaction_classification/run.sh /fresh/path/class16
set -euo pipefail
umask 077
scripts="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$scripts/../../../.." && pwd)"
out="${1:?Provide a fresh output directory for class16}"
mkdir -p "$out"
cd "$out"
if [[ -e work || -e results.json ]]; then
    echo "Use a fresh directory to avoid reusing earlier results." >&2
    exit 1
fi
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONNOUSERSITE=1
export PYTHONPATH="$repo/baseline/script/common/review:$repo:$scripts:$repo/baseline/script/common:${PYTHONPATH:-}"
export TRIALS="primary repeat 17 29 43"
unset SYN_FULL_ENCODER
run() {
    "${PY:-python3}" -c 'import shutil,sys; sys.exit("Less than 11 GiB free") if shutil.disk_usage(".").free < 11*1024**3 else None'
    local entry="$1"
    shift
    "${PY:-python3}" -Bu "$scripts/$entry" "$@"
}
tables=(72 73 74 75 76 77 78 79)
run checks16.py
run split16.py "${tables[@]}"
run features16.py "${tables[@]}"
run fit16.py 73 74 76 77 78 79
run independent16.py 72 75
run cluster16.py "${tables[@]}"
run score16.py
