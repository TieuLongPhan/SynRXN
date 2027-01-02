#!/usr/bin/env bash
# Run from an environment with the pinned model and packages installed.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
export SYN_ROOT=$root
work=$1
device=$2
py=$(command -v python)
export PYTHONPATH="$here:$root/baseline/script/common"
export PYTHONHASHSEED=42 PYTHONNOUSERSITE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$work"
cd "$work"
"$py" -B "$here/test_mapping.py"
"$py" -B -c "from score import ensure_space; ensure_space()"
c++ -O3 -std=c++17 -shared -fPIC -o decode.so "$here/decode.cpp"

"$py" -Bu "$here/score.py" --wait --repeat 1 > score.log 2>&1 &
first=$!
"$py" -Bu "$here/score.py" --wait --repeat 2 > score-repeat.log 2>&1 &
second=$!
"$py" -Bu "$here/stereo.py" --wait > stereo.log 2>&1 &
stereo=$!
"$py" -Bu "$here/collect.py" --wait > collect.log 2>&1 &
collector=$!
trap 'kill "$first" "$second" "$stereo" "$collector" 2>/dev/null || true' EXIT
"$py" -Bu "$here/predict.py" --device "$device" > prediction.log 2>&1
wait "$first"
wait "$second"
wait "$stereo"
wait "$collector"
trap - EXIT
"$py" -Bu "$here/verify.py"
