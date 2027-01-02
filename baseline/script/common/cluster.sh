#!/bin/bash
#SBATCH --partition=normal
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --job-name=synrxn-s3
#SBATCH --output=logs/%j.log
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONNOUSERSITE=1
export SYN_ROOT="${SYN_ROOT:-$PWD/../repo}"
export PYTHONPATH="$PWD/prod:$PWD/deps:$SYN_ROOT/baseline/script/common/review:$SYN_ROOT:${PYTHONPATH:-}"
PY="${PY:-$HOME/.conda/envs/synamp/bin/python}"
mkdir -p work
echo "c36005bc4af3548816db27b8b037114d2d28a408bf0f4d90c7510e00dcb0d7da  $SYN_ROOT/baseline/script/common/review/tasks.html" | sha256sum -c -
if [[ "$1" == prepare ]]; then
    for name in bh cernak uspto; do
        "$PY" -Bu "$SYN_ROOT/baseline/script/common/review/yield_benchmarks.py" prepare "$name" --jobs "$SLURM_CPUS_PER_TASK" --output-dir work
    done
else
    exec "$PY" -Bu "$@"
fi
