#!/bin/bash
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --job-name=rxn93-class
set -euo pipefail
: "${SYN_ROOT:?Provide the SynRXN checkout directory}"
: "${PY:?Provide an absolute interpreter path with the S3 dependencies}"
exec bash "$SYN_ROOT/baseline/script/representation/reaction_classification/run.sh" "${1:?Provide a fresh class16 output directory}"
