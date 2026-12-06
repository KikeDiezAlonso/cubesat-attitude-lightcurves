#!/bin/bash
#SBATCH --job-name=reeval_I1
#SBATCH --partition=gpu   # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=./cubesats_work/dataset03/logs/reeval_I1_%j.out
#SBATCH --error=./cubesats_work/dataset03/logs/reeval_I1_%j.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

ROOT="$CUBESATS_WORK/dataset03"
SCRIPT="$ROOT/analysis/reevaluar_checkpoint.py"
PYTHON="${PYTHON:-$(command -v python3)}"

cd "$ROOT"
export TF_CPP_MIN_LOG_LEVEL=1

echo "Job ID: $SLURM_JOB_ID   Nodo: $HOSTNAME   Inicio: $(date)"
"$PYTHON" -u "$SCRIPT"
echo "Fin: $(date)"
