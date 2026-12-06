#!/bin/bash
# Diagnóstico (sin entrenar): sbatch lanzar_diagnostico_V4.sh  (~5-15 min)
#SBATCH --job-name=diag_V4
#SBATCH --partition=cpu   # adapt to your cluster
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=./cubesats_work/dataset04/logs/diag_V4_%j.out
#SBATCH --error=./cubesats_work/dataset04/logs/diag_V4_%j.err
set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"
ROOT="$CUBESATS_WORK/dataset04"
python3 -u "$ROOT/training/generalizacion_satelite/diagnostico_V4.py"
