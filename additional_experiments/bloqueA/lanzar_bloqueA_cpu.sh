#!/bin/bash
# =============================================================================
# Bloque A, parte sin GPU (R3.7).
#   sbatch lanzar_bloqueA_cpu.sh                     -> random forest (tarea 0)
#                                                       y ensemble (tarea 1)
# Cuando terminen los 18 entrenamientos de GPU, se repite solo el ensemble para
# incluir las semillas y particiones nuevas:
#   sbatch --array=1 lanzar_bloqueA_cpu.sh
# =============================================================================
#SBATCH --job-name=bloqueA_cpu
#SBATCH --partition=cpu   # adapt to your cluster
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=./cubesats_work/dataset03/logs/bloqueA_cpu_%A_%a.out
#SBATCH --error=./cubesats_work/dataset03/logs/bloqueA_cpu_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"
ROOT="$CUBESATS_WORK/dataset03"
SCRIPT="$ROOT/training/bloqueA/modelos_cpu_bloqueA.py"
PYTHON="${PYTHON:-$(command -v python3)}"
MODOS=(rf ensemble)
export MODO="${MODOS[${SLURM_ARRAY_TASK_ID:?Lanzar con sbatch}]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "BLOQUE A (CPU) | modo $MODO | $HOSTNAME | $(date)"
cd "$ROOT"
"$PYTHON" -u "$SCRIPT"
echo "Fin: $(date)"
