#!/bin/bash
# =============================================================================
# Controles para diagnosticar la caída de exactitud en V4 (no son resultados
# para el artículo todavía).
#
#   sbatch lanzar_controles_V4.sh
#
#   0  V3 completo (100 000 grupos), fusión, partición del HDF5
#        -> debe dar ~97 % como en el artículo. Si no, hay un bug en el script.
#   1  V3 submuestreado a 20 000 grupos, fusión   } mismo tamaño que V4:
#   2  V3 submuestreado a 20 000 grupos, obs1     } separa "menos datos"
#   3  V3 submuestreado a 20 000 grupos, obs2     } de "geometría más variada"
#   4  V4 submuestreado a 10 000 grupos, fusión  -> ¿mejora V4 con más datos?
# Resultados en dataset04/results/controles/.
# =============================================================================
#SBATCH --job-name=ctrl_V4
#SBATCH --partition=gpu   # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0
#SBATCH --array=0-4
#SBATCH --output=./cubesats_work/dataset04/logs/ctrl_V4_%A_%a.out
#SBATCH --error=./cubesats_work/dataset04/logs/ctrl_V4_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

BASE="$CUBESATS_WORK"
V3="$BASE/dataset03/data/cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5"
V4="$BASE/dataset04/data/D-base_V4.h5"

TAREAS=(
  # dataset  experimento      max_grupos
  "$V3       fusion_temprana  0"
  "$V3       fusion_temprana  20000"
  "$V3       obs1             20000"
  "$V3       obs2             20000"
  "$V4       fusion_temprana  10000"
)

ROOT="$BASE/dataset04"
SCRIPT="$ROOT/training/generalizacion_satelite/entrenar_generalizacion_V4.py"
PYTHON="${PYTHON:-$(command -v python3)}"

TASK="${SLURM_ARRAY_TASK_ID:?Lanzar con sbatch}"
read -r H5 EXP MAXG <<< "${TAREAS[$TASK]}"

export TF_CPP_MIN_LOG_LEVEL=1
export CNN_ROOT="$ROOT" CNN_H5="$H5" CNN_RESULTS="$ROOT/results/controles"
export CNN_EXPERIMENT="$EXP" CNN_SPLIT=grupos CNN_MAX_GRUPOS="$MAXG" CNN_SEED=12345 CNN_EPOCHS=300

echo "CONTROL tarea $TASK: $(basename "$H5") | $EXP | max_grupos $MAXG | $HOSTNAME | $(date)"
[[ -f "$H5" ]] || { echo "ERROR: no existe $H5" >&2; exit 1; }
mkdir -p "$CNN_RESULTS"
cd "$ROOT"
"$PYTHON" -u "$SCRIPT"
echo "Fin: $(date)"
