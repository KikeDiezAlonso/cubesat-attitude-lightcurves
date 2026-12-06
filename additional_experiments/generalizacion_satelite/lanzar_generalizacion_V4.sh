#!/bin/bash
# =============================================================================
# Generalización a satélites no vistos (R1.3, R3.6) sobre D-base_V4.h5.
#
#   sbatch lanzar_generalizacion_V4.sh
#
# Cada tarea del array (0-8) lee su línea de la tabla TAREAS:
#   experimento  partición
#     grupos       partición 70/15/15 por grupos (referencia, como el artículo)
#     satelite     ningún satélite de val/test está en train
#     lanzamiento  ningún lanzamiento de val/test está en train (más estricto)
# Red y protocolo del artículo (300 ép., ES 20, RLR 7, semilla 12345).
# Resultados en dataset04/results/generalizacion_satelite/.
# Si una tarea falla: borrar su carpeta a medias y  sbatch --array=4 lanzar_generalizacion_V4.sh
# =============================================================================
#SBATCH --job-name=gen_sat
#SBATCH --partition=gpu   # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0
#SBATCH --array=0-8
#SBATCH --output=./cubesats_work/dataset04/logs/gen_sat_%A_%a.out
#SBATCH --error=./cubesats_work/dataset04/logs/gen_sat_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

TAREAS=(
  # --- (a) partición por grupos: referencia en V4 ---
  "obs1             grupos"
  "obs2             grupos"
  "fusion_temprana  grupos"
  # --- (b) partición por satélite ---
  "obs1             satelite"
  "obs2             satelite"
  "fusion_temprana  satelite"
  # --- (c) partición por lanzamiento (satélites del mismo lanzamiento ~ misma órbita) ---
  "obs1             lanzamiento"
  "obs2             lanzamiento"
  "fusion_temprana  lanzamiento"
)

ROOT="$CUBESATS_WORK/dataset04"
SCRIPT="$ROOT/training/generalizacion_satelite/entrenar_generalizacion_V4.py"
PYTHON="${PYTHON:-$(command -v python3)}"

TASK="${SLURM_ARRAY_TASK_ID:?Lanzar con sbatch}"
read -r EXP SPLIT <<< "${TAREAS[$TASK]}"

export TF_CPP_MIN_LOG_LEVEL=1
export CNN_ROOT="$ROOT"
export CNN_H5="$ROOT/data/D-base_V4.h5"
export CNN_TLE="$ROOT/simulation/cubesats_modernos.txt"
export CNN_RESULTS="$ROOT/results/generalizacion_satelite"
export CNN_EXPERIMENT="$EXP" CNN_SPLIT="$SPLIT" CNN_SEED=12345 CNN_EPOCHS=300

echo "======================================================================"
echo "GENERALIZACIÓN V4 | tarea $TASK: $EXP | partición $SPLIT"
echo "Job $SLURM_ARRAY_JOB_ID en $HOSTNAME | inicio $(date)"
echo "======================================================================"
[[ -x "$PYTHON" ]] || { echo "ERROR: no existe $PYTHON" >&2; exit 1; }
[[ -f "$SCRIPT" ]] || { echo "ERROR: no existe $SCRIPT" >&2; exit 1; }
[[ -f "$CNN_H5" ]] || { echo "ERROR: no existe $CNN_H5" >&2; exit 1; }
[[ -f "$CNN_TLE" ]] || { echo "ERROR: no existe $CNN_TLE" >&2; exit 1; }

mkdir -p "$CNN_RESULTS"
cd "$ROOT"
"$PYTHON" -u "$SCRIPT"
echo "Fin: $(date)"
