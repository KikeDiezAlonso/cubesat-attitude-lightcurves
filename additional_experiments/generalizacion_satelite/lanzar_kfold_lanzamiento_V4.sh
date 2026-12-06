#!/bin/bash
# =============================================================================
# Validación cruzada por lanzamiento (5 pliegues) sobre D-base_V4.h5 (R1.3, R3.6).
#
#   sbatch lanzar_kfold_lanzamiento_V4.sh
#
# Los 19 lanzamientos de D-base se reparten en 5 pliegues de tamaño parecido.
# En cada pliegue, sus lanzamientos son el test; la validación sale de los otros
# (~15 %) y el resto es entrenamiento. Cada lanzamiento cae en test una vez.
# Tarea = 3*pliegue + experimento  (0-14):
#   0 obs1 pl.0 | 1 obs2 pl.0 | 2 fusión pl.0 | 3 obs1 pl.1 | ... | 14 fusión pl.4
# Misma red y protocolo que el job 1956429 (300 ép., ES 20, RLR 7, semilla 12345).
# Resultados en dataset04/results/generalizacion_satelite/ (split-lanzamiento_kfold*).
# Si una tarea falla: borrar su carpeta a medias y  sbatch --array=7 lanzar_kfold_lanzamiento_V4.sh
# =============================================================================
#SBATCH --job-name=kfold_lz
#SBATCH --partition=gpu   # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0
#SBATCH --array=0-14
#SBATCH --output=./cubesats_work/dataset04/logs/kfold_lz_%A_%a.out
#SBATCH --error=./cubesats_work/dataset04/logs/kfold_lz_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

EXPERIMENTOS=(obs1 obs2 fusion_temprana)
NFOLDS=5

ROOT="$CUBESATS_WORK/dataset04"
SCRIPT="$ROOT/training/generalizacion_satelite/entrenar_generalizacion_V4.py"
PYTHON="${PYTHON:-$(command -v python3)}"

TASK="${SLURM_ARRAY_TASK_ID:?Lanzar con sbatch}"
FOLD=$(( TASK / 3 ))
EXP="${EXPERIMENTOS[$(( TASK % 3 ))]}"

export TF_CPP_MIN_LOG_LEVEL=1
export CNN_ROOT="$ROOT"
export CNN_H5="$ROOT/data/D-base_V4.h5"
export CNN_TLE="$ROOT/simulation/cubesats_modernos.txt"
export CNN_RESULTS="$ROOT/results/generalizacion_satelite"
export CNN_EXPERIMENT="$EXP" CNN_SPLIT=lanzamiento_kfold CNN_FOLD="$FOLD" CNN_NFOLDS="$NFOLDS"
export CNN_SEED=12345 CNN_EPOCHS=300

echo "======================================================================"
echo "K-FOLD LANZAMIENTO | tarea $TASK: $EXP | pliegue $FOLD de $NFOLDS"
echo "Job $SLURM_ARRAY_JOB_ID en $HOSTNAME | inicio $(date)"
echo "======================================================================"
[[ -f "$SCRIPT" ]] || { echo "ERROR: no existe $SCRIPT" >&2; exit 1; }
[[ -f "$CNN_H5" ]] || { echo "ERROR: no existe $CNN_H5" >&2; exit 1; }
[[ -f "$CNN_TLE" ]] || { echo "ERROR: no existe $CNN_TLE" >&2; exit 1; }
mkdir -p "$CNN_RESULTS"
cd "$ROOT"
"$PYTHON" -u "$SCRIPT"
echo "Fin: $(date)"
