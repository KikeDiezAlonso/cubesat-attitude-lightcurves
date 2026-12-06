#!/bin/bash
# =============================================================================
# Repetición del PLIEGUE 4 de la validación cruzada por lanzamiento con dos
# semillas más (23456, 34567), para ver si el -6,6 de la fusión en ese pliegue
# (mejor época = 5) es un tropiezo del entrenamiento o algo sistemático.
#
#   sbatch lanzar_kfold_pliegue4_semillas.sh
#
# Tareas 0-5:  0 obs1 s23456 | 1 obs2 s23456 | 2 fusión s23456
#              3 obs1 s34567 | 4 obs2 s34567 | 5 fusión s34567
# Mismo pliegue (mismos lanzamientos en test y validación), misma red y protocolo.
# Después:  python3 resumen_kfold_V4.py
# =============================================================================
#SBATCH --job-name=kfold_pl4
#SBATCH --partition=gpu   # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0
#SBATCH --array=0-5
#SBATCH --output=./cubesats_work/dataset04/logs/kfold_pl4_%A_%a.out
#SBATCH --error=./cubesats_work/dataset04/logs/kfold_pl4_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

EXPERIMENTOS=(obs1 obs2 fusion_temprana)
NFOLDS=5

ROOT="$CUBESATS_WORK/dataset04"
SCRIPT="$ROOT/training/generalizacion_satelite/entrenar_generalizacion_V4.py"
PYTHON="${PYTHON:-$(command -v python3)}"

TASK="${SLURM_ARRAY_TASK_ID:?Lanzar con sbatch}"
SEMILLAS=(23456 34567)
FOLD=4
SEED="${SEMILLAS[$(( TASK / 3 ))]}"
EXP="${EXPERIMENTOS[$(( TASK % 3 ))]}"

export TF_CPP_MIN_LOG_LEVEL=1
export CNN_ROOT="$ROOT"
export CNN_H5="$ROOT/data/D-base_V4.h5"
export CNN_TLE="$ROOT/simulation/cubesats_modernos.txt"
export CNN_RESULTS="$ROOT/results/generalizacion_satelite"
export CNN_EXPERIMENT="$EXP" CNN_SPLIT=lanzamiento_kfold CNN_FOLD="$FOLD" CNN_NFOLDS="$NFOLDS"
export CNN_SEED="$SEED" CNN_EPOCHS=300

echo "======================================================================"
echo "K-FOLD LANZAMIENTO | tarea $TASK: $EXP | pliegue $FOLD de $NFOLDS | semilla $SEED"
echo "Job $SLURM_ARRAY_JOB_ID en $HOSTNAME | inicio $(date)"
echo "======================================================================"
[[ -f "$SCRIPT" ]] || { echo "ERROR: no existe $SCRIPT" >&2; exit 1; }
[[ -f "$CNN_H5" ]] || { echo "ERROR: no existe $CNN_H5" >&2; exit 1; }
[[ -f "$CNN_TLE" ]] || { echo "ERROR: no existe $CNN_TLE" >&2; exit 1; }
mkdir -p "$CNN_RESULTS"
cd "$ROOT"
"$PYTHON" -u "$SCRIPT"
echo "Fin: $(date)"
