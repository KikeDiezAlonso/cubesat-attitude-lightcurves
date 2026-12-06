#!/bin/bash

#SBATCH --job-name=comp_V3_100k_300ep
#SBATCH --partition=gpu   # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0
#SBATCH --array=0-2
#SBATCH --output=./cubesats_work/dataset03/logs/comp_V3_100k_300ep_%A_%a.out
#SBATCH --error=./cubesats_work/dataset03/logs/comp_V3_100k_300ep_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

ROOT="$CUBESATS_WORK/dataset03"

SCRIPT="$ROOT/training/entrenar_comparativa_V3_100000_300ep.py"

PYTHON="${PYTHON:-$(command -v python3)}"

EXPERIMENTOS=(
    "obs1"
    "obs2"
    "fusion_temprana"
)

EXPERIMENTO="${EXPERIMENTOS[$SLURM_ARRAY_TASK_ID]}"

cd "$ROOT"

export TF_CPP_MIN_LOG_LEVEL=1
export CNN_EXPERIMENT="$EXPERIMENTO"
export CNN_SEED=12345
export CNN_EPOCHS=300

echo "========================================================================"
echo "COMPARATIVA CNN V3.1 - 100000 GRUPOS - MAXIMO 300 EPOCAS"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Array master: $SLURM_ARRAY_JOB_ID"
echo "Tarea: $SLURM_ARRAY_TASK_ID"
echo "Experimento: $EXPERIMENTO"
echo "Nodo: $HOSTNAME"
echo "Python: $PYTHON"
echo "Script: $SCRIPT"
echo "Inicio: $(date)"
echo "========================================================================"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: no existe o no es ejecutable Python: $PYTHON" >&2
    exit 1
fi

if [[ ! -f "$SCRIPT" ]]; then
    echo "ERROR: no existe el script: $SCRIPT" >&2
    exit 1
fi

"$PYTHON" -c "import h5py, tensorflow as tf; print('TensorFlow:', tf.__version__); print('h5py:', h5py.__version__); print('GPU:', tf.config.list_physical_devices('GPU'))"

"$PYTHON" -u "$SCRIPT"

echo "========================================================================"
echo "Fin: $(date)"
echo "[OK] EXPERIMENTO FINALIZADO: $EXPERIMENTO"
echo "========================================================================"