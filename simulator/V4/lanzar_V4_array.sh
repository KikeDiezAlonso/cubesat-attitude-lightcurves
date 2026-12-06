#!/bin/bash
# =============================================================================
# Simulador V4: los 3 datasets de la revisión en paralelo (job array).
#
#   sbatch lanzar_V4_array.sh
#
# Se lanzan 30 trabajos (array 0-29). Cada uno recibe un número distinto en
# $SLURM_ARRAY_TASK_ID y con él decide qué dataset y qué trozo le toca:
#     dataset = TASK / 10   (0 = base, 1 = euler, 2 = ap1)
#     trozo   = TASK % 10   (0 ... 9)
# Cada trozo genera GRUPOS_TROZO grupos con la semilla SEMILLA_DATASET + trozo.
# Si un trabajo se corta (límite de tiempo, caída del nodo), basta con
# volver a lanzarlo: el simulador reanuda el .incomplete.h5 donde se quedó.
#   Relanzar solo el trabajo 13, por ejemplo:  sbatch --array=13 lanzar_V4_array.sh
# =============================================================================

#SBATCH --job-name=sim_V4
#SBATCH --partition=cpu   # adapt to your cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --array=0-29
#SBATCH --output=./cubesats_work/dataset04/logs/sim_V4_%A_%a.out
#SBATCH --error=./cubesats_work/dataset04/logs/sim_V4_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

# ---- Parámetros (se pueden cambiar con variables de entorno al lanzar) ----
GRUPOS_TROZO="${GRUPOS_TROZO:-2000}"     # 10 trozos x 2000 = 20000 grupos
N_TROZOS="${N_TROZOS:-10}"
VENTANA="${VENTANA:-300}"

PRESETS=(base euler ap1)
NOMBRES=(D-base D-euler D-ap1)
SEMILLAS=(12345 22345 32345)            # una semilla base distinta por dataset

ROOT="$CUBESATS_WORK/dataset04"
SCRIPT="$ROOT/simulation/Cubesat_sim_V4.py"
PYTHON="${PYTHON:-$(command -v python3)}"

TASK="${SLURM_ARRAY_TASK_ID:?Este script debe lanzarse con sbatch (job array)}"
IDX=$(( TASK / N_TROZOS ))
TROZO=$(( TASK % N_TROZOS ))
PRESET="${PRESETS[$IDX]}"
NOMBRE="${NOMBRES[$IDX]}"
SEED="${SEMILLAS[$IDX]}"

OUT_DIR="$ROOT/data/trozos/$NOMBRE"
SALIDA="$OUT_DIR/${NOMBRE}_trozo$(printf '%02d' "$TROZO")_${GRUPOS_TROZO}grupos.h5"

mkdir -p "$OUT_DIR" "$ROOT/logs"
cd "$ROOT/simulation"          # aquí están de421.bsp y cubesats_modernos.txt

# El simulador usa una sola CPU: evitamos que numpy abra hilos de más.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

[[ -x "$PYTHON" ]] || { echo "ERROR: no existe $PYTHON" >&2; exit 1; }
[[ -f "$SCRIPT" ]] || { echo "ERROR: no existe $SCRIPT" >&2; exit 1; }
if [[ -f "$SALIDA" ]]; then
    echo "[INFO] Ya existe $SALIDA: este trozo está terminado. No se hace nada."
    exit 0
fi

echo "======================================================================"
echo "SIMULACION V4 | job $SLURM_ARRAY_JOB_ID, tarea $TASK en $HOSTNAME"
echo "Dataset: $NOMBRE (preset $PRESET) | trozo $TROZO | semilla $SEED + $TROZO"
echo "Grupos: $GRUPOS_TROZO | ventana: $VENTANA s"
echo "Salida: $SALIDA"
echo "Inicio: $(date)"
echo "======================================================================"

"$PYTHON" -u "$SCRIPT" --preset "$PRESET" --n-grupos "$GRUPOS_TROZO" \
    --seed "$SEED" --trozo "$TROZO" --ventana "$VENTANA" --salida "$SALIDA"

echo "Fin: $(date)"
echo "[OK] TRABAJO TERMINADO"
