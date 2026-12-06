#!/bin/bash
# =============================================================================
# Piloto del simulador V4: 100 grupos de cada dataset (array 0-2).
#
#   sbatch lanzar_V4_piloto.sh
#
#   tarea 0 -> base, tarea 1 -> euler, tarea 2 -> ap1
# Sirve para medir en el servidor el tiempo por grupo y los motivos de
# rechazo, y fijar con eso GRUPOS_TROZO y --time del array grande.
# Usa semillas distintas de las del array (99001-99003) para no reutilizar
# ninguna curva del piloto en los datasets definitivos.
# =============================================================================

#SBATCH --job-name=sim_V4_piloto
#SBATCH --partition=cpu   # adapt to your cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=./cubesats_work/dataset04/logs/piloto_V4_%A_%a.out
#SBATCH --error=./cubesats_work/dataset04/logs/piloto_V4_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

PRESETS=(base euler ap1)
SEMILLAS=(99001 99002 99003)
N_GRUPOS=100

ROOT="$CUBESATS_WORK/dataset04"
SCRIPT="$ROOT/simulation/Cubesat_sim_V4.py"
PYTHON="${PYTHON:-$(command -v python3)}"

TASK="${SLURM_ARRAY_TASK_ID:?Lanzar con sbatch}"
PRESET="${PRESETS[$TASK]}"
SALIDA="$ROOT/data/piloto/piloto_${PRESET}_${N_GRUPOS}grupos.h5"

mkdir -p "$ROOT/data/piloto" "$ROOT/logs"
cd "$ROOT/simulation"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ -f "$SALIDA" ]]; then
    echo "[INFO] Ya existe $SALIDA. No se hace nada."; exit 0
fi

echo "PILOTO V4 | preset $PRESET | $N_GRUPOS grupos | $HOSTNAME | $(date)"
"$PYTHON" -c "import numpy, scipy, h5py, skyfield, sgp4; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| h5py', h5py.__version__, '| skyfield', skyfield.__version__, '| sgp4', sgp4.__version__)"

INICIO=$(date +%s)
"$PYTHON" -u "$SCRIPT" --preset "$PRESET" --n-grupos "$N_GRUPOS" \
    --seed "${SEMILLAS[$TASK]}" --salida "$SALIDA"
FIN=$(date +%s)

echo "Tiempo total: $(( FIN - INICIO )) s  ->  $(( (FIN - INICIO) / N_GRUPOS )) s por grupo"
echo "[OK] PILOTO TERMINADO"
