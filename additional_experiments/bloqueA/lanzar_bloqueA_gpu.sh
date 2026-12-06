#!/bin/bash
# =============================================================================
# Bloque A: 18 reentrenos de la CNN sobre el HDF5 de 100 000 grupos (GPU).
#
#   sbatch lanzar_bloqueA_gpu.sh
#
# Cada tarea del array (0-17) lee su línea de la tabla TAREAS:
#   experimento  partición  semilla
# La red y el protocolo son los del artículo. Resultados en results/bloqueA/.
# Si una tarea falla, se relanza sola:  sbatch --array=7 lanzar_bloqueA_gpu.sh
# (antes hay que borrar su carpeta a medias en results/bloqueA/).
# =============================================================================
#SBATCH --job-name=bloqueA
#SBATCH --partition=gpu   # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0
#SBATCH --array=0-17
#SBATCH --output=./cubesats_work/dataset03/logs/bloqueA_%A_%a.out
#SBATCH --error=./cubesats_work/dataset03/logs/bloqueA_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

TAREAS=(
  # --- R1.2 / R3.5: semillas nuevas (la 12345 ya está en comparativa_300ep) ---
  "obs1               original  23456"
  "obs2               original  23456"
  "fusion_temprana    original  23456"
  "obs1               original  34567"
  "obs2               original  34567"
  "fusion_temprana    original  34567"
  # --- R3.5: particiones de grupos distintas ---
  "obs1               grupos_1  12345"
  "obs2               grupos_1  12345"
  "fusion_temprana    grupos_1  12345"
  "obs1               grupos_2  12345"
  "obs2               grupos_2  12345"
  "fusion_temprana    grupos_2  12345"
  # --- R1.3 / R3.6: partición por satélite ---
  "obs1               tle       12345"
  "obs2               tle       12345"
  "fusion_temprana    tle       12345"
  # --- R3.7: fusión tardía (dos ramas) ---
  "dos_ramas          original  12345"
  # --- R1.5 / R3.7: ablación de canales ---
  "fusion_solo_dm     original  12345"
  "fusion_solo_cosphi original  12345"
)

ROOT="$CUBESATS_WORK/dataset03"
SCRIPT="$ROOT/training/bloqueA/entrenar_bloqueA.py"
PYTHON="${PYTHON:-$(command -v python3)}"

TASK="${SLURM_ARRAY_TASK_ID:?Lanzar con sbatch}"
read -r EXP SPLIT SEED <<< "${TAREAS[$TASK]}"

export TF_CPP_MIN_LOG_LEVEL=1
export CNN_EXPERIMENT="$EXP" CNN_SPLIT="$SPLIT" CNN_SEED="$SEED" CNN_EPOCHS=300

echo "======================================================================"
echo "BLOQUE A | tarea $TASK: $EXP | partición $SPLIT | semilla $SEED"
echo "Job $SLURM_ARRAY_JOB_ID en $HOSTNAME | inicio $(date)"
echo "======================================================================"
[[ -x "$PYTHON" ]] || { echo "ERROR: no existe $PYTHON" >&2; exit 1; }
[[ -f "$SCRIPT" ]] || { echo "ERROR: no existe $SCRIPT" >&2; exit 1; }

cd "$ROOT"
"$PYTHON" -u "$SCRIPT"
echo "Fin: $(date)"
