#!/bin/bash
# =============================================================================
# Une los 10 trozos de cada dataset cuando el array ha terminado.
#   sbatch unir_trozos_V4.sh          (o, con dependencia automática:
#   sbatch --dependency=afterok:<JOBID_DEL_ARRAY> unir_trozos_V4.sh)
# =============================================================================
#SBATCH --job-name=unir_V4
#SBATCH --partition=cpu   # adapt to your cluster
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=./cubesats_work/dataset04/logs/unir_V4_%j.out
#SBATCH --error=./cubesats_work/dataset04/logs/unir_V4_%j.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"
ROOT="$CUBESATS_WORK/dataset04"
PYTHON="${PYTHON:-$(command -v python3)}"

for NOMBRE in D-base D-euler D-ap1; do
    TROZOS=( "$ROOT/data/trozos/$NOMBRE/"*_trozo??_*grupos.h5 )
    SALIDA="$ROOT/data/${NOMBRE}_V4.h5"
    echo "== $NOMBRE: ${#TROZOS[@]} trozos -> $SALIDA"
    if [[ -f "$SALIDA" ]]; then echo "   ya existe, se salta"; continue; fi
    "$PYTHON" -u "$ROOT/simulation/unir_trozos_V4.py" --salida "$SALIDA" "${TROZOS[@]}"
done
echo "[OK] UNION TERMINADA"
