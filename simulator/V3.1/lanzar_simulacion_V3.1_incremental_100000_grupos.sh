#!/bin/bash

#SBATCH --job-name=sim_V31_inc_100000
#SBATCH --partition=cpu   # adapt to your cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=./cubesats_work/dataset03/logs/sim_V31_inc_100000_%j.out
#SBATCH --error=./cubesats_work/dataset03/logs/sim_V31_inc_100000_%j.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

ROOT="$CUBESATS_WORK/dataset03"
SCRIPT="$ROOT/simulation/Cubesat_sim_aleat_V3.1_dos_observatorios_incremental_100000_grupos.py"
DATA_DIR="$ROOT/data"
LOG_DIR="$ROOT/logs"
PYTHON="${PYTHON:-$(command -v python3)}"

FINAL_H5="$DATA_DIR/cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5"
INCOMPLETE_H5="$DATA_DIR/cubesat_simdatasetV3_2obs_100000grupos_seed12345.incomplete.h5"

mkdir -p "$DATA_DIR" "$LOG_DIR"
cd "$ROOT/simulation"

CPUS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$CPUS"
export OPENBLAS_NUM_THREADS="$CPUS"
export MKL_NUM_THREADS="$CPUS"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: no existe el interprete: $PYTHON" >&2
    exit 1
fi

if [[ ! -f "$SCRIPT" ]]; then
    echo "ERROR: no existe el simulador: $SCRIPT" >&2
    exit 1
fi

if [[ -f "$FINAL_H5" ]]; then
    echo "ERROR: ya existe el HDF5 final: $FINAL_H5" >&2
    echo "No se sobrescribe automaticamente." >&2
    exit 1
fi

echo "========================================================================"
echo "SIMULACION V3.1 INCREMENTAL - 100000 GRUPOS"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodo: $HOSTNAME"
echo "Directorio: $(pwd)"
echo "CPUs: $CPUS"
echo "Python: $PYTHON"
echo "Script: $SCRIPT"
echo "HDF5 final: $FINAL_H5"
echo "HDF5 incompleto: $INCOMPLETE_H5"
echo "Fecha de inicio: $(date)"

"$PYTHON" -c "import numpy, scipy, h5py, skyfield; print('numpy:', numpy.__version__); print('scipy:', scipy.__version__); print('h5py:', h5py.__version__); print('skyfield:', skyfield.__version__)"

if [[ -f "$INCOMPLETE_H5" ]]; then
    echo "[INFO] Se ha encontrado un HDF5 incompleto. El simulador intentara reanudarlo."
else
    echo "[INFO] No existe HDF5 incompleto. Se iniciara una simulacion nueva."
fi

echo "========================================================================"

"$PYTHON" -u "$SCRIPT"

echo "========================================================================"
echo "Fecha de finalizacion: $(date)"
echo "[OK] JOB FINALIZADO"
echo "========================================================================"
