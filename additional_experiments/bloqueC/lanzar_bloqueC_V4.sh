#!/bin/bash
# =============================================================================
# BLOQUE C: entrenamientos sobre los datasets V4 (partición por grupos del HDF5).
#
#   sbatch lanzar_bloqueC_V4.sh
#
# 22 casos × 3 semillas de la red = 66 tareas (array 0-65).
# Tarea = 22 × (nº de semilla) + caso. Primero corren los 22 casos con la
# semilla 12345 (resultado completo pronto), luego 23456 y luego 34567.
#
#  caso  dataset   variante                 revisor
#   0    D-base    obs1  (+ robustez R3.8)  referencia, R3.8
#   1    D-base    obs2  (+ robustez R3.8)  referencia, R3.8
#   2    D-base    fusion (+ robustez R3.8) referencia, R3.8
#   3    D-base    coincidentes_obs1        R3.1b
#   4    D-base    obs1_150                 R3.2
#   5    D-base    fusion_150               R3.2
#   6    D-base    obs1_sinruido            R3.3, R1.5
#   7    D-base    fusion_sinruido          R3.3, R1.5
#   8    D-base    fusion_sigma_distancia   R3.3
#   9    D-base    fusion_sigma_constante   R3.3
#  10    D-base    fusion_solo_dm           R1.5
#  11    D-base    fusion_solo_cosphi       R1.5
#  12    D-base    obs1_snr3                R1.6
#  13    D-base    fusion_snr3              R1.6
#  14    D-base    obs1_snr30               R1.6
#  15    D-base    fusion_snr30             R1.6
#  16-18 D-euler   obs1, obs2, fusion       R3.4b
#  19-21 D-ap1     obs1, obs2, fusion       R3.4b
#
# Relanzar es seguro: lo ya terminado no se repite. Para relanzar solo
# algunas tareas:  sbatch --array=5,27 lanzar_bloqueC_V4.sh
# Al final:  python3 resumen_bloqueC_V4.py
# =============================================================================
#SBATCH --job-name=bloqueC
#SBATCH --partition=gpu   # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0
#SBATCH --array=0-65
#SBATCH --output=./cubesats_work/dataset04/logs/bloqueC_%A_%a.out
#SBATCH --error=./cubesats_work/dataset04/logs/bloqueC_%A_%a.err

set -euo pipefail
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"

ROOT="$CUBESATS_WORK/dataset04"
SCRIPT="$ROOT/training/bloqueC/entrenar_bloqueC_V4.py"
PYTHON="${PYTHON:-$(command -v python3)}"

CASOS=(
  # dataset    variante                robustez
  "D-base     obs1                    1"
  "D-base     obs2                    1"
  "D-base     fusion                  1"
  "D-base     coincidentes_obs1       0"
  "D-base     obs1_150                0"
  "D-base     fusion_150              0"
  "D-base     obs1_sinruido           0"
  "D-base     fusion_sinruido         0"
  "D-base     fusion_sigma_distancia  0"
  "D-base     fusion_sigma_constante  0"
  "D-base     fusion_solo_dm          0"
  "D-base     fusion_solo_cosphi      0"
  "D-base     obs1_snr3               0"
  "D-base     fusion_snr3             0"
  "D-base     obs1_snr30              0"
  "D-base     fusion_snr30            0"
  "D-euler    obs1                    0"
  "D-euler    obs2                    0"
  "D-euler    fusion                  0"
  "D-ap1      obs1                    0"
  "D-ap1      obs2                    0"
  "D-ap1      fusion                  0"
)
SEMILLAS=(12345 23456 34567)

TASK="${SLURM_ARRAY_TASK_ID:?Lanzar con sbatch}"
NC=${#CASOS[@]}
SEED="${SEMILLAS[$(( TASK / NC ))]}"
read -r DS VAR ROB <<< "${CASOS[$(( TASK % NC ))]}"

export TF_CPP_MIN_LOG_LEVEL=1
export CNN_ROOT="$ROOT"
export CNN_H5="$ROOT/data/${DS}_V4.h5"
export CNN_RESULTS="$ROOT/results/bloqueC"
export CNN_VARIANTE="$VAR" CNN_SEED="$SEED" CNN_ROBUSTEZ="$ROB" CNN_EPOCHS=300

echo "======================================================================"
echo "BLOQUE C | tarea $TASK: ${DS} | $VAR | semilla $SEED | robustez $ROB"
echo "Job $SLURM_ARRAY_JOB_ID en $HOSTNAME | inicio $(date)"
echo "======================================================================"
[[ -f "$SCRIPT" ]] || { echo "ERROR: no existe $SCRIPT" >&2; exit 1; }
[[ -f "$CNN_H5" ]] || { echo "ERROR: no existe $CNN_H5" >&2; exit 1; }
mkdir -p "$CNN_RESULTS"
cd "$ROOT"
"$PYTHON" -u "$SCRIPT"
echo "Fin: $(date)"
