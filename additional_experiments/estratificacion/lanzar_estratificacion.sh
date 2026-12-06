#!/bin/bash
# R1.4 / R3.1a / R2.7: estratificación por β, fase, magnitud y SNR (sin entrenar, ~10-20 min).
#   sbatch lanzar_estratificacion.sh
# Hace primero D-base V4 (bloque C) y luego el dataset principal V3 (artículo).
#SBATCH --job-name=estratif
#SBATCH --partition=cpu   # adapt to your cluster
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=./cubesats_work/dataset04/logs/estratif_%j.out
#SBATCH --error=./cubesats_work/dataset04/logs/estratif_%j.err
export CUBESATS_WORK="${CUBESATS_WORK:-$PWD/cubesats_work}"
set -uo pipefail
PY="${PY:-$(command -v python3)}"
SCRIPT=$CUBESATS_WORK/dataset04/analysis/estratificacion/estratificar_geometria.py
echo "Inicio: $(date) en $HOSTNAME"
"$PY" -u "$SCRIPT" V4
echo; echo "----------------------------------------------------------------------"; echo
"$PY" -u "$SCRIPT" V3
echo "Fin: $(date)"
