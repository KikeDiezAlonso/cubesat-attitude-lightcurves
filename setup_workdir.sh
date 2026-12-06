#!/bin/bash
# Creates the working directory expected by the scripts and copies each script
# to the place where it was run.  Usage (from the repository root):
#     bash setup_workdir.sh [target]        (default target: ../cubesats_work)
# Then submit the SLURM scripts from the folder that CONTAINS cubesats_work/,
# or export CUBESATS_WORK=/absolute/path/to/cubesats_work.
set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
W="${1:-$REPO/../cubesats_work}"
mkdir -p "$W"; W="$(cd "$W" && pwd)"
for d in dataset03 dataset04; do mkdir -p "$W/$d"/{data,simulation,training,results,logs,analysis}; done
# Main dataset (simulator V3.1) and article models
cp "$REPO"/simulator/V3.1/* "$REPO"/data/cubesats_modernos.txt "$W/dataset03/simulation/"
cp "$REPO"/training/entrenar_comparativa_V3_100000_300ep.py "$REPO"/training/lanzar_comparativa_V3_100000.sh "$W/dataset03/training/"
cp "$REPO"/training/reevaluar_checkpoint.py "$REPO"/training/lanzar_reevaluar_checkpoint.sh "$W/dataset03/analysis/"
mkdir -p "$W/dataset03/training/bloqueA"; cp "$REPO"/additional_experiments/bloqueA/* "$W/dataset03/training/bloqueA/"
mkdir -p "$W/dataset03/analysis/estadistica_pasos"; cp "$REPO"/additional_experiments/estadistica_pasos/* "$REPO"/data/cubesats_modernos.txt "$W/dataset03/analysis/estadistica_pasos/"
# Additional datasets (simulator V4) and additional experiments
cp "$REPO"/simulator/V4/* "$REPO"/data/cubesats_modernos.txt "$W/dataset04/simulation/"
for d in bloqueC generalizacion_satelite; do mkdir -p "$W/dataset04/training/$d"; cp "$REPO"/additional_experiments/$d/* "$W/dataset04/training/$d/"; done
for d in estratificacion rechazos sesgo_estacional; do mkdir -p "$W/dataset04/analysis/$d"; cp "$REPO"/additional_experiments/$d/* "$W/dataset04/analysis/$d/"; done
echo "Working directory ready: $W"
echo "export CUBESATS_WORK=$W"
