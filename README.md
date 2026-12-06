# CubeSat attitude modes from two-station synthetic light curves

Code accompanying the article

> *Classification of CubeSat Attitude Modes from Simultaneous Two-Station Synthetic Light Curves*, Mathematics (MDPI), 2026 (under review).

It contains the light-curve simulator, the one-dimensional convolutional neural network (1D-CNN) used to classify the attitude mode (free tumbling, inertial pointing, nadir/LVLH pointing and Sun pointing), and the scripts of the additional robustness and generalisation experiments.

An archived copy of this repository, the trained models and a sample of the synthetic HDF5 datasets are available on Zenodo: **DOI: [10.5281/zenodo.24901243](https://doi.org/10.5281/zenodo.24901243)**.

## Repository layout

| Folder | Content |
|---|---|
| `data/` | `cubesats_modernos.txt`: list of the 87 CubeSat TLEs used by the simulators (public TLEs, epoch May 2026). |
| `simulator/V3.1/` | Simulator that generated the main dataset of the article (100 000 groups, seed 12345) and its SLURM launch script. |
| `simulator/V4/` | Revised simulator (fixed reference epoch 2026-01-01 00:00 UTC, TLE re-epoching, seeded random instants over one year). It generated the additional datasets D-base, D-euler and D-ap1. Includes a regression test against V3.1. |
| `training/` | Training and evaluation of the three main experiments (Obs1, Obs2, early fusion; max. 300 epochs, early stopping 20, ReduceLROnPlateau 7), re-evaluation of the saved checkpoints and an example configuration file. |
| `additional_experiments/bloqueA/` | Repeated runs (three seeds, three group-wise partitions), two-branch network, random-forest baselines and ensemble; bootstrap confidence intervals by group and clustered McNemar test; per-class metrics. |
| `additional_experiments/bloqueC/` | Control experiments on the additional datasets (same-station duplicated noise, 2×150 s vs 1×300 s, noise models, single-channel ablations, SNR levels, clock offset and calibration errors). |
| `additional_experiments/generalizacion_satelite/` | Generalisation to unseen satellites and launches (group, satellite and launch partitions; five-fold cross-validation by launch). |
| `additional_experiments/estratificacion/` | Accuracy and fusion gain stratified by baseline angle β, phase angle, magnitude and SNR. |
| `additional_experiments/rechazos/`, `sesgo_estacional/`, `estadistica_pasos/` | Rejection statistics of the simulator, seasonal coverage and pass statistics. |
| `figures/` | Script of the schematic Figures 1 and 3. |

See **`REPRODUCIBILITY.md`** for the script that produces each table and figure, the order of execution and the seeds, and `setup_workdir.sh` to create the working directory.

Comments and variable names in the code are mostly in Spanish.

## Requirements

Python ≥ 3.11. See `requirements.txt`. The experiments were run with TensorFlow 2.21 (Keras 3) on CPU and scikit-learn 1.9.

The JPL DE421 ephemeris (`de421.bsp`) is downloaded automatically by Skyfield on the first run.

## Usage

```bash
pip install -r requirements.txt
bash setup_workdir.sh ../cubesats_work
export CUBESATS_WORK=$(realpath ../cubesats_work)
```

All scripts read and write under `CUBESATS_WORK`. The `.sh` files are SLURM scripts (adapt partitions, memory and time limits to your cluster); without SLURM, a task can be run as `SLURM_ARRAY_TASK_ID=<i> bash <script>.sh`. The step-by-step guide is in `REPRODUCIBILITY.md`.

## Licence

Code: MIT licence (see `LICENSE`). Data and trained models on Zenodo: CC BY 4.0.

## How to cite

Please cite the article above and the Zenodo record (DOI: [10.5281/zenodo.24901243](https://doi.org/10.5281/zenodo.24901243)).
