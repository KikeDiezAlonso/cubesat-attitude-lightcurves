# Reproducing the results of the article

This document lists, for every table and figure of the article, the script that produces it, its inputs and outputs, and the order in which the scripts must be run.

The code is the code that was actually run. The only changes made for publication are: (i) the absolute paths of the computing cluster were replaced by a configurable working directory (`CUBESATS_WORK`; an `import os` was added where needed), (ii) the SLURM partition names were replaced by generic ones, and (iii) the scripts call the `python3` found in the `PATH` (or the one given in the variable `PYTHON`).

## 0. Set-up

```bash
pip install -r requirements.txt
bash setup_workdir.sh ../cubesats_work      # creates the folder layout and copies each script to its place
export CUBESATS_WORK=$(realpath ../cubesats_work)
cd ..                                        # submit every sbatch command from the folder that contains cubesats_work/
```

Layout created by `setup_workdir.sh` (all paths below are relative to `cubesats_work/`):

| Folder | Scripts copied there |
|---|---|
| `dataset03/simulation/` | `simulator/V3.1/*`, `data/cubesats_modernos.txt` |
| `dataset03/training/` | `training/entrenar_comparativa_V3_100000_300ep.py`, `training/lanzar_comparativa_V3_100000.sh` |
| `dataset03/training/bloqueA/` | `additional_experiments/bloqueA/*` |
| `dataset03/analysis/` | `training/reevaluar_checkpoint.py`, `training/lanzar_reevaluar_checkpoint.sh`, `estadistica_pasos/` |
| `dataset04/simulation/` | `simulator/V4/*`, `data/cubesats_modernos.txt` |
| `dataset04/training/bloqueC/`, `dataset04/training/generalizacion_satelite/` | the corresponding folders of `additional_experiments/` |
| `dataset04/analysis/{estratificacion,rechazos,sesgo_estacional}/` | the corresponding folders of `additional_experiments/` |

Each SLURM script writes its log to `dataset0X/logs/`. Without SLURM, a task of an array can be run as `SLURM_ARRAY_TASK_ID=<i> bash <script>.sh`.

Run times on CPU (TensorFlow 2.21): each training of the main experiments took 5–8 h; each training on the additional datasets, 15–75 min.

## 1. Main dataset (simulator V3.1) — Sections 2.1–2.9, Tables 1–3

| Step | Command | Input | Output |
|---|---|---|---|
| 1.1 | `sbatch dataset03/simulation/lanzar_simulacion_V3.1_incremental_100000_grupos.sh` | `cubesats_modernos.txt`, `de421.bsp` (downloaded by Skyfield) | `dataset03/data/cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5` (100 000 groups, 400 000 curves, 6.7 GB) |

Tables 1 (shapes) and 2 (stations) are the configuration of the simulator (`SimConfig` and shape list in the simulator). Table 3 (partition by groups, 70/15/15) is stored in the dataset `split` of the HDF5. The simulator can be stopped and relaunched: it resumes the `.incomplete.h5` file.

Note: simulator V3.1 takes the start time from the clock of the machine (`ts.now()`), so a new run gives a statistically equivalent but not identical dataset. This was corrected in V4 (Section 2.10).

## 2. Main experiments — Sections 2.11–2.12 and 3.2–3.5

| Step | Command | Output | Article |
|---|---|---|---|
| 2.1 | `sbatch dataset03/training/lanzar_comparativa_V3_100000.sh` (array 0–2: Obs1, Obs2, early fusion; seed 12345) | `dataset03/results/comparativa_300ep/cnn_V3_100000_<exp>_seed_12345_max300ep_es20_rlr7/` with `mejor.keras`, `preprocesado.npz`, `historial.csv`, `predicciones_test.npz`, `resultados.txt`, `matriz_confusion.txt`, `config.json` | Table 4 (architecture, defined in the script), Table 5 (training), Table 6 (test metrics), Fig. 5 (from `historial.csv`), Fig. 6 (from `matriz_confusion.txt`) |
| 2.2 | `sbatch dataset03/analysis/lanzar_reevaluar_checkpoint.sh` | `results/comparativa_300ep/reevaluacion_mejor_keras.txt` | Check that the published metrics are those of the saved best checkpoints (identical predictions) |
| 2.3 | `python3 dataset03/training/bloqueA/estadistica_R3m5.py` | `results/bloqueA/estadistica_R3m5.txt` | Table 7 (class-wise metrics with 95 % bootstrap intervals over groups; LVLH–inertial confusion, Section 3.5) |

The three trained models of step 2.1 are available in the Zenodo record, so steps 2.2 and 2.3 can be run without retraining.

## 3. Variability and alternative fusion strategies — Section 3.7, Table 9

| Step | Command | Output |
|---|---|---|
| 3.1 | `sbatch dataset03/training/bloqueA/lanzar_bloqueA_gpu.sh` (array 0–17: seeds 23456 and 34567, two other group partitions, partition by satellite, two-branch network, channel ablations) | `dataset03/results/bloqueA/*/` |
| 3.2 | `sbatch dataset03/training/bloqueA/lanzar_bloqueA_cpu.sh` (task 0 random forest, task 1 ensemble; run task 1 again after 3.1) | `results/bloqueA/random_forest_*`, `ensemble_*` |
| 3.3 | `python3 dataset03/training/bloqueA/estadistica_bloqueA.py` | `results/bloqueA/estadistica_bloqueA.txt`: Table 9 (mean ± s.d. over five runs, bootstrap intervals, clustered McNemar tests) |

## 4. Additional datasets (simulator V4) — Section 2.10

| Step | Command | Output |
|---|---|---|
| 4.1 | `sbatch dataset04/simulation/lanzar_V4_array.sh` (array 0–29: three datasets × ten pieces of 2000 groups; seeds 12345, 22345, 32345 + piece) | `dataset04/data/trozos/<D>/*.h5` |
| 4.2 | `sbatch dataset04/simulation/unir_trozos_V4.sh` | `dataset04/data/D-base_V4.h5`, `D-euler_V4.h5`, `D-ap1_V4.h5` (20 000 groups each; partition 70/15/15 by groups) |

Optional: `lanzar_V4_piloto.sh` produces the 100-group samples published on Zenodo; `test_regresion_V31.py` checks that the `base` preset reproduces the physics of V3.1 (copy the two simulators as `v31.py` and `v4.py` in the same folder before running it).

Selection statistics quoted in Sections 3.1 and 4.4 (run from `dataset04/`):

| Script | Output |
|---|---|
| `python3 analysis/rechazos/leer_rechazos_V4.py data/D-*_V4.h5` | Rejection causes (%) |
| `python3 analysis/rechazos/verificar_seleccion_euler.py data/D-*_V4.h5` | Selection of free-tumbling rates, shapes and optical parameters by the acceptance filter |
| `python3 analysis/sesgo_estacional/sesgo_estacional_V4.py data/D-*_V4.h5` and `sesgo_por_satelite_V4.py data/D-base_V4.h5 --tle simulation/cubesats_modernos.txt` | Seasonal and twilight distribution of the accepted groups |
| `python3 training/generalizacion_satelite/contar_pasos_V4.py` | Number of distinct satellites, launches and passes |
| `python3 ../dataset03/analysis/estadistica_pasos/estadistica_pasos.py` (run inside its folder) | Duration of single and simultaneous passes over the two stations |

## 5. Control experiments — Section 3.6, Table 8, Fig. 7

| Step | Command | Output |
|---|---|---|
| 5.1 | `sbatch dataset04/training/bloqueC/lanzar_bloqueC_V4.sh` (array 0–65: 22 cases × 3 seeds; the case list is in the header of the script) | `dataset04/results/bloqueC/*/` (including `_robustez.json`: clock offset and calibration errors) |
| 5.2 | `python3 dataset04/training/bloqueC/resumen_bloqueC_V4.py` | `results/bloqueC/resumen_bloqueC.txt`: Table 8 |
| 5.3 | `sbatch dataset04/analysis/estratificacion/lanzar_estratificacion.sh` (needs 2.1, 3.1 and 5.1) | `dataset0{4,3}/results/estratificacion/`: `ganancia_beta_V4.pdf` = Fig. 7, and the stratified tables by β, phase angle, magnitude and SNR |
| 5.4 | `python3 dataset04/analysis/estratificacion/composicion_beta.py` | Satellites and passes per β quintile |

## 6. Generalisation to unseen launches — Section 3.8, Table 10

| Step | Command | Output |
|---|---|---|
| 6.1 | `sbatch dataset04/training/generalizacion_satelite/lanzar_generalizacion_V4.sh` (array 0–8: partitions by groups, satellite and launch) | `dataset04/results/generalizacion_satelite/` |
| 6.2 | `sbatch dataset04/training/generalizacion_satelite/lanzar_kfold_lanzamiento_V4.sh` (array 0–14: five folds by launch × three experiments) | idem, folders `*split-lanzamiento_kfold*` |
| 6.3 | `sbatch dataset04/training/generalizacion_satelite/lanzar_kfold_pliegue4_semillas.sh` (fold 4 with two more seeds) | idem |
| 6.4 | `python3 dataset04/training/generalizacion_satelite/resumen_kfold_V4.py` | Table 10 |

`lanzar_controles_V4.sh` and `lanzar_diagnostico_V4.sh` (with `diagnostico_V4.py`) are the diagnostic runs that compare the main dataset with D-base (subsamples of 10 000 and 20 000 groups).

## 7. Schematic figures

`python3 figures/schematic_figures.py <output_folder>` draws Fig. 1 (forward model) and Fig. 3 (attitude frames). It uses no data. Fig. 2 (workflow diagram) and Fig. 4 (one paired group of light curves, read from the main HDF5) were drawn separately.

## Seeds

| Use | Seed |
|---|---|
| Main dataset (V3.1) | 12345 |
| D-base, D-euler, D-ap1 (V4) | 12345, 22345, 32345 (+ piece number) |
| Samples on Zenodo (V4 pilots, `lanzar_V4_piloto.sh`) | 99001, 99002, 99003 |
| Network initialisation and shuffling | 12345 (article); 23456 and 34567 (repetitions) |
| Noise in the control experiments | 4242 |
