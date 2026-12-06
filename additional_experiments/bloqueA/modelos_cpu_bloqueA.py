"""
Bloque A, parte sin GPU (R3.7): random forest con rasgos sencillos y ensemble
de los modelos de una estación.

  MODO=rf        Random forest para obs1, obs2 y fusión (rasgos de las dos
                 estaciones concatenados), con la partición original del HDF5.
  MODO=ensemble  Promedia las probabilidades de los modelos Obs1 y Obs2 ya
                 entrenados (misma semilla y partición) y evalúa en test.
                 Busca todos los pares disponibles en comparativa_300ep y bloqueA.

Rasgos por estación (sobre Δm y cos φ, sin usar la etiqueta):
  Δm: desviación típica, rango 5-95 %, asimetría, curtosis, media y desviación
      de la primera diferencia, autocorrelación en desfases de 1, 2, 5, 10 y
      30 s, fracción de potencia espectral en 4 bandas (0-0,01, 0,01-0,05,
      0,05-0,15 y 0,15-0,5 Hz) y número de cruces por cero.
  cos φ: media, variación total (final - inicio) y desviación típica.
"""

import os
import json
import glob
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(os.environ.get("CNN_ROOT", os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset03"))
ARCHIVO_H5 = Path(os.environ.get(
    "CNN_H5", str(ROOT / "data" / "cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5")))
MODO = os.environ.get("MODO", "rf")
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
SALIDA = ROOT / "results" / "bloqueA"
MODOS = ["free_euler", "lvlh_nadir", "sun_pointing", "inertial_pointing"]


def metricas(y, p):
    M = np.zeros((4, 4), dtype=np.int64)
    np.add.at(M, (y, p), 1)
    f1 = []
    for c in range(4):
        pr = M[c, c] / M[:, c].sum() if M[:, c].sum() else 0.0
        rc = M[c, c] / M[c, :].sum() if M[c, :].sum() else 0.0
        f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    m = np.isin(y, [1, 3])
    return {"accuracy": float(np.mean(y == p)), "f1_macro": float(np.mean(f1)),
            "acc_lvlh_vs_inercial": float(np.mean(p[m] == y[m])), "matriz": M.tolist()}


# -----------------------------------------------------------------------------
# Rasgos
# -----------------------------------------------------------------------------

def rasgos_estacion(dm, cphi):
    """dm, cphi: (n, T). Devuelve (n, 19)."""
    n, T = dm.shape
    x = dm - dm.mean(axis=1, keepdims=True)
    sd = x.std(axis=1) + 1e-12
    z = x / sd[:, None]
    feats = [
        sd,
        np.percentile(dm, 95, axis=1) - np.percentile(dm, 5, axis=1),
        np.mean(z**3, axis=1),
        np.mean(z**4, axis=1),
    ]
    d1 = np.diff(dm, axis=1)
    feats += [np.mean(np.abs(d1), axis=1), d1.std(axis=1)]
    for lag in (1, 2, 5, 10, 30):
        feats.append(np.mean(z[:, :-lag] * z[:, lag:], axis=1))
    P = np.abs(np.fft.rfft(x, axis=1)) ** 2
    fr = np.fft.rfftfreq(T, d=1.0)
    Ptot = P[:, 1:].sum(axis=1) + 1e-12
    for lo, hi in ((0.0, 0.01), (0.01, 0.05), (0.05, 0.15), (0.15, 0.51)):
        m = (fr > lo) & (fr <= hi)
        feats.append(P[:, m].sum(axis=1) / Ptot)
    feats.append(np.sum(np.diff(np.sign(x), axis=1) != 0, axis=1).astype(float))
    feats += [cphi.mean(axis=1), cphi[:, -1] - cphi[:, 0], cphi.std(axis=1)]
    return np.column_stack(feats).astype(np.float32)


def modo_rf():
    from sklearn.ensemble import RandomForestClassifier
    with h5py.File(ARCHIVO_H5, "r") as f:
        y = f["y"][:].astype(np.int32)
        split = np.array([s.decode() for s in f["split"][:]])
        n = len(y)
        F1 = np.empty((n, 19), np.float32)
        F2 = np.empty((n, 19), np.float32)
        paso = 20000
        for i in range(0, n, paso):            # por bloques para no cargar todo X
            Xb = f["X"][i:i + paso].astype(np.float32)
            F1[i:i + paso] = rasgos_estacion(Xb[:, :, 0], Xb[:, :, 1])
            F2[i:i + paso] = rasgos_estacion(Xb[:, :, 2], Xb[:, :, 3])
            print(f"  rasgos {min(i + paso, n)}/{n}", flush=True)
    tr, te = split == "train", split == "test"
    resultados = {}
    for nombre, F in (("obs1", F1), ("obs2", F2), ("fusion", np.hstack([F1, F2]))):
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                    n_jobs=N_JOBS, random_state=12345)
        rf.fit(F[tr], y[tr])
        p = rf.predict(F[te]).astype(np.int32)
        resultados[nombre] = metricas(y[te], p)
        resultados[nombre]["n_rasgos"] = int(F.shape[1])
        print(nombre, {k: v for k, v in resultados[nombre].items() if k != "matriz"}, flush=True)
        np.savez(SALIDA / f"random_forest_{nombre}_predicciones_test.npz",
                 y_true=y[te], y_pred=p, probabilities=rf.predict_proba(F[te]).astype(np.float32),
                 test_index=np.flatnonzero(te))
    with open(SALIDA / "random_forest_resultados.json", "w") as fh:
        json.dump(resultados, fh, indent=2)


def modo_ensemble():
    """Empareja cada modelo obs1 con el obs2 de la misma semilla y partición."""
    pares = {}
    for p in glob.glob(str(ROOT / "results" / "**" / "cnn_*obs1*_predicciones_test.npz"), recursive=True):
        q = p.replace("obs1", "obs2")
        if os.path.exists(q):
            pares[p] = q
    resultados = {}
    for p, q in sorted(pares.items()):
        a, b = np.load(p, allow_pickle=True), np.load(q, allow_pickle=True)
        if not (np.array_equal(a["y_true"], b["y_true"]) and np.array_equal(a["group_id"], b["group_id"])):
            print("  [AVISO] test distinto, se salta:", p)
            continue
        y = a["y_true"]
        prom = (a["probabilities"] + b["probabilities"]) / 2
        prod = np.log(a["probabilities"] + 1e-12) + np.log(b["probabilities"] + 1e-12)
        nombre = Path(p).name.replace("_predicciones_test.npz", "").replace("obs1", "ensemble")
        resultados[nombre] = {
            "promedio": metricas(y, prom.argmax(1)),
            "producto": metricas(y, prod.argmax(1)),
            "obs1_solo": metricas(y, a["y_pred"]),
            "obs2_solo": metricas(y, b["y_pred"]),
        }
        print(nombre, "| promedio acc {:.4f} | producto acc {:.4f} | obs1 {:.4f} | obs2 {:.4f}".format(
            resultados[nombre]["promedio"]["accuracy"], resultados[nombre]["producto"]["accuracy"],
            resultados[nombre]["obs1_solo"]["accuracy"], resultados[nombre]["obs2_solo"]["accuracy"]))
    with open(SALIDA / "ensemble_resultados.json", "w") as fh:
        json.dump(resultados, fh, indent=2)


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    {"rf": modo_rf, "ensemble": modo_ensemble}[MODO]()
    print("[OK]", MODO)
