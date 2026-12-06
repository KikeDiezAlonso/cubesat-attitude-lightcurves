"""
Diagnóstico de los entrenos de generalización en V4 (no entrena nada).

Parte 1. Compara los HDF5 V3 (100 000 grupos) y D-base V4: claves, orden de
         canales, estadísticas de cada canal, NaN, puntos en sombra, SNR,
         amplitud de Δm por clase y observatorio, geometría.
Parte 2. Para cada entreno de results/generalizacion_satelite (y el V3 del
         artículo): composición de val/test, curvas de aprendizaje
         (historial.csv), matriz de confusión y exactitud por satélite.

Uso:  python diagnostico_V4.py      (o con sbatch lanzar_diagnostico_V4.sh)
"""
import os
import csv
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

BASE = Path(os.environ.get("CUBESATS_WORK", "cubesats_work") + "")
DATASETS = {
    "V3": BASE / "dataset03/data/cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5",
    "V4": BASE / "dataset04/data/D-base_V4.h5",
}
RESULTADOS = [BASE / "dataset04/results/generalizacion_satelite",
              BASE / "dataset04/results/controles",
              BASE / "dataset03/results/comparativa_300ep"]
N_GRUPOS_MUESTRA = 5000          # grupos que se leen de cada HDF5 (rápido)
MODOS = ["free", "nadir", "sun", "inerc"]


def txt(a):
    return np.array([v.decode().strip() if isinstance(v, bytes) else str(v) for v in a])


def med(a):
    return float(np.nanmedian(a))


# =============================================================================
print("=" * 78 + "\nPARTE 1. DATASETS\n" + "=" * 78)
for nombre, p in DATASETS.items():
    print(f"\n### {nombre}: {p.name}")
    with h5py.File(p, "r") as f:
        n = f["X"].shape[0]
        g = n // 4
        paso = max(1, g // N_GRUPOS_MUESTRA)
        filas = np.sort(np.concatenate([np.arange(0, n, 4 * paso) + k for k in range(4)]))
        filas = filas[filas < n]
        X = f["X"][filas]                       # (m, 300, 4)
        y = f["y"][filas].astype(int)
        print("X:", f["X"].shape, "| filas leídas:", len(filas), "| channel_names:", txt(f["channel_names"][:]).tolist())
        print("modos:", txt(f["modos"][:]).tolist() if "modos" in f else "(no hay)")
        print("y global:", np.bincount(f["y"][:]).tolist(), "| split (curvas):",
              dict(Counter(txt(f["split"][:]))))
        print("NaN en X (muestra):", int(np.isnan(X).sum()), "| inf:", int(np.isinf(X).sum()))
        print("satélites:", len(set(txt(f["satelite"][:]))), "| attrs complete:", f.attrs.get("complete", "?"))
        for c, cn in enumerate(txt(f["channel_names"][:])):
            v = X[:, :, c]
            print(f"  canal {c} {cn:<16s} media {v.mean():+.4f}  std {v.std():.4f}  min {v.min():+.3f}  max {v.max():+.3f}")
        if "sunlit" in f:
            s = f["sunlit"][filas]
            print(f"  puntos en sombra: {100 * (~s).mean():.2f} % | curvas con alguno: {100 * (~s).any(1).mean():.1f} %")
        else:
            print("  (sin campo 'sunlit')")
        print("  Amplitud std(Δm) mediana por clase  [obs1 | obs2]:")
        for k in range(4):
            m = y == k
            print(f"    {MODOS[k]:<6s} {med(X[m, :, 0].std(1)):.3f} | {med(X[m, :, 2].std(1)):.3f}")
        # Parecido nadir-inercial dentro del mismo grupo (misma geometría)
        Xg = X.reshape(-1, 4, X.shape[1], 4)
        d = np.sqrt(np.mean((Xg[:, 1] - Xg[:, 3]) ** 2, axis=1))     # (grupos, canales)
        print(f"  RMS(nadir - inercial) en el mismo grupo, mediana: obs1 {med(d[:, 0]):.3f} | obs2 {med(d[:, 2]):.3f}")
        for campo, campo2 in (("snr", "snr_obs2"), ("altitude_deg", "altitude_obs2_deg"),
                              ("apparent_magnitude", "apparent_magnitude_obs2")):
            if campo in f and campo2 in f:
                print(f"  {campo:<20s} mediana obs1 {med(f[campo][filas[::4]]):.2f} | obs2 {med(f[campo2][filas[::4]]):.2f}")
        for c in (0, 2):
            a = np.abs(X[:, :, c])
            print(f"  canal {c}: puntos con |Δm| > 3: {100 * (a > 3).mean():.3f} % | curvas con alguno: "
                  f"{100 * (a > 3).any(1).mean():.1f} % | percentil 99 de max|Δm| por curva {np.percentile(a.max(1), 99):.2f}")
        for campo in ("snr", "snr_obs2"):
            if campo in f:
                sn = f[campo][filas[::4]]
                print(f"  {campo:<9s}: puntos con SNR < 10: {100 * (sn < 10).mean():.2f} % | con SNR < 3: {100 * (sn < 3).mean():.2f} %")
        for campo in ("cos_phi_min", "cos_phi_max", "cos_phi_min_obs2", "cos_phi_max_obs2",
                      "baseline_angle_mean_deg", "dist_min_m", "dist_min_obs2_m"):
            if campo in f:
                print(f"  {campo:<24s} mediana {med(f[campo][filas[::4]]):.3f}")
        if "t_start_utc" in f:
            meses = Counter(s[5:7] for s in txt(f["t_start_utc"][filas[::4]]))
            print("  meses:", dict(sorted(meses.items())))


# =============================================================================
print("\n" + "=" * 78 + "\nPARTE 2. ENTRENOS\n" + "=" * 78)
for raiz in RESULTADOS:
    if not raiz.exists():
        print(f"\n(no existe {raiz})")
        continue
    for d in sorted(x for x in raiz.iterdir() if x.is_dir()):
        print(f"\n### {raiz.name}/{d.name}")
        cfg_f = next(d.glob("*config.json"), None)
        if cfg_f:
            cfg = json.load(open(cfg_f))
            print("  partición:", json.dumps(cfg.get("particion", cfg.get("split_info", "?"))))
            if "unidades_val_test" in cfg:
                for k, v in cfg["unidades_val_test"].items():
                    print(f"  {k}: {len(v)} unidades -> {v}")
        pr = next(d.glob("*predicciones_test.npz"), None)
        if pr:
            z = np.load(pr, allow_pickle=True)
            print("  test por clase:", np.bincount(z["y_true"], minlength=4).tolist(),
                  "| exactitud", f"{np.mean(z['y_true'] == z['y_pred']):.4f}")
            if "satelite" in z:
                print("  test satélites distintos:", len(set(z["satelite"].tolist())))
        h = next(d.glob("*historial.csv"), None)
        if h:
            filas_h = list(csv.DictReader(open(h)))
            vl = np.array([float(r["val_loss"]) for r in filas_h])
            b = int(np.argmin(vl))
            def v(i, k):
                return float(filas_h[i][k])
            print(f"  épocas {len(filas_h)} | mejor {b + 1}: loss {v(b,'loss'):.3f} val_loss {vl[b]:.3f} "
                  f"acc {v(b,'accuracy'):.3f} val_acc {v(b,'val_accuracy'):.3f}")
            print(f"  última: loss {v(-1,'loss'):.3f} val_loss {vl[-1]:.3f} acc {v(-1,'accuracy'):.3f} "
                  f"val_acc {v(-1,'val_accuracy'):.3f}")
            hitos = sorted(set([0, 4, 9, 19, 49, 99, 149, 199, len(filas_h) - 1]) & set(range(len(filas_h))))
            print("  curva (ép: val_loss/val_acc/acc):",
                  "  ".join(f"{i + 1}:{vl[i]:.2f}/{v(i,'val_accuracy'):.2f}/{v(i,'accuracy'):.2f}" for i in hitos))
        mc = next(d.glob("*matriz_confusion.txt"), None)
        if mc:
            M = np.loadtxt(mc, dtype=int)
            print("  matriz (filas reales free/nadir/sun/inerc):")
            for k in range(4):
                print("    ", MODOS[k].ljust(6), M[k].tolist(), f"recall {M[k, k] / M[k].sum():.3f}")
        ps = next(d.glob("*exactitud_por_satelite.txt"), None)
        if ps:
            lin = [l.rstrip("\n").split("\t") for l in open(ps)][1:]
            acc = np.array([float(l[2]) for l in lin])
            peor = sorted(lin, key=lambda l: float(l[2]))[:5]
            print(f"  exactitud por satélite: min {acc.min():.3f} mediana {np.median(acc):.3f} max {acc.max():.3f}")
            print("  5 peores:", "; ".join(f"{l[0]} ({l[1]} curvas) {float(l[2]):.2f}" for l in peor))
print("\n[OK] DIAGNÓSTICO TERMINADO")
