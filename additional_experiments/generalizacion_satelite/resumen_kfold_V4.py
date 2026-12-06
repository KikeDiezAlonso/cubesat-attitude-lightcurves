"""
Resumen de la validación cruzada por lanzamiento (5 pliegues) en D-base V4.

Uso:  python resumen_kfold_V4.py  [carpeta_resultados]
Lee las carpetas *split-lanzamiento_kfold*; por pliegue y experimento da la
exactitud, el F1 macro, el recall de cada modo, la exactitud LVLH-vs-inercial,
la mejor época y la composición del test; luego media ± desviación típica.
Al final, cuántos satélites y lanzamientos hay en cada dataset V4.
"""
import os
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset04")
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "generalizacion_satelite"
EXPS = ("obs1", "obs2", "fusion_temprana")
MODOS = ("free", "nadir", "sun", "inerc")


def dt(a):
    return float(np.std(a, ddof=1)) if len(a) > 1 else 0.0


filas = []
for d in sorted(RES.glob("*split-lanzamiento_kfold*")):
    zf = next(d.glob("*predicciones_test.npz"), None)
    cf = next(d.glob("*config.json"), None)
    hf = next(d.glob("*historial.csv"), None)
    if not (zf and cf and hf):
        print(f"(incompleto, se omite) {d.name}")
        continue
    z, cfg = np.load(zf, allow_pickle=True), json.load(open(cf))
    yt, yp = z["y_true"], z["y_pred"]
    M = np.zeros((4, 4), int)
    np.add.at(M, (yt, yp), 1)
    rec = np.diag(M) / np.maximum(M.sum(1), 1)
    prec = np.diag(M) / np.maximum(M.sum(0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    mb = np.isin(yt, [1, 3])
    vl = [float(r["val_loss"]) for r in csv.DictReader(open(hf))]
    filas.append(dict(exp=cfg["experimento"], fold=cfg["fold"], seed=cfg["seed"], acc=float(np.mean(yt == yp)),
                      f1=float(f1.mean()), rec=rec, lvlh=float(np.mean(yt[mb] == yp[mb])),
                      mejor=int(np.argmin(vl)) + 1, epocas=len(vl),
                      test=cfg["unidades_val_test"]["test"], n_test=len(yt),
                      frac=cfg["particion"]["test"]["fraccion_grupos"]))

todas = filas
filas = [f for f in todas if f["seed"] == 12345]     # tabla principal: semilla 12345

print("=" * 100)
print("VALIDACIÓN CRUZADA POR LANZAMIENTO - D-base V4")
print("=" * 100)
for e in EXPS:
    F = sorted((f for f in filas if f["exp"] == e), key=lambda f: f["fold"])
    if not F:
        continue
    print(f"\n### {e}")
    print("pl.  exact.  F1     " + "  ".join(f"{m:>6s}" for m in MODOS)
          + "  LVLH-in  mejor/ép.  test (curvas, % grupos, lanzamientos)")
    for f in F:
        print(f"{f['fold']:>3d}  {f['acc']:.3f}  {f['f1']:.3f}  " + "  ".join(f"{r:6.3f}" for r in f["rec"])
              + f"  {f['lvlh']:.3f}    {f['mejor']:>3d}/{f['epocas']:<3d}  "
                f"{f['n_test']}, {100 * f['frac']:.1f} %, {f['test']}")
    A = lambda k: np.array([f[k] for f in F])
    R = np.array([f["rec"] for f in F])
    print(f"media ± dt ({len(F)} pliegues): exactitud {A('acc').mean():.3f} ± {dt(A('acc')):.3f} | "
          f"F1 {A('f1').mean():.3f} ± {dt(A('f1')):.3f} | LVLH-in {A('lvlh').mean():.3f} ± {dt(A('lvlh')):.3f}")
    print("        recall por modo: " + "  ".join(f"{m} {R[:, i].mean():.3f}±{dt(R[:, i]):.3f}"
                                               for i, m in enumerate(MODOS)))
    w = A("n_test")
    print(f"        exactitud agregada (todas las curvas de test juntas): {np.sum(A('acc') * w) / w.sum():.3f}")

# Diferencia fusión - mejor observatorio, pliegue a pliegue (comparación emparejada)
por = {(f["exp"], f["fold"]): f["acc"] for f in filas}
folds = sorted({f["fold"] for f in filas})
dif = [por[("fusion_temprana", k)] - max(por[("obs1", k)], por[("obs2", k)])
       for k in folds if all((e, k) in por for e in EXPS)]
if dif:
    print(f"\nFusión menos el mejor observatorio, por pliegue: {[round(x, 3) for x in dif]} -> media {np.mean(dif):+.3f}")

# Pliegues repetidos con otras semillas
extra = sorted({f["fold"] for f in todas if f["seed"] != 12345})
for k in extra:
    print(f"\n### Pliegue {k} con varias semillas (exactitud | LVLH-in | mejor época)")
    for e in EXPS:
        F = sorted((f for f in todas if f["exp"] == e and f["fold"] == k), key=lambda f: f["seed"])
        acc = np.array([f["acc"] for f in F])
        print(f"  {e:<16s} " + "   ".join(f"s{f['seed']}: {f['acc']:.3f} | {f['lvlh']:.3f} | {f['mejor']}" for f in F)
              + f"   -> media {acc.mean():.3f} ± {dt(acc):.3f}")

print("\n" + "=" * 100 + "\nSATÉLITES Y LANZAMIENTOS POR DATASET\n" + "=" * 100)
tle = [l.rstrip("\n") for l in open(ROOT / "simulation" / "cubesats_modernos.txt", encoding="utf-8", errors="replace")]
lanz = {tle[i].strip(): tle[i + 1][9:14] for i in range(len(tle) - 2)
        if tle[i + 1].startswith("1 ") and tle[i + 2].startswith("2 ")}
print(f"cubesats_modernos.txt: {len(lanz)} satélites, {len(set(lanz.values()))} lanzamientos")
for n in ("D-base", "D-euler", "D-ap1"):
    p = ROOT / "data" / f"{n}_V4.h5"
    if p.exists():
        with h5py.File(p, "r") as f:
            s = {v.decode().strip() for v in f["satelite"][::4]}
        print(f"{n}: {len(s)} satélites, {len({lanz.get(x, '?') for x in s})} lanzamientos")
print("\n[OK]")
