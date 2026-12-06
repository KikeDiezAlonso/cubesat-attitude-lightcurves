"""
R3.m5: intervalos de confianza para las tablas por clase (tablas 7 y 8 del manuscrito original).

NO entrena nada. Lee las predicciones de test ya guardadas de los tres modelos del
artículo (Obs1, Obs2 y fusión temprana, semilla 12345, partición original):
  results/comparativa_300ep/**/cnn_V3_100000_*_seed_12345_predicciones_test.npz
y calcula, para cada modo de actitud:
  - precisión, recall (sensibilidad) y F1, con IC del 95 % por BOOTSTRAP POR GRUPOS
    (se sortean con reemplazo los grupos del test, porque las cuatro curvas de un
    grupo comparten geometría y no son independientes);
  - las dos tasas de confusión LVLH -> inercial e inercial -> LVLH, con su IC.
Además, si existen, resume la variación entre las 5 ejecuciones del bloque A
(3 semillas + 2 particiones por grupos): media ± desviación del recall y F1 por clase.

Uso (menos de un minuto, sin GPU):
  python3 estadistica_R3m5.py
Salida: results/bloqueA/estadistica_R3m5.txt y .json
"""

import glob
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CNN_ROOT", os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset03"))
RES = ROOT / "results"
B = int(os.environ.get("N_BOOT", "2000"))
rng = np.random.default_rng(20261204)
CLASES = ["Euler libre", "LVLH nadir", "Sol", "Inercial"]   # 0, 1, 2, 3
EXPS = ["obs1", "obs2", "fusion_temprana"]

lineas = []


def out(s=""):
    print(s, flush=True)
    lineas.append(s)


def cargar(path):
    d = np.load(path, allow_pickle=True)
    if "group_id" not in d.files:
        raise ValueError(f"{path} no tiene group_id")
    return d["y_true"].astype(int), d["y_pred"].astype(int), d["group_id"].astype(int)


def metricas(cm):
    """cm[..., real, predicha] -> precisión, recall, F1 por clase y tasas LVLH<->inercial (en %)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    pr = tp / np.maximum(cm.sum(-2), 1)
    rc = tp / np.maximum(cm.sum(-1), 1)
    f1 = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0)
    l2i = cm[..., 1, 3] / np.maximum(cm[..., 1, :].sum(-1), 1)
    i2l = cm[..., 3, 1] / np.maximum(cm[..., 3, :].sum(-1), 1)
    return 100 * pr, 100 * rc, 100 * f1, 100 * l2i, 100 * i2l


def cm_por_grupo(y, p, g):
    _, inv = np.unique(g, return_inverse=True)
    G = inv.max() + 1
    cmg = np.zeros((G, 16))
    np.add.at(cmg, (inv, 4 * y + p), 1)
    return cmg


def bootstrap(cmg):
    """Sortea G grupos con reemplazo (pesos multinomiales) y recalcula las métricas B veces."""
    G = cmg.shape[0]
    res = []
    for i in range(0, B, 100):
        k = min(100, B - i)
        W = rng.multinomial(G, np.full(G, 1.0 / G), size=k)
        res.append((W @ cmg).reshape(k, 4, 4))
    cms = np.concatenate(res)
    return [np.percentile(m, [2.5, 97.5], axis=0) for m in metricas(cms)]


out("=" * 96)
out(f"R3.m5: métricas por clase con IC 95 % (bootstrap por grupos, B = {B})")
out("=" * 96)

resumen = {}
ref = None
# Localiza las predicciones igual que estadistica_bloqueA.py (por expresión regular sobre el nombre).
ARTICULO, BLOQUEA = {}, {}
for f in glob.glob(str(RES / "comparativa_300ep" / "**" / "*_predicciones_test.npz"), recursive=True):
    m = re.search(r"cnn_V3_100000_(.+?)_seed_(\d+)", Path(f).name)
    if m and int(m.group(2)) == 12345:
        ARTICULO[m.group(1)] = f
for f in glob.glob(str(RES / "bloqueA" / "**" / "cnn_*_predicciones_test.npz"), recursive=True):
    m = re.search(r"cnn_V3_100000_(.+?)_split-(.+?)_seed_(\d+)", Path(f).name)
    if m:
        BLOQUEA[(m.group(1), m.group(2), int(m.group(3)))] = f

for exp in EXPS:
    if exp not in ARTICULO:
        out(f"[FALTA] {exp}: no hay predicciones en comparativa_300ep (encontrados: {sorted(ARTICULO)})")
        continue
    fs = [ARTICULO[exp]]
    y, p, g = cargar(fs[0])
    if ref is None:
        ref = (y, g)
    elif not (np.array_equal(ref[0], y) and np.array_equal(ref[1], g)):
        out(f"[AVISO] {exp}: el conjunto de test no coincide con el de los otros modelos")
    cmg = cm_por_grupo(y, p, g)
    pr, rc, f1, l2i, i2l = metricas(cmg.sum(0).reshape(4, 4))
    ic_pr, ic_rc, ic_f1, ic_l2i, ic_i2l = bootstrap(cmg)
    out(f"\n{exp}  ({len(y)} curvas, {cmg.shape[0]} grupos)  [{fs[0]}]")
    out(f"  {'clase':<12s} {'precisión':>22s} {'recall':>22s} {'F1':>22s}")
    resumen[exp] = {}
    for c in range(4):
        def t(v, ic):
            return f"{v[c]:6.2f} [{ic[0][c]:6.2f},{ic[1][c]:6.2f}]"
        out(f"  {CLASES[c]:<12s} {t(pr, ic_pr):>22s} {t(rc, ic_rc):>22s} {t(f1, ic_f1):>22s}")
        resumen[exp][CLASES[c]] = {"precision": [pr[c], *ic_pr[:, c]], "recall": [rc[c], *ic_rc[:, c]],
                                   "f1": [f1[c], *ic_f1[:, c]]}
    out(f"  LVLH -> inercial: {l2i:5.2f} % [{ic_l2i[0]:.2f}, {ic_l2i[1]:.2f}]"
        f" | inercial -> LVLH: {i2l:5.2f} % [{ic_i2l[0]:.2f}, {ic_i2l[1]:.2f}]")
    resumen[exp]["lvlh_a_inercial"] = [float(l2i), *map(float, ic_l2i)]
    resumen[exp]["inercial_a_lvlh"] = [float(i2l), *map(float, ic_i2l)]

# --- Variación entre las 5 ejecuciones del bloque A ----------------------------
out("\nVariación entre ejecuciones (semillas 12345/23456/34567 + particiones grupos_1/grupos_2):")
out("  media ± desviación del recall y F1 por clase (%)")
var = {}
for exp in EXPS:
    fs = [ARTICULO[exp]] if exp in ARTICULO else []
    fs += [BLOQUEA[k] for k in [(exp, "original", 23456), (exp, "original", 34567),
                                (exp, "grupos_1", 12345), (exp, "grupos_2", 12345)] if k in BLOQUEA]
    rcs, f1s, l2is, i2ls = [], [], [], []
    for f in fs:
        y, p, g = cargar(f)
        cm = cm_por_grupo(y, p, g).sum(0).reshape(4, 4)
        _, rc, f1, l2i, i2l = metricas(cm)
        rcs.append(rc); f1s.append(f1); l2is.append(l2i); i2ls.append(i2l)
    if not rcs:
        continue
    rcs, f1s = np.array(rcs), np.array(f1s)
    sd = (lambda a: a.std(0, ddof=1)) if len(rcs) > 1 else (lambda a: np.zeros(a.shape[1:]))
    out(f"\n  {exp} (n = {len(rcs)})")
    for c in range(4):
        out(f"    {CLASES[c]:<12s} recall {rcs[:, c].mean():6.2f} ± {sd(rcs)[c]:.2f}"
            f" | F1 {f1s[:, c].mean():6.2f} ± {sd(f1s)[c]:.2f}")
    out(f"    LVLH -> inercial {np.mean(l2is):5.2f} ± {np.std(l2is, ddof=1) if len(l2is) > 1 else 0:.2f}"
        f" | inercial -> LVLH {np.mean(i2ls):5.2f} ± {np.std(i2ls, ddof=1) if len(i2ls) > 1 else 0:.2f}")
    var[exp] = {"n": len(rcs), "recall_media": rcs.mean(0).tolist(), "recall_sd": sd(rcs).tolist(),
                "f1_media": f1s.mean(0).tolist(), "f1_sd": sd(f1s).tolist(),
                "lvlh_a_inercial": [float(np.mean(l2is)), float(np.std(l2is, ddof=1)) if len(l2is) > 1 else 0.0],
                "inercial_a_lvlh": [float(np.mean(i2ls)), float(np.std(i2ls, ddof=1)) if len(i2ls) > 1 else 0.0]}

salida = RES / "bloqueA"
salida.mkdir(parents=True, exist_ok=True)
(salida / "estadistica_R3m5.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def a_float(o):
    if isinstance(o, dict):
        return {k: a_float(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [a_float(v) for v in o]
    return float(o)


with open(salida / "estadistica_R3m5.json", "w", encoding="utf-8") as fh:
    json.dump({"B": B, "modelos": a_float(resumen), "variacion": a_float(var)}, fh, indent=2, ensure_ascii=False)
out(f"\nGuardado en {salida / 'estadistica_R3m5.txt'} y .json")
out("[OK]")
