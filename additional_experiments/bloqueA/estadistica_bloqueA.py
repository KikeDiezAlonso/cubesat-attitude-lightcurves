"""
Bloque A: incertidumbre y comparaciones pareadas (R1.2, R3.5, R3.7, R3.m5).

NO entrena nada. Lee las predicciones de test ya guardadas:
  results/comparativa_300ep/**/..._predicciones_test.npz   (modelos del artículo, semilla 12345)
  results/bloqueA/**/..._predicciones_test.npz             (semillas, particiones, dos ramas...)
  results/bloqueA/random_forest_*_predicciones_test.npz    (random forest)
y calcula:

  1. Exactitud, F1 macro y exactitud binaria LVLH/inercial de cada modelo, con
     intervalo de confianza del 95 % por BOOTSTRAP POR GRUPOS.
  2. Media ± desviación entre semillas (partición original) y entre particiones
     (semilla 12345).
  3. Comparaciones pareadas (mismo conjunto de test): diferencia de exactitud con
     IC 95 % por bootstrap por grupos, test de McNemar clásico y test de McNemar
     para datos agrupados (Durkalski et al. 2003), que tiene en cuenta que las
     cuatro curvas de un grupo comparten geometría y no son independientes.
  4. Comprueba qué entrenamientos del bloque A faltan (tarea 15 = dos_ramas) y
     en qué época pararon.

El ensemble (promedio de probabilidades de Obs1 y Obs2 con la misma semilla y
partición) se calcula aquí mismo; no hace falta relanzar el trabajo de CPU.

Uso (tarda menos de un minuto; no necesita GPU):
  python3 estadistica_bloqueA.py
Salida: results/bloqueA/estadistica_bloqueA.txt y .json
"""

import glob
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.stats import binom, chi2

ROOT = Path(os.environ.get("CNN_ROOT", os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset03"))
RES = ROOT / "results"
B = int(os.environ.get("N_BOOT", "2000"))
rng = np.random.default_rng(20261203)

lineas = []


def out(s=""):
    print(s, flush=True)
    lineas.append(s)


# =============================================================================
# 1. CARGA DE PREDICCIONES
# =============================================================================

runs = {}          # (experimento, particion, semilla) -> dict
origen = {}


def cargar(path, exp, split, seed):
    d = np.load(path, allow_pickle=True)
    runs[(exp, split, seed)] = {
        "y": d["y_true"].astype(int), "p": d["y_pred"].astype(int),
        "prob": d["probabilities"].astype(np.float64),
        "g": d["group_id"].astype(int) if "group_id" in d.files else None,
    }
    origen[(exp, split, seed)] = path


for p in glob.glob(str(RES / "comparativa_300ep" / "**" / "*_predicciones_test.npz"), recursive=True):
    m = re.search(r"cnn_V3_100000_(.+?)_seed_(\d+)", Path(p).name)
    if m:
        cargar(p, m.group(1), "original", int(m.group(2)))

for p in glob.glob(str(RES / "bloqueA" / "**" / "cnn_*_predicciones_test.npz"), recursive=True):
    m = re.search(r"cnn_V3_100000_(.+?)_split-(.+?)_seed_(\d+)", Path(p).name)
    if m:
        cargar(p, m.group(1), m.group(2), int(m.group(3)))

# Random forest (partición original): se le asignan los grupos del modelo del artículo.
ref = runs.get(("fusion_temprana", "original", 12345))
for nombre in ("obs1", "obs2", "fusion"):
    p = RES / "bloqueA" / f"random_forest_{nombre}_predicciones_test.npz"
    if p.exists() and ref is not None:
        d = np.load(p, allow_pickle=True)
        if np.array_equal(d["y_true"], ref["y"]):
            runs[(f"rf_{nombre}", "original", 12345)] = {
                "y": d["y_true"].astype(int), "p": d["y_pred"].astype(int),
                "prob": d["probabilities"].astype(np.float64), "g": ref["g"]}
            origen[(f"rf_{nombre}", "original", 12345)] = str(p)
        else:
            out(f"[AVISO] random forest {nombre}: el test no coincide con el del artículo; se omite.")

# Ensemble de Obs1 y Obs2 (promedio de probabilidades), para cada semilla y partición.
for (exp, split, seed) in list(runs):
    if exp == "obs1" and ("obs2", split, seed) in runs:
        a, b = runs[("obs1", split, seed)], runs[("obs2", split, seed)]
        if np.array_equal(a["y"], b["y"]) and np.array_equal(a["g"], b["g"]):
            prob = (a["prob"] + b["prob"]) / 2
            runs[("ensemble", split, seed)] = {"y": a["y"], "p": prob.argmax(1), "prob": prob, "g": a["g"]}
            origen[("ensemble", split, seed)] = "promedio obs1+obs2"

for k, r in runs.items():
    if r["g"] is None:
        raise ValueError(f"{k} no tiene group_id; no se puede hacer el bootstrap por grupos.")


# =============================================================================
# 2. MÉTRICAS Y BOOTSTRAP POR GRUPOS
# =============================================================================

def f1_macro(y, p):
    f = []
    for c in range(4):
        tp = np.sum((y == c) & (p == c))
        pr = tp / max(np.sum(p == c), 1)
        rc = tp / max(np.sum(y == c), 1)
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f))


def por_grupo(g, valores, mascara=None):
    """Suma por grupo de 'valores' y número de muestras por grupo (con máscara opcional)."""
    _, inv = np.unique(g, return_inverse=True)
    n = inv.max() + 1
    w = np.ones_like(valores, dtype=float) if mascara is None else mascara.astype(float)
    return (np.bincount(inv, weights=valores * w, minlength=n),
            np.bincount(inv, weights=w, minlength=n))


def bootstrap(num, den):
    """
    Bootstrap por grupos: se sortean G grupos CON REEMPLAZO entre los G del test
    (unos salen dos o tres veces y otros ninguna) y se recalcula la métrica.
    Repetido B veces, el 2,5 % y el 97,5 % de los valores dan el IC del 95 %.
    """
    G = len(num)
    vals = np.empty(B)
    for i in range(0, B, 200):
        k = min(200, B - i)
        R = rng.integers(0, G, size=(k, G))
        vals[i:i + k] = num[R].sum(1) / den[R].sum(1)
    return np.percentile(vals, [2.5, 97.5]), vals


def ic_exactitud(r, binaria=False):
    acierto = (r["y"] == r["p"]).astype(float)
    masc = np.isin(r["y"], [1, 3]) if binaria else None
    num, den = por_grupo(r["g"], acierto, masc)
    return bootstrap(num, den)[0]


def mcnemar(r1, r2):
    """A = r1, B = r2. b: A acierta y B falla; c: al revés."""
    a1, a2 = r1["y"] == r1["p"], r2["y"] == r2["p"]
    b, c = int(np.sum(a1 & ~a2)), int(np.sum(~a1 & a2))
    n = b + c
    p_exacto = float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))) if n else 1.0
    # McNemar para datos agrupados (Durkalski et al., Stat. Med. 22, 2417, 2003)
    _, inv = np.unique(r1["g"], return_inverse=True)
    dk = np.bincount(inv, weights=(a1 & ~a2).astype(float)) - np.bincount(inv, weights=(~a1 & a2).astype(float))
    x2 = float(dk.sum() ** 2 / np.sum(dk ** 2)) if np.sum(dk ** 2) else 0.0
    return b, c, p_exacto, x2, float(chi2.sf(x2, 1))


def comparar(k1, k2, etiqueta):
    r1, r2 = runs[k1], runs[k2]
    if not (np.array_equal(r1["y"], r2["y"]) and np.array_equal(r1["g"], r2["g"])):
        out(f"  [AVISO] {etiqueta}: conjuntos de test distintos; no se compara.")
        return None
    d = (r1["y"] == r1["p"]).astype(float) - (r2["y"] == r2["p"]).astype(float)
    num, den = por_grupo(r1["g"], d)
    ic, _ = bootstrap(num, den)
    masc = np.isin(r1["y"], [1, 3])
    numb, denb = por_grupo(r1["g"], d, masc)
    icb, _ = bootstrap(numb, denb)
    b, c, p_ex, x2, p_cl = mcnemar(r1, r2)
    res = {"delta_acc": 100 * d.mean(), "ic95": (100 * ic).tolist(),
           "delta_lvlh_inercial": 100 * d[masc].mean(), "ic95_lvlh_inercial": (100 * icb).tolist(),
           "b": b, "c": c, "p_mcnemar": p_ex, "chi2_agrupado": x2, "p_mcnemar_agrupado": p_cl}
    out(f"  {etiqueta:<34s} Δ = {res['delta_acc']:+6.2f} pp [{res['ic95'][0]:+.2f}, {res['ic95'][1]:+.2f}]"
        f" | LVLH/in Δ = {res['delta_lvlh_inercial']:+6.2f} [{res['ic95_lvlh_inercial'][0]:+.2f}, "
        f"{res['ic95_lvlh_inercial'][1]:+.2f}] | b={b} c={c} | p McNemar={p_ex:.1e}"
        f" | agrupado χ²={x2:.1f}, p={p_cl:.1e}")
    return res


# =============================================================================
# 3. INFORME
# =============================================================================

out("=" * 100)
out(f"BLOQUE A: incertidumbre y comparaciones pareadas  (bootstrap por grupos, B = {B})")
out("=" * 100)

# --- 3.0 Comprobación del bloque A (tarea 15 = dos_ramas) --------------------
esperadas = [("obs1", "original", 23456), ("obs2", "original", 23456), ("fusion_temprana", "original", 23456),
             ("obs1", "original", 34567), ("obs2", "original", 34567), ("fusion_temprana", "original", 34567),
             ("obs1", "grupos_1", 12345), ("obs2", "grupos_1", 12345), ("fusion_temprana", "grupos_1", 12345),
             ("obs1", "grupos_2", 12345), ("obs2", "grupos_2", 12345), ("fusion_temprana", "grupos_2", 12345),
             ("obs1", "tle", 12345), ("obs2", "tle", 12345), ("fusion_temprana", "tle", 12345),
             ("dos_ramas", "original", 12345), ("fusion_solo_dm", "original", 12345),
             ("fusion_solo_cosphi", "original", 12345)]
out("\n0. Estado de los 18 entrenamientos del bloque A")
for t, k in enumerate(esperadas):
    if k not in runs:
        out(f"  tarea {t:2d} {k}: FALTA (no hay predicciones de test)")
        continue
    txt = glob.glob(str(Path(origen[k]).parent / "*_resultados.txt"))
    ep = mejor = "?"
    if txt:
        s = open(txt[0], encoding="utf-8").read()
        m1, m2 = re.search(r"Epocas ejecutadas: (\d+)", s), re.search(r"Mejor epoca: (\d+)", s)
        ep, mejor = (m1.group(1) if m1 else "?"), (m2.group(1) if m2 else "?")
    out(f"  tarea {t:2d} {k}: OK | épocas {ep}, mejor {mejor}")

# --- 3.1 Todos los modelos ---------------------------------------------------
out("\n1. Cada modelo: exactitud [IC 95 % bootstrap por grupos], F1 macro, LVLH/inercial [IC 95 %]")
resumen = {}
for k in sorted(runs, key=lambda k: (k[1], k[2], k[0])):
    r = runs[k]
    acc = 100 * np.mean(r["y"] == r["p"])
    m = np.isin(r["y"], [1, 3])
    accb = 100 * np.mean(r["y"][m] == r["p"][m])
    ic, icb = 100 * ic_exactitud(r), 100 * ic_exactitud(r, binaria=True)
    f1 = 100 * f1_macro(r["y"], r["p"])
    ng = len(np.unique(r["g"]))
    resumen["|".join(map(str, k))] = {"acc": acc, "ic95": ic.tolist(), "f1_macro": f1,
                                      "lvlh_inercial": accb, "ic95_lvlh_inercial": icb.tolist(),
                                      "n_muestras": int(len(r["y"])), "n_grupos": int(ng)}
    out(f"  {k[0]:<19s} {k[1]:<9s} {k[2]:>5d} | acc {acc:6.2f} [{ic[0]:.2f}, {ic[1]:.2f}] | F1 {f1:6.2f}"
        f" | LVLH/in {accb:6.2f} [{icb[0]:.2f}, {icb[1]:.2f}] | {len(r['y'])} curvas, {ng} grupos")

# --- 3.2 Media ± desviación ----------------------------------------------------
def media_sd(claves, etiqueta):
    out(f"\n2. {etiqueta}")
    for exp in ("obs1", "obs2", "fusion_temprana", "ensemble"):
        v = [100 * np.mean(runs[k]["y"] == runs[k]["p"]) for k in claves(exp) if k in runs]
        vb = []
        for k in claves(exp):
            if k in runs:
                m = np.isin(runs[k]["y"], [1, 3])
                vb.append(100 * np.mean(runs[k]["y"][m] == runs[k]["p"][m]))
        if v:
            out(f"  {exp:<16s} n={len(v)} | acc {np.mean(v):6.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"
                f" (mín {min(v):.2f}, máx {max(v):.2f}) | LVLH/in {np.mean(vb):6.2f} ± "
                f"{np.std(vb, ddof=1) if len(vb) > 1 else 0:.2f}")
    # diferencias dentro de cada entrenamiento (misma semilla/partición)
    for a, b_ in (("fusion_temprana", "obs1"), ("fusion_temprana", "obs2"), ("obs2", "obs1"),
                  ("fusion_temprana", "ensemble")):
        dif = [100 * (np.mean(runs[ka]["y"] == runs[ka]["p"]) - np.mean(runs[kb]["y"] == runs[kb]["p"]))
               for ka, kb in zip(claves(a), claves(b_)) if ka in runs and kb in runs]
        if dif:
            out(f"  Δ {a} − {b_}: {np.mean(dif):+.2f} ± {np.std(dif, ddof=1) if len(dif) > 1 else 0:.2f} pp"
                f" (n={len(dif)}; valores {', '.join(f'{x:+.2f}' for x in dif)})")


SEMILLAS = (12345, 23456, 34567)
PARTICIONES = ("original", "grupos_1", "grupos_2")
media_sd(lambda e: [(e, "original", s) for s in SEMILLAS], "Entre semillas (partición original)")
media_sd(lambda e: [(e, p, 12345) for p in PARTICIONES], "Entre particiones por grupos (semilla 12345)")
media_sd(lambda e: [(e, "original", s) for s in SEMILLAS] + [(e, p, 12345) for p in PARTICIONES[1:]],
         "Las 5 combinaciones juntas (3 semillas + 2 particiones nuevas)")

# --- 3.3 Comparaciones pareadas ---------------------------------------------
out("\n3. Comparaciones pareadas en el mismo test (A − B). IC 95 % por bootstrap por grupos.")
out("   b = A acierta y B falla; c = al revés. «agrupado» = McNemar para datos agrupados (Durkalski).")
pareadas = {}
combos = [("original", s) for s in SEMILLAS] + [(p, 12345) for p in PARTICIONES[1:]] + [("tle", 12345)]
for split, seed in combos:
    out(f"\n  -- partición {split}, semilla {seed}")
    pares = [("fusion_temprana", "obs1"), ("fusion_temprana", "obs2"), ("obs2", "obs1"),
             ("fusion_temprana", "ensemble"), ("ensemble", "obs2")]
    if (split, seed) == ("original", 12345):
        pares += [("fusion_temprana", "dos_ramas"), ("dos_ramas", "obs2"), ("fusion_temprana", "rf_fusion"),
                  ("rf_fusion", "rf_obs2"), ("rf_obs2", "rf_obs1"),
                  ("fusion_temprana", "fusion_solo_dm"), ("fusion_temprana", "fusion_solo_cosphi")]
    for a, b_ in pares:
        ka, kb = (a, split, seed), (b_, split, seed)
        if ka in runs and kb in runs:
            res = comparar(ka, kb, f"{a} − {b_}")
            if res:
                pareadas[f"{split}|{seed}|{a}-{b_}"] = res

# --- Guardar -----------------------------------------------------------------
salida = RES / "bloqueA"
(salida / "estadistica_bloqueA.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
with open(salida / "estadistica_bloqueA.json", "w", encoding="utf-8") as fh:
    json.dump({"B": B, "modelos": resumen, "pareadas": pareadas}, fh, indent=2, ensure_ascii=False)
out(f"\nGuardado en {salida / 'estadistica_bloqueA.txt'} y .json")
out("[OK]")
