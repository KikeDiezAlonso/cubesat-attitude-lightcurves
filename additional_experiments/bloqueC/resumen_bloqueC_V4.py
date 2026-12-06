"""
Resumen del bloque C (datasets V4). Lee results/bloqueC/*/..._resultados.txt y
_robustez.json y escribe tablas de media ± desviación entre semillas, agrupadas
por la pregunta del revisor a la que responden.

    python3 resumen_bloqueC_V4.py            (desde cualquier carpeta)

Salida en pantalla y en results/bloqueC/resumen_bloqueC.txt. Si faltan
entrenamientos, se indica cuántas semillas hay de cada caso (n).
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

DIR = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
    "CNN_RESULTS", os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset04/results/bloqueC"))

PAT = re.compile(r"^cnn_(D-\w+_V4)(?:_sub\d+grupos)?_(.+)_seed_(\d+)_max\d+ep")
filas = {}        # (dataset, variante) -> lista de dicts
for res in sorted(DIR.glob("cnn_*/*_resultados.txt")):
    m = PAT.match(res.parent.name)
    if not m or ".incompleto_" in res.parent.name:
        continue
    ds, var, seed = m.group(1), m.group(2), int(m.group(3))
    txt = res.read_text(encoding="utf-8")
    get = lambda k: float(re.search(rf"^{k}: (\S+)", txt, re.M).group(1))
    d = {"seed": seed, "acc": 100 * get("Test accuracy"), "f1": 100 * get("F1 macro"),
         "lvlh": 100 * get("Exactitud binaria LVLH vs inercial"),
         "mejor": get("Mejor epoca"), "min": get("Minutos de entrenamiento")}
    rob = res.with_name(res.name.replace("_resultados.txt", "_robustez.json"))
    if rob.exists():
        d["rob"] = json.loads(rob.read_text())
    filas.setdefault((ds, var), []).append(d)

lineas = []
out = lineas.append


def ms(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return "      —      "
    return f"{v.mean():6.2f} ± {v.std(ddof=1):4.2f}" if len(v) > 1 else f"{v.mean():6.2f}  (n=1) "


def fila(ds, var, etiqueta=None):
    L = filas.get((ds, var), [])
    out(f"  {etiqueta or var:<26s} n={len(L)}  acc {ms([d['acc'] for d in L])}  "
        f"F1 {ms([d['f1'] for d in L])}  LVLH-in {ms([d['lvlh'] for d in L])}  "
        f"mejor ép. {','.join(str(int(d['mejor'])) for d in L) or '—'}")


def media(ds, var, k="acc"):
    L = filas.get((ds, var), [])
    return np.mean([d[k] for d in L]) if L else np.nan


def dif(ds, a, b, texto):
    """Diferencia a − b emparejada por semilla (misma semilla de red)."""
    A = {d["seed"]: d["acc"] for d in filas.get((ds, a), [])}
    B = {d["seed"]: d["acc"] for d in filas.get((ds, b), [])}
    comunes = sorted(set(A) & set(B))
    out(f"  {texto:<44s} {ms([A[s] - B[s] for s in comunes])} puntos (n={len(comunes)})")


B = "D-base_V4"
out(f"RESUMEN BLOQUE C  ({DIR})")
out("Exactitud de test en %, media ± desviación entre semillas de la red.\n")

out("REFERENCIA (D-base, 300 s, ruido original)")
for v in ("obs1", "obs2", "fusion"):
    fila(B, v)

out("\nR3.1b  ¿Geometría o promediado de ruido?  (estaciones coincidentes)")
fila(B, "obs1"); fila(B, "coincidentes_obs1", "obs1 + obs1 (2 ruidos)"); fila(B, "fusion", "obs1 + obs2 (real)")
dif(B, "fusion", "obs1", "Ganancia de la fusión real (fusion − obs1)")
dif(B, "coincidentes_obs1", "obs1", "Ganancia del control (coinc. − obs1)")
dif(B, "fusion", "coincidentes_obs1", "Parte geométrica (fusion − coinc.)")

out("\nR3.2  ¿Segunda estación o ventana más larga?  (mismo nº de fotometrías)")
fila(B, "obs1", "1 estación × 300 s"); fila(B, "fusion_150", "2 estaciones × 150 s")
fila(B, "obs1_150", "1 estación × 150 s"); fila(B, "fusion", "2 estaciones × 300 s")
dif(B, "fusion_150", "obs1", "2×150 s − 1×300 s")

out("\nR3.3 / R1.5  ¿Filtra el ruido información de clase?")
fila(B, "fusion", "fusión, ruido original")
fila(B, "fusion_sinruido", "fusión, sin ruido")
fila(B, "fusion_sigma_distancia", "fusión, σ solo distancia")
fila(B, "fusion_sigma_constante", "fusión, σ constante")
fila(B, "obs1_sinruido", "obs1, sin ruido")
dif(B, "fusion_sinruido", "obs1_sinruido", "Ganancia de la fusión SIN ruido")

out("\nR1.5  Ablación de canales (fusión)")
fila(B, "fusion", "Δm + cos φ"); fila(B, "fusion_solo_dm", "solo Δm"); fila(B, "fusion_solo_cosphi", "solo cos φ")

out("\nR1.6  Sensibilidad al ruido (SNR_ref; 10 = dataset)")
out(f"  {'SNR_ref':<10s}{'obs1':>18s}{'fusión':>18s}{'fusión − obs1':>16s}")
for etq, o, fz in (("3", "obs1_snr3", "fusion_snr3"), ("10", "obs1", "fusion"),
                   ("30", "obs1_snr30", "fusion_snr30"), ("∞ (sin)", "obs1_sinruido", "fusion_sinruido")):
    a, b = media(B, o), media(B, fz)
    out(f"  {etq:<10s}{a:>18.2f}{b:>18.2f}{b - a:>16.2f}")

out("\nR3.4b  Clases más difíciles (D-euler: ω 0,5–5 °/s con exposición 1 s; D-ap1: apuntado 1° RMS)")
for ds in (B, "D-euler_V4", "D-ap1_V4"):
    out(f" {ds}")
    for v in ("obs1", "obs2", "fusion"):
        fila(ds, v)

out("\nR3.8  Robustez (modelo entrenado sin perturbar; test perturbado), exactitud %")
for v in ("obs1", "obs2", "fusion"):
    L = [d for d in filas.get((B, v), []) if "rob" in d]
    if not L:
        continue
    out(f" {v} (n={len(L)})")
    for k in L[0]["rob"]:
        out(f"  {k:<28s} {ms([100 * d['rob'][k]['accuracy'] for d in L])}   "
            f"LVLH-in {ms([100 * d['rob'][k]['lvlh_vs_inercial'] for d in L])}")

total = sum(len(v) for v in filas.values())
out(f"\nEntrenamientos leídos: {total} de 66. "
    f"Minutos totales: {sum(d['min'] for v in filas.values() for d in v):.0f}")

texto = "\n".join(lineas)
print(texto)
try:
    (DIR / "resumen_bloqueC.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {DIR / 'resumen_bloqueC.txt'}")
except OSError as e:
    print(f"(No se pudo guardar el resumen: {e})")
