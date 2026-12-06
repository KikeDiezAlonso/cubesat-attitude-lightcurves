"""
Cuenta los pasos distintos de los datasets V4 (R3.6: «report how many
distinct TLEs and passes are in the dataset»).

Un paso es el tránsito de un satélite sobre las estaciones. Varios grupos
pueden salir del mismo paso (ventanas de 300 s distintas dentro de él). Se
agrupan los grupos de cada satélite por el instante de inicio de la ventana
(t_start_tt_jd): dos grupos pertenecen al mismo paso si sus inicios están a
menos de 20 min (un paso dura como mucho ~15 min y el periodo orbital es de
~95 min, así que no hay ambigüedad).

El dataset principal (V3) no guarda el instante de cada grupo, así que en él
no se pueden contar los pasos.

Uso:  python contar_pasos_V4.py   [ficheros .h5 ...]
"""
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

DATA = Path(os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset04/data")
FICHEROS = [Path(p) for p in sys.argv[1:]] or [DATA / f"{n}_V4.h5" for n in ("D-base", "D-euler", "D-ap1")]
HUECO_DIAS = 20.0 / 1440.0          # 20 minutos

for p in FICHEROS:
    with h5py.File(p, "r") as f:
        sat = np.array([s.decode().strip() for s in f["satelite"][::4]])   # 1 por grupo
        t = f["t_start_tt_jd"][::4]
    grupos_por_paso = []
    pasos_por_sat = Counter()
    por_sat = defaultdict(list)
    for s, ti in zip(sat, t):
        por_sat[s].append(ti)
    for s, ts in por_sat.items():
        ts = np.sort(np.array(ts))
        cortes = np.flatnonzero(np.diff(ts) > HUECO_DIAS)
        tam = np.diff(np.concatenate(([0], cortes + 1, [len(ts)])))
        grupos_por_paso.extend(tam.tolist())
        pasos_por_sat[s] = len(tam)
    g = np.array(grupos_por_paso)
    print(f"== {p.name}")
    print(f"  grupos: {len(sat)} | satélites: {len(por_sat)} | pasos distintos: {len(g)}")
    print(f"  grupos por paso: media {g.mean():.2f}, mediana {np.median(g):.0f}, máx {g.max()} | "
          f"pasos con un solo grupo: {100 * np.mean(g == 1):.1f} %")
    print(f"  pasos por satélite: mín {min(pasos_por_sat.values())}, mediana "
          f"{int(np.median(list(pasos_por_sat.values())))}, máx {max(pasos_por_sat.values())}")
print("\n[OK]")
