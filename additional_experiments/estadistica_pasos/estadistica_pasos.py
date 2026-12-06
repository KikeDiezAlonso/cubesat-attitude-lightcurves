"""
Estadística de duración de pasos (respuesta a R3.2).

Para los 87 TLE de cubesats_modernos.txt, durante 10 días (12/05/2026 a
22/05/2026, en torno a la época de los TLE), calcula la duración de los
pasos por encima de una elevación mínima desde Obs1 y Obs2 (mismos sitios
que el simulador) y la de sus solapes simultáneos.

Uso: python estadistica_pasos.py   (en la carpeta con cubesats_modernos.txt)
"""
from skyfield.api import load, wgs84
import numpy as np

ts = load.timescale()
sats = load.tle_file("cubesats_modernos.txt")
o1 = wgs84.latlon(43.02, -5.90)
o2 = wgs84.latlon(43.60, 1.433056)
t0, t1 = ts.utc(2026, 5, 12), ts.utc(2026, 5, 22)
MU, RE = 398600.4418, 6378.137

for el in (10.0, 5.0):
    n1 = n1_600 = nsim = nsim300 = nsim600 = 0
    sats_600, alts_600 = set(), []
    for k, s in enumerate(sats):
        h = (MU / (s.model.no_kozai / 60.0) ** 2) ** (1 / 3) - RE
        iv = []
        for o in (o1, o2):
            te, ev = s.find_events(o, t0, t1, altitude_degrees=el)
            iv.append([(te[i].tt, te[i + 2].tt) for i in range(len(ev) - 2)
                       if ev[i] == 0 and ev[i + 1] == 1 and ev[i + 2] == 2])
        d1 = [(b - a) * 86400 for a, b in iv[0]]
        n1 += len(d1)
        c = sum(x >= 600 for x in d1)
        n1_600 += c
        if c:
            sats_600.add(k); alts_600.append(round(h))
        ds = [(min(b1, b2) - max(a1, a2)) * 86400 for a1, b1 in iv[0] for a2, b2 in iv[1]
              if min(b1, b2) > max(a1, a2)]
        nsim += len(ds); nsim300 += sum(x >= 300 for x in ds); nsim600 += sum(x >= 600 for x in ds)
    print(f"--- Elevación mínima {el:.0f}° ---")
    print(f"Pasos de Obs1: {n1}; con >= 600 s: {n1_600} ({100 * n1_600 / n1:.1f} %)")
    print(f"Satélites con algún paso >= 600 s desde Obs1: {len(sats_600)} de {len(sats)}; "
          f"alturas medias (km): {sorted(alts_600)}")
    print(f"Solapes simultáneos Obs1-Obs2: {nsim}; >= 300 s: {nsim300} ({100 * nsim300 / nsim:.1f} %); "
          f">= 600 s: {nsim600} ({100 * nsim600 / nsim:.1f} %)")
