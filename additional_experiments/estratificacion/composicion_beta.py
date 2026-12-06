"""
Composición de los quintiles de β en test: ¿cuántos satélites y pasos distintos hay
en cada intervalo? Comprueba si en V3 cada intervalo de β lo llenan unos pocos
satélites/pasos (lo que explicaría los saltos de Obs1 y Obs2), frente a D-base V4.
Solo lee escalares del HDF5 (1-2 min).

    python3 composicion_beta.py
"""
import numpy as np
import h5py

import os
BASE = os.environ.get("CUBESATS_BASE", os.environ.get("CUBESATS_WORK", "cubesats_work") + "")
H5 = {"V3": f"{BASE}/dataset03/data/cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5",
      "V4": f"{BASE}/dataset04/data/D-base_V4.h5"}
HUECO_PASO_DIAS = 30 / 1440      # grupos del mismo satélite separados < 30 min = mismo paso


def _txt(a):
    return np.array([v.decode("utf-8").strip() if isinstance(v, (bytes, np.bytes_)) else str(v).strip()
                     for v in a])


for conj, ruta in H5.items():
    with h5py.File(ruta, "r") as f:
        split = _txt(f["split"][:])
        g = f["grupo"][:]
        prim = np.flatnonzero(split == "test")
        prim = prim[np.unique(g[prim], return_index=True)[1]]       # una fila por grupo
        beta = f["baseline_angle_mean_deg"][:][prim]
        sat = _txt(f["satelite"][:][prim])
        t = None
        for k in ("t_start_tt_jd", "t_ref_tt_jd"):
            if k in f:
                t = f[k][:][prim]; break
        alt1 = 0.5 * (f["alt_min_deg"][:][prim] + f["alt_max_deg"][:][prim]) if "alt_min_deg" in f else None
        alt2 = (0.5 * (f["alt_min_obs2_deg"][:][prim] + f["alt_max_obs2_deg"][:][prim])
                if "alt_min_obs2_deg" in f else None)

    # identificador de paso: satélite + agrupación temporal
    paso = np.full(len(prim), -1)
    if t is not None:
        n = 0
        for s in np.unique(sat):
            i = np.flatnonzero(sat == s)
            i = i[np.argsort(t[i])]
            corte = np.r_[True, np.diff(t[i]) > HUECO_PASO_DIAS]
            paso[i] = n + np.cumsum(corte) - 1
            n += corte.sum()

    cortes = np.quantile(beta, np.linspace(0, 1, 6))
    b = np.clip(np.digitize(beta, cortes[1:-1]), 0, 4)
    print("=" * 96)
    print(f"{conj}: {len(prim)} grupos de test, {len(np.unique(sat))} satélites"
          + (f", {len(np.unique(paso))} pasos distintos" if t is not None else " (sin tiempos: no se cuentan pasos)"))
    print(f"{'intervalo β':>15s} {'grupos':>6s} {'sats':>5s} {'3 sats más frec. (%)':>21s} "
          f"{'pasos':>6s} {'10 pasos más frec. (%)':>23s} {'alt Obs1':>9s} {'alt Obs2':>9s}")
    for k in range(5):
        m = b == k
        _, cs = np.unique(sat[m], return_counts=True)
        top3 = 100 * np.sort(cs)[::-1][:3].sum() / m.sum()
        txt = f"[{cortes[k]:5.1f},{cortes[k + 1]:5.1f}] {m.sum():6d} {len(cs):5d} {top3:21.1f}"
        if t is not None:
            _, cp = np.unique(paso[m], return_counts=True)
            txt += f" {len(cp):6d} {100 * np.sort(cp)[::-1][:10].sum() / m.sum():23.1f}"
        else:
            txt += f" {'—':>6s} {'—':>23s}"
        txt += f" {np.mean(alt1[m]):9.1f}" if alt1 is not None else f" {'—':>9s}"
        txt += f" {np.mean(alt2[m]):9.1f}" if alt2 is not None else f" {'—':>9s}"
        print(txt)
        top = sorted(zip(cs, np.unique(sat[m])), reverse=True)[:3]
        print(f"{'':17s}principales: " + "; ".join(f"{s} {100 * c / m.sum():.0f} %" for c, s in top))
print("=" * 96)
