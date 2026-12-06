"""
¿El filtro de aceptación selecciona preferentemente ciertas rotaciones libres?

En cada grupo, el simulador sortea ω0 de la clase Euler con una distribución
conocida (la "previa"). Si el filtro fuera neutro con la rotación, los ω0 de
los grupos ACEPTADOS seguirían esa misma distribución. Si se aparta, el filtro
está quedándose con un tipo concreto de rotación (sesgo de selección).

También compara formas y parámetros ópticos aceptados con su sorteo uniforme
(estos afectan a las cuatro clases a la vez).

Uso (en dataset04/):
    python verificar_seleccion_euler.py data/D-base_V4.h5 data/D-euler_V4.h5 data/D-ap1_V4.h5
"""
import sys, json
import numpy as np, h5py
from scipy import stats

rng = np.random.default_rng(0)

def q(x):
    return " ".join(f"{v:7.3f}" for v in np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95]))

for fn in sys.argv[1:]:
    with h5py.File(fn, "r") as f:
        cfg = json.loads(f.attrs["config_json"])
        y = f["y"][:]
        e = y == 0
        w = f["euler_omega0_rad_s"][:][e].astype(float)
        forma = f["forma"][:][e]
        rho_d, rho_s, shin = f["rho_diff"][:][e], f["rho_spec"][:][e], f["shininess"][:][e]
    print("=" * 72); print(fn, f"| grupos Euler aceptados: {len(w)}")
    modo = cfg.get("euler_omega_modo", "componentes")
    norm = np.rad2deg(np.linalg.norm(w, axis=1))
    if modo == "componentes":
        a = cfg.get("euler_omega_comp_max_rad_s", 3.0)
        prev = rng.uniform(-a, a, size=(200000, 3))
        print(f"Previa: cada componente U(-{a}, {a}) rad/s")
        for k in range(3):
            ks = stats.kstest(w[:, k], "uniform", args=(-a, 2 * a))
            print(f"  ω{'xyz'[k]}: KS D = {ks.statistic:.4f}  p = {ks.pvalue:.3g}")
        prev_norm = np.rad2deg(np.linalg.norm(prev, axis=1))
    else:
        lo, hi = cfg["euler_omega_min_deg_s"], cfg["euler_omega_max_deg_s"]
        print(f"Previa: |ω| U({lo}, {hi}) °/s, dirección isótropa")
        ks = stats.kstest(norm, "uniform", args=(lo, hi - lo))
        print(f"  |ω|: KS D = {ks.statistic:.4f}  p = {ks.pvalue:.3g}")
        u = w / np.linalg.norm(w, axis=1, keepdims=True)
        for k in range(3):
            ks = stats.kstest(u[:, k], "uniform", args=(-1, 2))
            print(f"  dirección, componente {'xyz'[k]}: KS D = {ks.statistic:.4f}  p = {ks.pvalue:.3g}")
        prev_norm = rng.uniform(lo, hi, 200000)
    print(f"  |ω| (°/s) cuantiles 5/25/50/75/95 %  aceptados: {q(norm)}")
    print(f"                                       previa:    {q(prev_norm)}")
    CATS = {"forma": [b"1U", b"2U", b"3U", b"3U_alargado_Y", b"6U_aprox"],
            "rho_diff": [0.10, 0.25, 0.40], "rho_spec": [0.20, 0.50, 0.80], "shininess": [20, 80, 200]}
    for nombre, v in (("forma", forma), ("rho_diff", rho_d), ("rho_spec", rho_s), ("shininess", shin)):
        vals = CATS[nombre]
        cnt = np.array([np.sum(v == x) if nombre == "forma" else np.sum(np.isclose(v, x)) for x in vals])
        chi = stats.chisquare(cnt)
        frac = ", ".join(f"{(x.decode() if isinstance(x, bytes) else x)}: {100*c/cnt.sum():.1f} %"
                         for x, c in zip(vals, cnt))
        print(f"  {nombre:9s} (sorteo uniforme, {100/len(vals):.1f} % cada uno): {frac} | χ² p = {chi.pvalue:.3g}")
