"""
R1.4 / R3.1a / R2.7: exactitud de test estratificada por separación angular β
entre observatorios, ángulo de fase, magnitud y SNR. NO entrena: usa las
predicciones de test ya guardadas (predicciones_test.npz) y las cruza con las
magnitudes geométricas del HDF5.

    python3 estratificar_geometria.py V4      (D-base V4, bloque C: obs1, obs2, fusión, control coincidente)
    python3 estratificar_geometria.py V3      (dataset principal del artículo: obs1, obs2, fusión; 3 semillas)

Salida en pantalla y en <dataset>/results/estratificacion/:
    estratificacion_<V>.txt   tablas
    estratificacion_<V>.csv   todas las cifras por intervalo
    estratificacion_<V>.png/.pdf, ganancia_beta_<V>.png/.pdf   figuras (si hay matplotlib)

Variables (todas por curva de test):
    β     baseline_angle_mean_deg: ángulo medio entre las dos visuales (Obs1 y Obs2 al satélite).
    fase  media de las dos estaciones de arccos(<cos φ>) sobre la ventana (canales 1 y 3 de X).
    mag   media de las dos estaciones de la magnitud aparente media de la curva.
    SNR   SNR de la estación más débil, SNR_ref·10^(-0.4 (m − m_ref)) con m = la mayor de las dos
          magnitudes medias. Es la fórmula del simulador.
Intervalos: quintiles de la variable en test. Para β y fase se cuentan por grupo (las 4 curvas
de un grupo comparten geometría).

Ganancias: fusión − Obs1, fusión − Obs2 y control − Obs1 (V4), emparejadas por semilla.
IC 95 %: bootstrap por grupos (pesos de Poisson, 1000 réplicas) sobre la media de las semillas.
Tendencia: pendiente (puntos por 10°) de la ganancia frente a la mediana de β de cada intervalo.
"""

import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

CONJ = (sys.argv[1] if len(sys.argv) > 1 else "V4").upper()
BASE = Path(os.environ.get("CUBESATS_BASE", os.environ.get("CUBESATS_WORK", "cubesats_work") + ""))
NBINS = 5
NBOOT = 1000
MODOS = ["free_euler", "lvlh_nadir", "sun_pointing", "inertial_pointing"]

if CONJ == "V4":
    ROOT = BASE / "dataset04"
    H5 = ROOT / "data" / "D-base_V4.h5"
    RB = ROOT / "results" / "bloqueC"
    VARIANTES = {
        "obs1": [RB.glob("cnn_D-base_V4_obs1_seed_*")],
        "obs2": [RB.glob("cnn_D-base_V4_obs2_seed_*")],
        "fusion": [RB.glob("cnn_D-base_V4_fusion_seed_*")],
        "control": [RB.glob("cnn_D-base_V4_coincidentes_obs1_seed_*")],
    }
elif CONJ == "V3":
    ROOT = BASE / "dataset03"
    H5 = ROOT / "data" / "cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5"
    RC, RA = ROOT / "results" / "comparativa_300ep", ROOT / "results" / "bloqueA"
    VARIANTES = {
        v: [RC.glob(f"cnn_V3_100000_{e}_seed_*"), RA.glob(f"cnn_V3_100000_{e}_split-original_seed_*")]
        for v, e in (("obs1", "obs1"), ("obs2", "obs2"), ("fusion", "fusion_temprana"))
    }
else:
    raise SystemExit("Uso: estratificar_geometria.py V4|V3")

OUT = ROOT / "results" / "estratificacion"
OUT.mkdir(parents=True, exist_ok=True)
lineas = []


def out(s=""):
    print(s)
    lineas.append(s)


def _txt(a):
    return np.array([v.decode("utf-8").strip() if isinstance(v, (bytes, np.bytes_)) else str(v).strip()
                     for v in a])


# -----------------------------------------------------------------------------
# 1. HDF5: etiquetas, grupos, partición y variables de estratificación
# -----------------------------------------------------------------------------
with h5py.File(H5, "r") as f:
    y = f["y"][:].astype(np.int32)
    grupo = f["grupo"][:].astype(np.int64)
    split = _txt(f["split"][:])
    ti = np.flatnonzero(split == "test")
    faltan = [k for k in ("baseline_angle_mean_deg", "apparent_mag_mean", "apparent_mag_mean_obs2")
              if k not in f]
    if faltan:
        raise SystemExit(f"El HDF5 no tiene {faltan}; no se puede estratificar.")
    beta = f["baseline_angle_mean_deg"][:][ti].astype(np.float64)
    m1 = f["apparent_mag_mean"][:][ti].astype(np.float64)
    m2 = f["apparent_mag_mean_obs2"][:][ti].astype(np.float64)
    try:
        cfg = json.loads(f.attrs["config_json"])
    except Exception:
        cfg = json.loads(f["config_json"][()])
    snr_ref = float(cfg.get("snr_referencia", 10.0))
    m_ref = float(cfg.get("magnitud_referencia_snr", 14.0))
    # cos φ medio de cada estación (canales 1 y 3 de X), leyendo por bloques
    cphi = np.empty((len(ti), 2))
    N, B = f["X"].shape[0], 20000
    for a in range(0, N, B):
        sel = ti[(ti >= a) & (ti < a + B)]
        if sel.size:
            blo = f["X"][a:a + B, :, :]
            cphi[np.searchsorted(ti, sel)] = blo[sel - a][:, :, [1, 3]].mean(axis=1)

y_t, g_t = y[ti], grupo[ti]
fase = 0.5 * (np.degrees(np.arccos(np.clip(cphi[:, 0], -1, 1))) +
              np.degrees(np.arccos(np.clip(cphi[:, 1], -1, 1))))
mag = 0.5 * (m1 + m2)
snr = snr_ref * 10 ** (-0.4 * (np.maximum(m1, m2) - m_ref))
VARS = {"beta": (beta, "β (°)", True), "fase": (fase, "fase (°)", True),
        "mag": (mag, "magnitud", False), "snr": (snr, "SNR (estación débil)", False)}

# -----------------------------------------------------------------------------
# 2. Predicciones: acierto por curva de test, por variante y semilla
# -----------------------------------------------------------------------------
acierto = {}      # variante -> {semilla: vector bool}
for v, globs in VARIANTES.items():
    for d in sorted(p for gl in globs for p in gl):
        if not d.is_dir() or ".incompleto_" in d.name:
            continue
        npz = sorted(d.glob("*predicciones_test.npz"))
        if not npz:
            continue
        P = np.load(npz[0], allow_pickle=True)
        idx = P["test_index"] if "test_index" in P.files else ti
        ok = (len(idx) == len(ti) and np.array_equal(idx, ti) and np.array_equal(P["y_true"], y_t)
              and ("group_id" not in P.files or np.array_equal(P["group_id"], g_t)))
        if not ok:
            out(f"AVISO: {d.name} no casa con el test del HDF5; se descarta.")
            continue
        semilla = int(d.name.split("_seed_")[1].split("_")[0])
        acierto.setdefault(v, {})[semilla] = P["y_pred"].astype(np.int32) == y_t
VARIANTES = [v for v in VARIANTES if v in acierto]
if not {"obs1", "fusion"} <= set(VARIANTES):
    raise SystemExit("Faltan predicciones de obs1 o fusión.")

out("=" * 100)
out(f"ESTRATIFICACIÓN POR GEOMETRÍA ({CONJ})  |  HDF5: {H5.name}")
out(f"Test: {len(ti)} curvas, {len(np.unique(g_t))} grupos")
for v in VARIANTES:
    out(f"  {v:8s} semillas {sorted(acierto[v])}  acc global "
        + ", ".join(f"{100 * a.mean():.2f}" for a in acierto[v].values()))
out("=" * 100)

# -----------------------------------------------------------------------------
# 3. Bootstrap por grupos (pesos de Poisson)
# -----------------------------------------------------------------------------
gu, ginv = np.unique(g_t, return_inverse=True)
rng = np.random.default_rng(2026)
Wg = rng.poisson(1.0, size=(NBOOT, len(gu))).astype(np.float32)
media_sem = {v: np.mean([a.astype(np.float32) for a in acierto[v].values()], axis=0) for v in VARIANTES}
es_lvlh_in = np.isin(y_t, [1, 3])


def acc_seeds(v, m):
    return np.array([100 * a[m].mean() for a in acierto[v].values()])


def ganancia_seeds(va, vb, m):
    """va − vb emparejado por semilla (si no coinciden, diferencia de medias)."""
    comunes = sorted(set(acierto[va]) & set(acierto[vb]))
    if comunes:
        return np.array([100 * (acierto[va][s][m].mean() - acierto[vb][s][m].mean()) for s in comunes])
    return np.array([acc_seeds(va, m).mean() - acc_seeds(vb, m).mean()])


def ms(x):
    return f"{x.mean():6.2f} ± {x.std(ddof=1):4.2f}" if len(x) > 1 else f"{x.mean():6.2f}       "


PARES = [("fusion", "obs1"), ("fusion", "obs2")] + ([("control", "obs1")] if "control" in VARIANTES else [])
PARES = [p for p in PARES if p[0] in VARIANTES and p[1] in VARIANTES]
filas_csv = []
resumen_tend = {}

for clave, (x, nombre, por_grupo) in VARS.items():
    # cortes por cuantiles (por grupo si la variable es de grupo)
    if por_grupo:
        xg = np.zeros(len(gu)); xg[ginv] = x
        cortes = np.quantile(xg, np.linspace(0, 1, NBINS + 1))
    else:
        cortes = np.quantile(x, np.linspace(0, 1, NBINS + 1))
    b = np.clip(np.digitize(x, cortes[1:-1]), 0, NBINS - 1)
    centro = np.array([np.median(x[b == k]) for k in range(NBINS)])

    out(f"\n### {nombre}: quintiles   (acc % media ± desv. entre semillas; LVLH-in = exactitud nadir/inercial)")
    cab = f"  {'intervalo':>17s} {'curvas':>6s}"
    for v in VARIANTES:
        cab += f" {v + ' acc':>15s}"
    for a_, b_ in PARES:
        cab += f" {a_[:3] + '−' + b_ + ' [IC95]':>27s}"
    out(cab)

    # bootstrap: exactitud por intervalo y réplica, para cada variante (media de semillas)
    acc_boot = {}
    for v in VARIANTES:
        num = np.zeros((NBOOT, NBINS)); den = np.zeros((NBOOT, NBINS))
        for k in range(NBINS):
            m = b == k
            w = Wg[:, ginv[m]]
            num[:, k] = w @ media_sem[v][m]
            den[:, k] = w.sum(axis=1)
        acc_boot[v] = 100 * num / np.maximum(den, 1)

    for k in range(NBINS):
        m = b == k
        lo, hi = cortes[k], cortes[k + 1]
        fmt = "{:.1f}" if clave in ("beta", "fase", "mag") else "{:.0f}"
        txt = f"  {('[' + fmt.format(lo) + ', ' + fmt.format(hi) + ']'):>17s} {m.sum():6d}"
        fila = {"variable": clave, "k": k, "lo": lo, "hi": hi, "mediana": centro[k], "curvas": int(m.sum())}
        for v in VARIANTES:
            a = acc_seeds(v, m)
            txt += f" {ms(a):>15s}"
            fila[f"acc_{v}"] = a.mean(); fila[f"sd_{v}"] = a.std(ddof=1) if len(a) > 1 else np.nan
            fila[f"lvlhin_{v}"] = acc_seeds(v, m & es_lvlh_in).mean()
        for a_, b_ in PARES:
            gs = ganancia_seeds(a_, b_, m)
            ic = np.percentile(acc_boot[a_][:, k] - acc_boot[b_][:, k], [2.5, 97.5])
            txt += f"  {gs.mean():+6.2f} [{ic[0]:+5.2f}, {ic[1]:+5.2f}]{'':>4s}"
            fila[f"gan_{a_}_{b_}"] = gs.mean(); fila[f"gan_{a_}_{b_}_lo"] = ic[0]; fila[f"gan_{a_}_{b_}_hi"] = ic[1]
        out(txt)
        filas_csv.append(fila)

    out("  LVLH-in (acc binaria nadir/inercial) por intervalo:")
    for v in VARIANTES:
        out(f"    {v:8s} " + "  ".join(f"{acc_seeds(v, (b == k) & es_lvlh_in).mean():6.2f}" for k in range(NBINS)))

    # tendencia: pendiente por 10 unidades (β, fase) o por magnitud / por década de SNR
    xs = np.log10(centro) if clave == "snr" else centro
    esc = {"beta": 10, "fase": 10, "mag": 1, "snr": 1}[clave]
    unid = {"beta": "pp/10°", "fase": "pp/10°", "mag": "pp/mag", "snr": "pp/década"}[clave]
    for a_, b_ in PARES:
        G = acc_boot[a_] - acc_boot[b_]
        pend = np.polyfit(xs, G.T, 1)[0] * esc
        g0 = np.array([ganancia_seeds(a_, b_, b == k).mean() for k in range(NBINS)])
        p0 = np.polyfit(xs, g0, 1)[0] * esc
        ic = np.percentile(pend, [2.5, 97.5])
        dif = np.percentile(G[:, -1] - G[:, 0], [2.5, 97.5])
        out(f"  Tendencia {a_}−{b_}: pendiente {p0:+.2f} {unid} [IC95 {ic[0]:+.2f}, {ic[1]:+.2f}]; "
            f"último−primer intervalo {g0[-1] - g0[0]:+.2f} [IC95 {dif[0]:+.2f}, {dif[1]:+.2f}]")
        resumen_tend[f"{clave}:{a_}-{b_}"] = (p0, ic, g0)


# -----------------------------------------------------------------------------
# 4. β frente a brillo: ¿confusión? Tabla β (terciles) × magnitud (terciles)
# -----------------------------------------------------------------------------
def rangos(v):
    r = np.empty(len(v)); r[np.argsort(v)] = np.arange(len(v)); return r


rho = np.corrcoef(rangos(beta), rangos(mag))[0, 1]
rho_s = np.corrcoef(rangos(beta), rangos(np.log10(snr)))[0, 1]
out(f"\n### ¿Está β mezclado con el brillo?  Spearman β–magnitud = {rho:+.2f};  β–SNR = {rho_s:+.2f}")
tb = np.clip(np.digitize(beta, np.quantile(beta, [1 / 3, 2 / 3])), 0, 2)
tm = np.clip(np.digitize(mag, np.quantile(mag, [1 / 3, 2 / 3])), 0, 2)
for a_, b_ in PARES:
    out(f"  Ganancia {a_}−{b_} (pp). Filas: β bajo/medio/alto; columnas: brillante/medio/débil")
    for i in range(3):
        celdas = []
        for j in range(3):
            m = (tb == i) & (tm == j)
            celdas.append(f"{ganancia_seeds(a_, b_, m).mean():+6.2f} (n={m.sum():5d})" if m.sum() > 50 else "   —   ")
        out("    " + "   ".join(celdas))

# -----------------------------------------------------------------------------
# 5. Guardar
# -----------------------------------------------------------------------------
if filas_csv:
    claves = list(dict.fromkeys(k for f_ in filas_csv for k in f_))
    with open(OUT / f"estratificacion_{CONJ}.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(claves) + "\n")
        for f_ in filas_csv:
            fh.write(",".join(str(f_.get(k, "")) for k in claves) + "\n")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ESTILO = {"obs1": ("#0072B2", "o", "-", "Obs1"), "obs2": ("#E69F00", "s", "-", "Obs2"),
              "fusion": ("#009E73", "D", "-", "Fusion"), "control": ("#555555", "^", "--", "Co-located control")}
    fig, ax = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    for a, (clave, (_, nombre, _p)) in zip(ax.ravel(), VARS.items()):
        F = [r for r in filas_csv if r["variable"] == clave]
        xc = [r["mediana"] for r in F]
        for v in VARIANTES:
            c, mk, ls, lab = ESTILO[v]
            a.errorbar(xc, [r[f"acc_{v}"] for r in F], yerr=[r[f"sd_{v}"] for r in F], color=c, marker=mk,
                       ls=ls, lw=1.5, ms=5, capsize=2, label=lab)
        a.set_xlabel({"beta": r"Baseline angle $\beta$ (deg)", "fase": r"Mean phase angle (deg)",
                      "mag": "Mean apparent magnitude", "snr": "SNR (fainter station)"}[clave])
        if clave == "snr":
            a.set_xscale("log")
        a.set_ylabel("Test accuracy (%)")
        a.grid(alpha=0.3, lw=0.5)
    ax[0, 0].legend(fontsize=8, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"estratificacion_{CONJ}.{ext}", dpi=200)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(4.6, 3.4), constrained_layout=True)
    F = [r for r in filas_csv if r["variable"] == "beta"]
    xc = np.array([r["mediana"] for r in F])
    for (a_, b_), (c, mk, ls) in zip(PARES, (("#009E73", "D", "-"), ("#E69F00", "s", ":"), ("#555555", "^", "--"))):
        g = np.array([r[f"gan_{a_}_{b_}"] for r in F])
        lo = np.array([r[f"gan_{a_}_{b_}_lo"] for r in F]); hi = np.array([r[f"gan_{a_}_{b_}_hi"] for r in F])
        lab = {"fusion-obs1": "Fusion − Obs1", "fusion-obs2": "Fusion − Obs2",
               "control-obs1": "Co-located control − Obs1"}[f"{a_}-{b_}"]
        a.errorbar(xc, g, yerr=[g - lo, hi - g], color=c, marker=mk, ls=ls, lw=1.5, ms=5, capsize=2, label=lab)
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel(r"Baseline angle $\beta$ (deg)"); a.set_ylabel("Accuracy gain (pp)")
    a.grid(alpha=0.3, lw=0.5); a.legend(fontsize=8, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"ganancia_beta_{CONJ}.{ext}", dpi=200)
    plt.close(fig)
    out(f"\nFiguras en {OUT}")
except ImportError:
    out("\n(matplotlib no disponible: sin figuras; las cifras están en el CSV)")
out(f"Tablas en {OUT / f'estratificacion_{CONJ}.txt'}")
(OUT / f"estratificacion_{CONJ}.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
