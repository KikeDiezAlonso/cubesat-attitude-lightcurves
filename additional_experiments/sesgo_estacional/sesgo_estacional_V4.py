"""
R3.m4: ¿en qué época del año y a qué hora quedan los grupos aceptados?

Los instantes t0 se sortean de forma UNIFORME en 2026, así que, sin selección,
cada mes tendría un 8,3 % de los grupos y cualquier hora sería igual de probable.
Lo que se aparte de eso lo produce el filtro de aceptación (oscuridad en los dos
observatorios + satélite iluminado + criterios fotométricos).

Para cada grupo aceptado calcula, a la mitad de la ventana de 300 s:
  - mes (UTC);
  - elevación del Sol en Obs1 y Obs2 (fórmula aproximada de la NOAA, error < 0,5°);
  - si es crepúsculo de tarde o de madrugada.

Uso (en dataset04/):
  python3 sesgo_estacional_V4.py data/D-base_V4.h5 data/D-euler_V4.h5 data/D-ap1_V4.h5
"""
import sys
import numpy as np, h5py
from scipy import stats

OBS = {"Obs1": (43.02, -5.90), "Obs2": (43.60, 1.433056)}
TT_MENOS_UTC_DIAS = 69.184 / 86400.0


def sol(jd_utc, lat, lon):
    """Elevación (grados) y si el Sol está al oeste (tarde). NOAA simplificado."""
    n = jd_utc - 2451545.0
    L = np.deg2rad((280.460 + 0.9856474 * n) % 360)
    g = np.deg2rad((357.528 + 0.9856003 * n) % 360)
    lam = L + np.deg2rad(1.915) * np.sin(g) + np.deg2rad(0.020) * np.sin(2 * g)
    eps = np.deg2rad(23.439 - 4e-7 * n)
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    gmst = np.deg2rad((280.46061837 + 360.98564736629 * n) % 360)
    H = gmst + np.deg2rad(lon) - ra                      # ángulo horario
    la = np.deg2rad(lat)
    el = np.arcsin(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(H))
    tarde = np.sin(H) > 0                                # Sol al oeste del meridiano
    return np.rad2deg(el), tarde


MESES = "ene feb mar abr may jun jul ago sep oct nov dic".split()
for fn in sys.argv[1:]:
    with h5py.File(fn, "r") as f:
        y = f["y"][:]
        jd_tt = f["t_start_tt_jd"][:][y == 0].astype(float)
    jd = jd_tt - TT_MENOS_UTC_DIAS + 150.0 / 86400.0     # mitad de la ventana, en UTC
    # mes: días desde 1/1/2026 0h UTC (JD 2461041.5)
    dias = jd - 2461041.5
    lim = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    mes = np.clip(np.searchsorted(lim, dias, side="right") - 1, 0, 11)
    cnt = np.bincount(mes, minlength=12)
    esperado = np.diff(lim) / 365 * len(mes)
    print("=" * 72); print(fn, f"| grupos aceptados: {len(mes)}")
    print("  Mes   aceptados   %     esperado %  (sorteo uniforme)")
    for k in range(12):
        print(f"  {MESES[k]}  {cnt[k]:8d}  {100*cnt[k]/len(mes):5.1f}   {100*esperado[k]/len(mes):5.1f}")
    print(f"  χ² frente a uniforme: p = {stats.chisquare(cnt, esperado).pvalue:.3g}")
    for a, b, nombre in ((4, 8, "may–ago"), (9, 12, "oct–dic"), (0, 3, "ene–mar")):
        print(f"  {nombre}: {100*cnt[a:b].sum()/len(mes):.1f} % (esperado {100*esperado[a:b].sum()/len(mes):.1f} %)")
    for nom, (lat, lon) in OBS.items():
        el, tarde = sol(jd, lat, lon)
        bins = [(-6, -12, "−6° a −12° (náutico)"), (-12, -18, "−12° a −18° (astronómico)"), (-18, -91, "< −18° (noche cerrada)")]
        print(f"\n  Elevación del Sol en {nom} (mitad de ventana):  mediana {np.median(el):.1f}°")
        for hi, lo, txt in bins:
            m = (el <= hi) & (el > lo)
            print(f"    {txt:28s} {100*m.mean():5.1f} %")
        if (el > -6).any():
            print(f"    > −6° (no debería ocurrir)   {100*(el > -6).mean():5.1f} %")
        print(f"    crepúsculo de tarde: {100*tarde.mean():.1f} % | de madrugada: {100*(~tarde).mean():.1f} %")
