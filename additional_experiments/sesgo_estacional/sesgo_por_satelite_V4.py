"""
R3.m4 (2): ¿de dónde sale el pico de noviembre?

Desglosa los grupos aceptados por satélite, lanzamiento y tipo de órbita
(heliosíncrona o no), mes a mes, para ver si el pico lo producen unos pocos
satélites/lanzamientos (geometría orbital de la población) o aparece en todos.

Uso (en dataset04/):
  python3 sesgo_por_satelite_V4.py data/D-base_V4.h5 --tle simulation/cubesats_modernos.txt
"""
import argparse, collections
import numpy as np, h5py

ap = argparse.ArgumentParser()
ap.add_argument("h5"); ap.add_argument("--tle", default="simulation/cubesats_modernos.txt")
a = ap.parse_args()

# --- TLE: satnum -> (nombre, lanzamiento, inclinación, altura media) ---
L = [l.rstrip("\n") for l in open(a.tle, encoding="utf-8", errors="replace") if l.strip()]
info = {}
for k in range(len(L) - 2):
    if L[k + 1].startswith("1 ") and L[k + 2].startswith("2 "):
        l1, l2 = L[k + 1], L[k + 2]
        satnum = int(l1[2:7]); intl = l1[9:17].strip()
        inc = float(l2[8:16]); n_rev = float(l2[52:63])
        a_km = (398600.4418 / (n_rev * 2 * np.pi / 86400) ** 2) ** (1 / 3)
        info[satnum] = (L[k].strip(), "20" + intl[:2] + "-" + intl[2:5], inc, a_km - 6378.137)

with h5py.File(a.h5, "r") as f:
    y = f["y"][:]; e = y == 0
    satnum = f["satnum"][:][e]
    jd = f["t_start_tt_jd"][:][e].astype(float) - 69.184 / 86400
    att = f["geometry_attempts"][:][e] if "geometry_attempts" in f else None
dias = jd - 2461041.5
lim = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
mes = np.clip(np.searchsorted(lim, dias, side="right") - 1, 0, 11)
N = len(mes)
M = "ene feb mar abr may jun jul ago sep oct nov dic".split()
cab = "  " + " ".join(f"{m:>4s}" for m in M)

def fila(mask):
    c = np.bincount(mes[mask], minlength=12)
    return " ".join(f"{100*v/max(c.sum(),1):4.0f}" for v in c)

print(f"{a.h5} | {N} grupos aceptados | % de cada fila por mes (uniforme = 8)")
print("\nTODOS" + " " * 33 + cab); print(f"{'':38s}  {fila(np.ones(N, bool))}")

sso = np.array([95 <= info.get(int(s), ('', '', 0, 0))[2] <= 100 for s in satnum])
print(f"\nPOR TIPO DE ÓRBITA{'':20s}" + cab)
print(f"{'heliosíncrona (i 95–100°) ' + f'{100*sso.mean():.0f} %':38s}  {fila(sso)}")
print(f"{'otras ' + f'{100*(~sso).mean():.0f} %':38s}  {fila(~sso)}")

lanz = np.array([info.get(int(s), ('?', '?', 0, 0))[1] for s in satnum])
print(f"\nPOR LANZAMIENTO (los 12 mayores){'':6s}" + cab)
for l, n in collections.Counter(lanz).most_common(12):
    m = lanz == l
    s0 = int(satnum[m][0]); nom, _, inc, h = info.get(s0, ("?", l, 0, 0))
    print(f"{l} {100*n/N:4.1f} % i={inc:5.1f} h={h:4.0f}{'':7s}  {fila(m)}")

print(f"\nPOR SATÉLITE (los 15 mayores){'':9s}" + cab)
for s, n in collections.Counter(satnum.tolist()).most_common(15):
    nom, l, inc, h = info.get(int(s), ("?", "?", 0, 0))
    print(f"{nom[:20]:20s} {100*n/N:4.1f} % i={inc:5.1f}  {fila(satnum == s)}")

if att is not None:
    print("\nIntentos de geometría por grupo aceptado, por mes (más = más difícil):")
    print("  " + " ".join(f"{m:>5s}" for m in M))
    print("  " + " ".join(f"{np.mean(att[mes == k]):5.1f}" if (mes == k).any() else "    -" for k in range(12)))
