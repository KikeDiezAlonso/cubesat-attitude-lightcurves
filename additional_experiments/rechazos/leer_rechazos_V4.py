"""
Lee los motivos de rechazo guardados por el simulador V4 en uno o varios HDF5
(atributo rejection_counts_json) y los resume en porcentajes.

Uso (en el servidor, desde dataset04/):
    python leer_rechazos_V4.py data/D-base_V4.h5 data/D-euler_V4.h5 data/D-ap1_V4.h5

Si un HDF5 unido no tuviera sumados los recuentos de sus trozos, se pueden
pasar los trozos con --sumar:
    python leer_rechazos_V4.py --sumar data/trozos_base/*.h5

Hay dos tipos de rechazo, y conviene no mezclarlos:
  * "grupo_<modo>:<obsN>_<motivo>": GRUPOS con geometría válida que fallan en la
    fotometría (2.ª etapa). Son los que cuentan en la fracción de aceptación.
  * el resto: INTENTOS de geometría descartados (1.ª etapa, hasta 3000 por
    grupo). No son grupos.
"""
import argparse, json, collections
import h5py


def resumen(nombre, attrs, counts):
    acc = int(attrs["accepted_groups"]); rej = int(attrs["rejected_groups"])
    att = int(attrs.get("geometry_attempts_total", 0))
    grupo = {k: v for k, v in counts.items() if k.startswith("grupo_")}
    geom = {k: v for k, v in counts.items() if not k.startswith("grupo_")}
    n_grupo = sum(grupo.values())
    print("=" * 72)
    print(nombre)
    print(f"Grupos aceptados: {acc} | rechazados: {rej} | aceptación: {100*acc/(acc+rej):.2f} %")
    print(f"Rechazos de grupo con motivo (2.ª etapa): {n_grupo}"
          f"  [sin geometría válida tras 3000 intentos: {rej - n_grupo}]")
    print(f"Intentos de geometría: {att}")

    # 2.ª etapa: por motivo (sin modo ni estación), por estación y por modo
    por_motivo, por_obs, por_modo = collections.Counter(), collections.Counter(), collections.Counter()
    for k, v in grupo.items():
        modo, resto = k[len("grupo_"):].split(":", 1)
        obs, motivo = resto.split("_", 1)
        por_motivo[motivo] += v; por_obs[obs] += v; por_modo[modo] += v
    for titulo, c in (("motivo", por_motivo), ("estación", por_obs), ("1.ª clase que falla", por_modo)):
        print(f"\n  Rechazos de grupo por {titulo}:")
        for k, v in c.most_common():
            print(f"    {k:35s} {v:9d}  {100*v/max(n_grupo,1):6.1f} %")
    n_geom = sum(geom.values())
    print(f"\n  Intentos de geometría descartados por motivo (total {n_geom}):")
    for k, v in sorted(geom.items(), key=lambda kv: -kv[1]):
        print(f"    {k:35s} {v:9d}  {100*v/max(n_geom,1):6.1f} %")


ap = argparse.ArgumentParser()
ap.add_argument("ficheros", nargs="+")
ap.add_argument("--sumar", action="store_true", help="sumar todos los ficheros en un único resumen")
a = ap.parse_args()

if a.sumar:
    tot = collections.Counter(); attrs_tot = collections.Counter()
    for fn in a.ficheros:
        with h5py.File(fn, "r") as f:
            tot.update(json.loads(f.attrs["rejection_counts_json"]))
            for k in ("accepted_groups", "rejected_groups", "geometry_attempts_total"):
                attrs_tot[k] += int(f.attrs.get(k, 0))
    resumen(f"SUMA de {len(a.ficheros)} ficheros", attrs_tot, tot)
else:
    for fn in a.ficheros:
        with h5py.File(fn, "r") as f:
            resumen(fn, dict(f.attrs), json.loads(f.attrs["rejection_counts_json"]))
