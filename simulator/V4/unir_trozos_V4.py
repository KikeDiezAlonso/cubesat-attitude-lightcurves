"""
Une los HDF5 parciales (trozos) de un dataset V4 en un único HDF5.

Qué hace:
  1. Comprueba que todos los trozos están completos y que su configuración
     es idéntica salvo la semilla, el trozo y el nombre de salida.
  2. Copia las muestras una tras otra, renumerando el grupo
     (grupo_global = desplazamiento del trozo + grupo_local).
  3. Suma los grupos rechazados, los intentos de geometría y los motivos de
     rechazo de todos los trozos.
  4. Reparte train/val/test (70/15/15) por grupos sobre el TOTAL, con la
     semilla del dataset (seed_dataset), igual que hacía V3.1.
  5. Guarda en el HDF5 de qué trozo y con qué semilla salió cada muestra.

Uso:
  python unir_trozos_V4.py --salida D-base_20000grupos.h5 trozos/D-base_trozo*.h5
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

# Campos de la configuración que pueden variar entre trozos.
CAMPOS_LIBRES = {"seed", "trozo", "archivo_salida", "n_muestras_por_clase", "debug"}

# Metadatos globales que se copian una sola vez (no tienen una fila por muestra).
GLOBALES = {"modos", "nombres_legibles", "channel_names", "config_json",
            "accepted_groups", "rejected_groups"}


def assign_group_splits(n_groups, seed):
    """Misma función que en el simulador (70/15/15 por grupos)."""
    rng = np.random.default_rng(seed)
    groups = np.arange(n_groups, dtype=np.int32)
    rng.shuffle(groups)
    n_train, n_val = int(0.70 * n_groups), int(0.15 * n_groups)
    split = np.full(n_groups, b"test", dtype="S5")
    split[groups[:n_train]] = b"train"
    split[groups[n_train:n_train + n_val]] = b"val"
    return np.repeat(split, 4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--salida", required=True)
    p.add_argument("trozos", nargs="+")
    a = p.parse_args()

    paths = sorted(Path(x) for x in a.trozos)
    out = Path(a.salida)
    if out.exists():
        raise FileExistsError(f"Ya existe {out}; no se sobrescribe.")

    # --- 1. Comprobaciones ---------------------------------------------------
    infos = []
    ref_cfg = None
    for path in paths:
        with h5py.File(path, "r") as f:
            if not bool(f.attrs.get("complete", False)):
                raise RuntimeError(f"{path} no está completo.")
            cfg = json.loads(f.attrs["config_json"])
            n = int(f.attrs["accepted_groups"])
            if f["X"].shape[0] != 4 * n:
                raise RuntimeError(f"{path}: X no tiene 4·{n} filas.")
            infos.append(dict(path=path, cfg=cfg, n=n,
                              rejected=int(f.attrs["rejected_groups"]),
                              attempts=int(f.attrs["geometry_attempts_total"]),
                              rejections=json.loads(f.attrs["rejection_counts_json"])))
        fixed = {k: v for k, v in cfg.items() if k not in CAMPOS_LIBRES}
        if ref_cfg is None:
            ref_cfg = fixed
        elif fixed != ref_cfg:
            diff = [k for k in fixed if fixed[k] != ref_cfg.get(k)]
            raise RuntimeError(f"{path}: configuración distinta en {diff}")

    trozos = [i["cfg"]["trozo"] for i in infos]
    if len(set(trozos)) != len(trozos):
        raise RuntimeError(f"Hay trozos repetidos: {trozos}")
    seeds = [i["cfg"]["seed"] for i in infos]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError(f"Hay semillas repetidas: {seeds}")

    n_total = sum(i["n"] for i in infos)
    seed_dataset = ref_cfg["seed_dataset"]
    print(f"{len(paths)} trozos, {n_total} grupos en total, seed_dataset = {seed_dataset}")

    # --- 2. Crear el fichero de salida con la estructura del primer trozo ---
    with h5py.File(paths[0], "r") as f0, h5py.File(out, "w") as g:
        for name, ds in f0.items():
            if name in GLOBALES:
                continue
            shape = (4 * n_total,) + ds.shape[1:]
            g.create_dataset(name, shape=shape, dtype=ds.dtype, chunks=ds.chunks,
                             compression=ds.compression, compression_opts=ds.compression_opts)
        for name in ("modos", "nombres_legibles", "channel_names"):
            g.create_dataset(name, data=f0[name][()])
        g.create_dataset("trozo_origen", shape=(4 * n_total,), dtype=np.int16)
        g.create_dataset("seed_origen", shape=(4 * n_total,), dtype=np.int64)

        # --- 3. Copiar trozo a trozo -------------------------------------
        offset = 0          # en grupos
        rejected = attempts = 0
        rejections = {}
        for info in infos:
            n = info["n"]
            rows = slice(4 * offset, 4 * (offset + n))
            with h5py.File(info["path"], "r") as f:
                for name in g:
                    if name in ("modos", "nombres_legibles", "channel_names",
                                "trozo_origen", "seed_origen"):
                        continue
                    if name == "grupo":
                        g[name][rows] = f[name][:] + offset
                    else:
                        g[name][rows] = f[name][:]
            g["trozo_origen"][rows] = info["cfg"]["trozo"]
            g["seed_origen"][rows] = info["cfg"]["seed"]
            rejected += info["rejected"]
            attempts += info["attempts"]
            for k, v in info["rejections"].items():
                rejections[k] = rejections.get(k, 0) + v
            print(f"  {info['path'].name}: {n} grupos (trozo {info['cfg']['trozo']}, "
                  f"semilla {info['cfg']['seed']})")
            offset += n

        # --- 4. Particiones sobre el total -------------------------------
        g["split"][:] = assign_group_splits(n_total, seed_dataset)

        # --- 5. Atributos ------------------------------------------------
        cfg_out = dict(ref_cfg, seed=seed_dataset, trozo=-1,
                       n_muestras_por_clase=n_total, archivo_salida=str(out))
        cfg_text = json.dumps(cfg_out, indent=2)
        g.attrs["version_simulador"] = "V4.0"
        g.attrs["complete"] = True
        g.attrs["accepted_groups"] = n_total
        g.attrs["rejected_groups"] = rejected
        g.attrs["geometry_attempts_total"] = attempts
        g.attrs["rejection_counts_json"] = json.dumps(rejections, sort_keys=True)
        g.attrs["config_json"] = cfg_text
        g.attrs["trozos_json"] = json.dumps(
            [{"fichero": i["path"].name, "trozo": i["cfg"]["trozo"],
              "seed": i["cfg"]["seed"], "grupos": i["n"]} for i in infos])
        g.create_dataset("accepted_groups", data=np.asarray(n_total, dtype=np.int32))
        g.create_dataset("rejected_groups", data=np.asarray(rejected, dtype=np.int32))
        g.create_dataset("config_json", data=np.bytes_(cfg_text))

    print(f"\nHecho: {out}")
    print(f"Aceptados {n_total} | rechazados {rejected} | intentos de geometría {attempts}")
    print(f"Aceptación por grupo: {100 * n_total / (n_total + rejected):.2f} %")


if __name__ == "__main__":
    main()
