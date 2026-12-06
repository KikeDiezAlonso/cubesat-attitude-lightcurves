"""
Generalización a satélites (y lanzamientos) no vistos, sobre los datasets V4
(revisión de Mathematics, R1.3 y R3.6).

Parte de bloqueA/entrenar_bloqueA.py. La red, el preprocesado y el protocolo
(300 épocas máx., EarlyStopping 20, ReduceLROnPlateau 7, batch 256, lr 1e-3,
evaluación del checkpoint mejor.keras recargado de disco) son EXACTAMENTE los
del artículo. Lo nuevo:

  CNN_H5          ruta del HDF5 V4 (por defecto dataset04/data/D-base_V4.h5)
  CNN_EXPERIMENT  obs1, obs2, fusion_temprana
  CNN_SPLIT       cómo se reparte train/val/test (70/15/15 de los grupos):
      grupos       la partición por grupos guardada en el HDF5 V4
      satelite     por satélite: ningún satélite de val/test aparece en train
      lanzamiento  por lanzamiento (designador internacional AAAA-NNN del TLE):
                   ningún lanzamiento de val/test aparece en train. Es la versión
                   estricta de 'satelite': los satélites de un mismo lanzamiento
                   (p. ej. SITRO-AIS 25-28) comparten casi la misma órbita.
  CNN_SEED        semilla de inicialización y orden de los lotes
  CNN_TLE         fichero TLE del simulador (solo para 'lanzamiento')

Guarda además la exactitud por satélite de test (exactitud_por_satelite.txt).
"""

import os
import json
from pathlib import Path

import h5py
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
import tensorflow as tf


# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================

ROOT = Path(os.environ.get("CNN_ROOT", os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset04"))
ARCHIVO_H5 = Path(os.environ.get("CNN_H5", str(ROOT / "data" / "D-base_V4.h5")))
ARCHIVO_TLE = Path(os.environ.get("CNN_TLE", str(ROOT / "simulation" / "cubesats_modernos.txt")))
DIR_RESULTADOS = Path(os.environ.get("CNN_RESULTS", str(ROOT / "results" / "generalizacion_satelite")))

EXPERIMENTO = os.environ.get("CNN_EXPERIMENT", "fusion_temprana")
SPLIT = os.environ.get("CNN_SPLIT", "satelite")
SEED = int(os.environ.get("CNN_SEED", "12345"))
SEED_PARTICION = int(os.environ.get("CNN_SEED_PARTICION", "12345"))
EPOCHS = int(os.environ.get("CNN_EPOCHS", "300"))
LONGITUD = int(os.environ.get("CNN_LONGITUD", "300"))
# Control de tamaño: si > 0, se usa solo un subconjunto aleatorio de MAX_GRUPOS
# grupos (semilla 777), conservando la partición guardada de cada grupo.
MAX_GRUPOS = int(os.environ.get("CNN_MAX_GRUPOS", "0"))

BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 20
REDUCE_LR_PATIENCE = 7

# Canales de X: 0 = Δm obs1, 1 = cos φ obs1, 2 = Δm obs2, 3 = cos φ obs2
CANALES = {
    "obs1": [0, 1],
    "obs2": [2, 3],
    "fusion_temprana": [0, 1, 2, 3],
}
SPLITS_VALIDOS = {"grupos", "satelite", "lanzamiento", "lanzamiento_kfold"}
# Validación cruzada por lanzamiento: pliegue CNN_FOLD (0..N-1) de CNN_NFOLDS.
FOLD = int(os.environ.get("CNN_FOLD", "0"))
NFOLDS = int(os.environ.get("CNN_NFOLDS", "5"))
if EXPERIMENTO not in CANALES:
    raise ValueError(f"Experimento no reconocido: {EXPERIMENTO}")
if SPLIT not in SPLITS_VALIDOS:
    raise ValueError(f"Partición no reconocida: {SPLIT}")

MODOS = np.array(["free_euler", "lvlh_nadir", "sun_pointing", "inertial_pointing"])
DATASET = ARCHIVO_H5.stem                                   # p. ej. D-base_V4
ETIQUETA = f"max{EPOCHS}ep_es{EARLY_STOPPING_PATIENCE}_rlr{REDUCE_LR_PATIENCE}"
SUB = f"_sub{MAX_GRUPOS}grupos" if MAX_GRUPOS > 0 else ""
NOMBRE_SPLIT = f"{SPLIT}{FOLD}de{NFOLDS}" if SPLIT == "lanzamiento_kfold" else SPLIT
PREFIJO = f"cnn_{DATASET}{SUB}_{EXPERIMENTO}_split-{NOMBRE_SPLIT}_seed_{SEED}_{ETIQUETA}"
DIR = DIR_RESULTADOS / PREFIJO

tf.keras.utils.set_random_seed(SEED)

if DIR.exists():
    raise FileExistsError(f"El directorio de resultados ya existe y no se sobrescribe:\n{DIR}")
DIR.mkdir(parents=True)

print("=" * 78)
print("GENERALIZACIÓN A SATÉLITES NO VISTOS - CNN - DATASET V4")
print("=" * 78)
print("Experimento:", EXPERIMENTO, "| Partición:", SPLIT, "| Semilla:", SEED)
print("TensorFlow:", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
print("Dataset:", ARCHIVO_H5)
print("Resultados:", DIR)


# =============================================================================
# 2. CARGA
# =============================================================================

def _txt(a):
    return np.array([v.decode("utf-8").strip() if isinstance(v, (bytes, np.bytes_)) else str(v).strip()
                     for v in a])


with h5py.File(ARCHIVO_H5, "r") as f:
    if not bool(f.attrs.get("complete", True)):
        print("AVISO: el HDF5 no está marcado como completo (attrs['complete'] = False).")
    X = f["X"][:, :LONGITUD, :][:, :, CANALES[EXPERIMENTO]].astype(np.float32, copy=False)
    y = f["y"][:].astype(np.int32)
    split_guardado = _txt(f["split"][:])
    grupos = f["grupo"][:].astype(np.int32)
    satelites = _txt(f["satelite"][:])
    nombres_canales = _txt(f["channel_names"][:])[CANALES[EXPERIMENTO]]

if MAX_GRUPOS > 0:
    _unicos = np.unique(grupos)
    if MAX_GRUPOS < len(_unicos):
        _elegidos = np.random.default_rng(777).choice(_unicos, MAX_GRUPOS, replace=False)
        _m = np.isin(grupos, _elegidos)
        X, y, split_guardado, grupos, satelites = (X[_m], y[_m], split_guardado[_m],
                                                   grupos[_m], satelites[_m])
    print(f"Submuestreo: {len(np.unique(grupos))} grupos")

print("X:", X.shape, "| canales:", nombres_canales.tolist())
if not np.all(np.isfinite(X)):
    raise ValueError("X contiene NaN o infinitos.")
if set(np.unique(y).tolist()) != {0, 1, 2, 3}:
    raise ValueError("Las etiquetas deben ser 0, 1, 2 y 3.")
# Las 4 curvas de un grupo comparten geometría y, por tanto, satélite.
_sat_grupo = {}
for s, g in zip(satelites, grupos):
    if _sat_grupo.setdefault(g, s) != s:
        raise ValueError(f"El grupo {g} tiene curvas de satélites distintos.")


# =============================================================================
# 3. PARTICIÓN
# =============================================================================

def lanzamiento_por_satelite(archivo_tle):
    """Nombre del satélite -> lanzamiento (año + número del designador internacional)."""
    lineas = [l.rstrip("\n") for l in open(archivo_tle, encoding="utf-8", errors="replace")]
    lanz = {}
    for i in range(len(lineas) - 1):
        if lineas[i + 1].startswith("1 ") and i + 2 < len(lineas) and lineas[i + 2].startswith("2 "):
            nombre = lineas[i].strip()
            if nombre.startswith("0 "):
                nombre = nombre[2:].strip()
            lanz[nombre] = lineas[i + 1][9:14]          # columnas 10-14: AANNN
    return lanz


def particion_por_unidades(unidades, grupos, seed, f_test=0.15, f_val=0.15, holgura=0.10):
    """
    Reparte UNIDADES enteras (satélites o lanzamientos) entre test, val y train
    de modo que ninguna unidad de test o val aparezca en train.

    Se barajan las unidades con la semilla y se recorren en ese orden: cada una
    va a test si cabe (no supera el 15 % de los grupos más un 10 % de holgura,
    es decir, 16,5 %); si no, a val con la misma regla; si no, a train. Así una
    unidad muy grande (SITRO-AIS 25-28 en 'lanzamiento', ~23 %) cae en train en
    lugar de desequilibrar el test. Si test o val quedan por debajo del 12 %, se
    prueba la semilla siguiente (determinista).
    """
    unidad_grupo = {}
    for u, g in zip(unidades, grupos):
        unidad_grupo[g] = u
    nombres, cuentas = np.unique(list(unidad_grupo.values()), return_counts=True)
    total = cuentas.sum()
    for intento in range(100):
        rng = np.random.default_rng(seed + intento)
        destino, acum = {}, {"test": 0, "val": 0}
        for k in rng.permutation(len(nombres)):
            c = cuentas[k]
            if acum["test"] + c <= f_test * (1 + holgura) * total:
                destino[nombres[k]] = "test"; acum["test"] += c
            elif acum["val"] + c <= f_val * (1 + holgura) * total:
                destino[nombres[k]] = "val"; acum["val"] += c
            else:
                destino[nombres[k]] = "train"
        if acum["test"] >= 0.12 * total and acum["val"] >= 0.12 * total:
            return np.array([destino[u] for u in unidades]), seed + intento
    raise RuntimeError("No se encontró una partición equilibrada.")


def pliegues_por_unidades(unidades, grupos, n_folds):
    """
    Reparte las unidades (lanzamientos) en n_folds pliegues de tamaño parecido
    (en grupos): de mayor a menor, cada unidad va al pliegue que lleva menos.
    Es determinista: no depende de ninguna semilla.
    """
    unidad_grupo = {}
    for u, g in zip(unidades, grupos):
        unidad_grupo[g] = u
    nombres, cuentas = np.unique(list(unidad_grupo.values()), return_counts=True)
    carga, pliegue = np.zeros(n_folds), {}
    for k in sorted(range(len(nombres)), key=lambda k: (-cuentas[k], nombres[k])):
        j = int(np.argmin(carga))
        pliegue[nombres[k]] = j
        carga[j] += cuentas[k]
    return pliegue, nombres, cuentas


def particion_kfold(unidades, grupos, fold, n_folds, seed, f_val=0.15, holgura=0.10):
    """
    Test = las unidades del pliegue 'fold'. Validación = unidades del resto,
    barajadas con la semilla, hasta ~15 % de los grupos (máx. 16,5 %).
    Entrenamiento = lo demás. Ninguna unidad se comparte entre conjuntos.
    """
    pliegue, nombres, cuentas = pliegues_por_unidades(unidades, grupos, n_folds)
    total = cuentas.sum()
    destino = {u: "test" for u in nombres if pliegue[u] == fold}
    resto = [k for k in range(len(nombres)) if pliegue[nombres[k]] != fold]
    for intento in range(100):
        rng = np.random.default_rng(seed + intento)
        dest, acum = {}, 0
        for k in rng.permutation(resto):
            if acum + cuentas[k] <= f_val * (1 + holgura) * total:
                dest[nombres[k]] = "val"; acum += cuentas[k]
            else:
                dest[nombres[k]] = "train"
        if acum >= 0.10 * total:
            destino.update(dest)
            return np.array([destino[u] for u in unidades]), seed + intento
    raise RuntimeError("No se encontró una validación equilibrada.")


seed_part_usada = None
if SPLIT == "grupos":
    split = split_guardado
    unidades = satelites
elif SPLIT == "satelite":
    unidades = satelites
    split, seed_part_usada = particion_por_unidades(unidades, grupos, SEED_PARTICION)
elif SPLIT in ("lanzamiento", "lanzamiento_kfold"):
    lanz = lanzamiento_por_satelite(ARCHIVO_TLE)
    faltan = sorted(set(satelites) - set(lanz))
    if faltan:
        raise ValueError(f"Satélites sin TLE en {ARCHIVO_TLE}: {faltan}")
    unidades = np.array([lanz[s] for s in satelites])
    if SPLIT == "lanzamiento":
        split, seed_part_usada = particion_por_unidades(unidades, grupos, SEED_PARTICION)
    else:
        if not 0 <= FOLD < NFOLDS:
            raise ValueError(f"CNN_FOLD debe estar entre 0 y {NFOLDS - 1}")
        split, seed_part_usada = particion_kfold(unidades, grupos, FOLD, NFOLDS, SEED_PARTICION + FOLD)

idx = {k: np.flatnonzero(split == k) for k in ("train", "val", "test")}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    if np.intersect1d(grupos[idx[a]], grupos[idx[b]]).size:
        raise ValueError(f"Hay grupos compartidos entre {a} y {b}.")
    if SPLIT != "grupos" and np.intersect1d(unidades[idx[a]], unidades[idx[b]]).size:
        raise ValueError(f"Hay {SPLIT}s compartidos entre {a} y {b}.")
info_split = {k: {"muestras": int(len(v)), "grupos": int(len(np.unique(grupos[v]))),
                  "satelites": int(len(np.unique(satelites[v]))),
                  "fraccion_grupos": round(len(np.unique(grupos[v])) / len(np.unique(grupos)), 4)}
              for k, v in idx.items()}
print("Partición:", json.dumps(info_split))
lista_split = {k: sorted(np.unique(unidades[v]).tolist()) for k, v in idx.items() if k != "train"}
print("Unidades en val/test:", json.dumps(lista_split, ensure_ascii=False))

X_train, y_train = X[idx["train"]], y[idx["train"]]
X_val, y_val = X[idx["val"]], y[idx["val"]]
X_test, y_test = X[idx["test"]], y[idx["test"]]
del X

# Normalización por canal con estadísticos de train (igual que el artículo).
media = X_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
desviacion = X_train.std(axis=(0, 1), keepdims=True).astype(np.float32)
if np.any(desviacion < 1e-12):
    raise ValueError("Algún canal tiene desviación prácticamente nula.")
for A in (X_train, X_val, X_test):
    A -= media
    A /= desviacion + 1e-8

np.savez(DIR / f"{PREFIJO}_preprocesado.npz", media=media, desviacion=desviacion, modos=MODOS,
         canales=nombres_canales, experimento=EXPERIMENTO, split=SPLIT,
         longitud_temporal=LONGITUD, numero_canales=X_train.shape[2], seed=SEED)


# =============================================================================
# 4. MODELOS (idénticos a los del script del artículo)
# =============================================================================

def crear_modelo_baseline(n_canales):
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Input(shape=(LONGITUD, n_canales), name="entrada"),
        L.Conv1D(32, 7, activation="relu", padding="same", name="conv_1"),
        L.MaxPooling1D(2, name="pool_1"),
        L.Conv1D(64, 5, activation="relu", padding="same", name="conv_2"),
        L.MaxPooling1D(2, name="pool_2"),
        L.Conv1D(128, 3, activation="relu", padding="same", name="conv_3"),
        L.GlobalAveragePooling1D(name="global_average_pooling"),
        L.Dense(64, activation="relu", name="dense_1"),
        L.Dropout(0.30, name="dropout"),
        L.Dense(4, activation="softmax", name="clasificacion"),
    ])


model = crear_modelo_baseline(X_train.shape[2])
entrada = lambda A: A

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

config = {
    "dataset": str(ARCHIVO_H5), "max_grupos": MAX_GRUPOS, "fold": FOLD if SPLIT == "lanzamiento_kfold" else None, "n_folds": NFOLDS, "experimento": EXPERIMENTO, "split": SPLIT,
    "particion": info_split, "unidades_val_test": lista_split,
    "seed_particion": seed_part_usada, "canales": nombres_canales.tolist(), "seed": SEED,
    "batch_size": BATCH_SIZE, "epochs_maximas": EPOCHS, "learning_rate": LEARNING_RATE,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE, "reduce_lr_patience": REDUCE_LR_PATIENCE,
    "reduce_lr_factor": 0.5, "min_learning_rate": 1e-6, "longitud": LONGITUD,
    "numero_parametros": int(model.count_params()), "tensorflow": tf.__version__,
}
with open(DIR / f"{PREFIJO}_config.json", "w", encoding="utf-8") as fh:
    json.dump(config, fh, indent=2, ensure_ascii=False)


# =============================================================================
# 5. ENTRENAMIENTO
# =============================================================================

ARCHIVO_MODELO = DIR / f"{PREFIJO}_mejor.keras"
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
                                     restore_best_weights=True, verbose=1),
    tf.keras.callbacks.ModelCheckpoint(filepath=ARCHIVO_MODELO, monitor="val_loss",
                                       save_best_only=True, verbose=1),
    tf.keras.callbacks.CSVLogger(filename=DIR / f"{PREFIJO}_historial.csv"),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                         patience=REDUCE_LR_PATIENCE, min_lr=1e-6, verbose=1),
]
history = model.fit(entrada(X_train), y_train, validation_data=(entrada(X_val), y_val),
                    epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
                    callbacks=callbacks, verbose=2)

# Se evalúa SIEMPRE el checkpoint de mínima val_loss, recargado de disco (I1).
model = tf.keras.models.load_model(ARCHIVO_MODELO)
test_loss, test_accuracy = model.evaluate(entrada(X_test), y_test, batch_size=BATCH_SIZE, verbose=2)
prob = model.predict(entrada(X_test), batch_size=BATCH_SIZE, verbose=2)
y_pred = np.argmax(prob, axis=1).astype(np.int32)


# =============================================================================
# 6. MÉTRICAS Y SALIDAS
# =============================================================================

M = np.zeros((4, 4), dtype=np.int64)
np.add.at(M, (y_test, y_pred), 1)
np.savetxt(DIR / f"{PREFIJO}_matriz_confusion.txt", M, fmt="%d",
           header="Filas: clase real. Columnas: clase predicha.\n"
                  "Orden: free_euler, lvlh_nadir, sun_pointing, inertial_pointing")

por_clase = []
for c in range(4):
    tp = M[c, c]
    p = tp / M[:, c].sum() if M[:, c].sum() else 0.0
    r = tp / M[c, :].sum() if M[c, :].sum() else 0.0
    por_clase.append({"modo": str(MODOS[c]), "precision": float(p), "recall": float(r),
                      "f1": float(2 * p * r / (p + r)) if p + r else 0.0})
f1_macro = float(np.mean([d["f1"] for d in por_clase]))

# Exactitud binaria LVLH frente a inercial (R3.4c): solo muestras de esas dos
# clases, y se acierta si la predicción es la clase correcta.
m_bin = np.isin(y_test, [1, 3])
acc_lvlh_inercial = float(np.mean(y_pred[m_bin] == y_test[m_bin]))

mejor_epoca = int(np.argmin(history.history["val_loss"]) + 1)
np.savez(DIR / f"{PREFIJO}_predicciones_test.npz", y_true=y_test, y_pred=y_pred,
         probabilities=prob.astype(np.float32), group_id=grupos[idx["test"]],
         test_index=idx["test"], satelite=satelites[idx["test"]], class_names=MODOS)

# Exactitud por satélite de test (para ver si algún satélite concreto falla).
with open(DIR / f"{PREFIJO}_exactitud_por_satelite.txt", "w", encoding="utf-8") as fh:
    fh.write("satelite\tcurvas\texactitud\texactitud_lvlh_vs_inercial\n")
    st = satelites[idx["test"]]
    for s in sorted(np.unique(st)):
        m = st == s
        mb = m & np.isin(y_test, [1, 3])
        fh.write(f"{s}\t{m.sum()}\t{np.mean(y_pred[m] == y_test[m]):.4f}\t"
                 f"{np.mean(y_pred[mb] == y_test[mb]) if mb.any() else float('nan'):.4f}\n")

with open(DIR / f"{PREFIJO}_resultados.txt", "w", encoding="utf-8") as fh:
    fh.write("RESULTADOS GENERALIZACION - CNN - " + DATASET + "\n" + "=" * 78 + "\n")
    for k, v in (("Experimento", EXPERIMENTO), ("Particion", SPLIT), ("Seed", SEED),
                 ("Canales", nombres_canales.tolist()), ("Particion detalle", json.dumps(info_split)),
                 ("Parametros", model.count_params()),
                 ("Epocas ejecutadas", len(history.history["loss"])), ("Mejor epoca", mejor_epoca),
                 ("Mejor val_loss", f"{min(history.history['val_loss']):.8f}"),
                 ("Test loss", f"{test_loss:.8f}"), ("Test accuracy", f"{test_accuracy:.8f}"),
                 ("F1 macro", f"{f1_macro:.8f}"),
                 ("Exactitud binaria LVLH vs inercial", f"{acc_lvlh_inercial:.8f}")):
        fh.write(f"{k}: {v}\n")
    for d in por_clase:
        fh.write(f"{d['modo']:<20s} precision={d['precision']:.4f} recall={d['recall']:.4f} f1={d['f1']:.4f}\n")
    fh.write("\nMatriz de confusion (filas reales, columnas predichas):\n" + np.array2string(M) + "\n")

print("\n" + "=" * 78)
print(f"{EXPERIMENTO} | {SPLIT} | seed {SEED} | mejor época {mejor_epoca}")
print(f"Test accuracy {test_accuracy:.4f} | F1 macro {f1_macro:.4f} | LVLH vs inercial {acc_lvlh_inercial:.4f}")
print(M)
print("[OK] ENTRENAMIENTO FINALIZADO")
