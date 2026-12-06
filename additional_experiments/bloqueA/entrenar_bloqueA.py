"""
Reentrenos del bloque A (revisión de Mathematics) sobre el HDF5 de 100 000 grupos.

Parte de entrenar_comparativa_V3_100000_300ep.py (versión corregida en I1, que
recarga mejor.keras antes de evaluar). La red, el preprocesado y el protocolo
(300 épocas máx., EarlyStopping 20, ReduceLROnPlateau 7, batch 256, lr 1e-3)
son EXACTAMENTE los del artículo. Lo nuevo:

  CNN_EXPERIMENT  qué canales / qué arquitectura
      obs1, obs2, fusion_temprana          (como en el artículo)
      dos_ramas                            extractor compartido por estación + fusión tardía (R3.7)
      fusion_solo_dm                       fusión con solo Δm de cada estación (R1.5, R3.7)
      fusion_solo_cosphi                   fusión con solo cos φ de cada estación (R1.5, R3.7)
  CNN_SPLIT       cómo se reparte train/val/test
      original    la partición guardada en el HDF5 (la del artículo)
      grupos_1, grupos_2   otras particiones 70/15/15 por grupos (semillas 1001, 1002) (R3.5)
      tle         partición por satélite: los satélites de test y de validación
                  no aparecen nunca en entrenamiento (R1.3, R3.6)
  CNN_SEED        semilla de inicialización y orden de los lotes (R1.2, R3.5)

Guarda, además de lo que guardaba el script original, los índices de fila de
test y el satélite de cada muestra, para los análisis posteriores (bootstrap,
McNemar, estratificación por β).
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

ROOT = Path(os.environ.get("CNN_ROOT", os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset03"))
ARCHIVO_H5 = Path(os.environ.get(
    "CNN_H5", str(ROOT / "data" / "cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5")))

EXPERIMENTO = os.environ.get("CNN_EXPERIMENT", "fusion_temprana")
SPLIT = os.environ.get("CNN_SPLIT", "original")
SEED = int(os.environ.get("CNN_SEED", "12345"))
EPOCHS = int(os.environ.get("CNN_EPOCHS", "300"))
LONGITUD = int(os.environ.get("CNN_LONGITUD", "300"))

BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 20
REDUCE_LR_PATIENCE = 7

# Canales de X: 0 = Δm obs1, 1 = cos φ obs1, 2 = Δm obs2, 3 = cos φ obs2
CANALES = {
    "obs1": [0, 1],
    "obs2": [2, 3],
    "fusion_temprana": [0, 1, 2, 3],
    "dos_ramas": [0, 1, 2, 3],
    "fusion_solo_dm": [0, 2],
    "fusion_solo_cosphi": [1, 3],
}
SPLITS_VALIDOS = {"original", "grupos_1", "grupos_2", "tle"}
if EXPERIMENTO not in CANALES:
    raise ValueError(f"Experimento no reconocido: {EXPERIMENTO}")
if SPLIT not in SPLITS_VALIDOS:
    raise ValueError(f"Partición no reconocida: {SPLIT}")

MODOS = np.array(["free_euler", "lvlh_nadir", "sun_pointing", "inertial_pointing"])
ETIQUETA = f"max{EPOCHS}ep_es{EARLY_STOPPING_PATIENCE}_rlr{REDUCE_LR_PATIENCE}"
PREFIJO = f"cnn_V3_100000_{EXPERIMENTO}_split-{SPLIT}_seed_{SEED}_{ETIQUETA}"
DIR = ROOT / "results" / "bloqueA" / PREFIJO

tf.keras.utils.set_random_seed(SEED)

if DIR.exists():
    raise FileExistsError(f"El directorio de resultados ya existe y no se sobrescribe:\n{DIR}")
DIR.mkdir(parents=True)

print("=" * 78)
print("BLOQUE A - CNN V3 - 100000 GRUPOS")
print("=" * 78)
print("Experimento:", EXPERIMENTO, "| Partición:", SPLIT, "| Semilla:", SEED)
print("TensorFlow:", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
print("Dataset:", ARCHIVO_H5)
print("Resultados:", DIR)


# =============================================================================
# 2. CARGA
# =============================================================================

def _txt(a):
    return np.array([v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in a])


with h5py.File(ARCHIVO_H5, "r") as f:
    X = f["X"][:, :LONGITUD, :][:, :, CANALES[EXPERIMENTO]].astype(np.float32, copy=False)
    y = f["y"][:].astype(np.int32)
    split_original = _txt(f["split"][:])
    grupos = f["grupo"][:].astype(np.int32)
    satelites = _txt(f["satelite"][:])
    nombres_canales = _txt(f["channel_names"][:])[CANALES[EXPERIMENTO]]

print("X:", X.shape, "| canales:", nombres_canales.tolist())
if not np.all(np.isfinite(X)):
    raise ValueError("X contiene NaN o infinitos.")
if set(np.unique(y).tolist()) != {0, 1, 2, 3}:
    raise ValueError("Las etiquetas deben ser 0, 1, 2 y 3.")


# =============================================================================
# 3. PARTICIÓN
# =============================================================================

def particion_por_grupos(grupos, seed):
    """70/15/15 por grupos (misma regla que el simulador, otra semilla)."""
    unicos = np.unique(grupos)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unicos)
    n_tr, n_va = int(0.70 * len(unicos)), int(0.15 * len(unicos))
    etiqueta = {}
    for g in perm[:n_tr]:
        etiqueta[g] = "train"
    for g in perm[n_tr:n_tr + n_va]:
        etiqueta[g] = "val"
    for g in perm[n_tr + n_va:]:
        etiqueta[g] = "test"
    return np.array([etiqueta[g] for g in grupos])


def particion_por_satelite(satelites, grupos, seed=12345, f_test=0.15, f_val=0.15):
    """
    Reparte SATÉLITES (no grupos): se barajan y se van asignando a test hasta
    reunir el 15 % de los grupos, luego a validación hasta otro 15 %, y el
    resto a entrenamiento. Así ningún satélite de test o validación aparece
    en entrenamiento.
    """
    sat_por_grupo = {}
    for s, g in zip(satelites, grupos):
        sat_por_grupo[g] = s
    nombres, cuentas = np.unique(list(sat_por_grupo.values()), return_counts=True)
    rng = np.random.default_rng(seed)
    orden = rng.permutation(len(nombres))
    total = cuentas.sum()
    destino, acumulado = {}, 0
    for k in orden:
        if acumulado < f_test * total:
            destino[nombres[k]] = "test"
        elif acumulado < (f_test + f_val) * total:
            destino[nombres[k]] = "val"
        else:
            destino[nombres[k]] = "train"
        acumulado += cuentas[k]
    return np.array([destino[s] for s in satelites])


if SPLIT == "original":
    split = split_original
elif SPLIT == "grupos_1":
    split = particion_por_grupos(grupos, 1001)
elif SPLIT == "grupos_2":
    split = particion_por_grupos(grupos, 1002)
else:
    split = particion_por_satelite(satelites, grupos)

idx = {k: np.flatnonzero(split == k) for k in ("train", "val", "test")}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    if np.intersect1d(grupos[idx[a]], grupos[idx[b]]).size:
        raise ValueError(f"Hay grupos compartidos entre {a} y {b}.")
    if SPLIT == "tle" and np.intersect1d(satelites[idx[a]], satelites[idx[b]]).size:
        raise ValueError(f"Hay satélites compartidos entre {a} y {b}.")
info_split = {k: {"muestras": int(len(v)), "grupos": int(len(np.unique(grupos[v]))),
                  "satelites": int(len(np.unique(satelites[v])))} for k, v in idx.items()}
print("Partición:", json.dumps(info_split))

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


def crear_modelo_dos_ramas():
    """Mismo extractor (pesos compartidos) para cada estación y fusión tardía."""
    L = tf.keras.layers
    e = L.Input(shape=(LONGITUD, 2), name="entrada_extractor")
    x = L.Conv1D(32, 7, activation="relu", padding="same", name="shared_conv_1")(e)
    x = L.MaxPooling1D(2, name="shared_pool_1")(x)
    x = L.Conv1D(64, 5, activation="relu", padding="same", name="shared_conv_2")(x)
    x = L.MaxPooling1D(2, name="shared_pool_2")(x)
    x = L.Conv1D(128, 3, activation="relu", padding="same", name="shared_conv_3")(x)
    x = L.GlobalAveragePooling1D(name="shared_global_average_pooling")(x)
    extractor = tf.keras.Model(e, x, name="extractor_compartido")

    a = L.Input(shape=(LONGITUD, 2), name="entrada_obs1")
    b = L.Input(shape=(LONGITUD, 2), name="entrada_obs2")
    h = L.Concatenate(name="fusion_observatorios")([extractor(a), extractor(b)])
    h = L.Dense(64, activation="relu", name="dense_1")(h)
    h = L.Dropout(0.30, name="dropout")(h)
    s = L.Dense(4, activation="softmax", name="clasificacion")(h)
    return tf.keras.Model([a, b], s, name="cnn_dos_ramas_compartidas")


if EXPERIMENTO == "dos_ramas":
    model = crear_modelo_dos_ramas()
    entrada = lambda A: [A[:, :, 0:2], A[:, :, 2:4]]
else:
    model = crear_modelo_baseline(X_train.shape[2])
    entrada = lambda A: A

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

config = {
    "dataset": str(ARCHIVO_H5), "experimento": EXPERIMENTO, "split": SPLIT,
    "particion": info_split, "canales": nombres_canales.tolist(), "seed": SEED,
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

with open(DIR / f"{PREFIJO}_resultados.txt", "w", encoding="utf-8") as fh:
    fh.write("RESULTADOS BLOQUE A - CNN V3 - 100000 GRUPOS\n" + "=" * 78 + "\n")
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
