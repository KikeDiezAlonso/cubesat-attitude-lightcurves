import os
import json
from pathlib import Path

import h5py
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

import tensorflow as tf


# =============================================================================
# 1. CONFIGURACION
# =============================================================================

ROOT = Path(
    os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset03"
)

ARCHIVO_H5 = (
    ROOT
    / "data"
    / "cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5"
)

EXPERIMENTO = os.environ.get(
    "CNN_EXPERIMENT",
    "fusion_temprana",
)

EXPERIMENTOS_VALIDOS = {
    "obs1",
    "obs2",
    "fusion_temprana",
}

if EXPERIMENTO not in EXPERIMENTOS_VALIDOS:
    raise ValueError(
        "Experimento no reconocido: "
        + EXPERIMENTO
    )

SEED = int(
    os.environ.get(
        "CNN_SEED",
        "12345",
    )
)

EPOCHS = int(
    os.environ.get(
        "CNN_EPOCHS",
        "300",
    )
)

BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 20
REDUCE_LR_PATIENCE = 7

MODOS = np.array([
    "free_euler",
    "lvlh_nadir",
    "sun_pointing",
    "inertial_pointing",
])

ETIQUETA_ENTRENAMIENTO = (
    f"max{EPOCHS}ep_es{EARLY_STOPPING_PATIENCE}_rlr{REDUCE_LR_PATIENCE}"
)

DIRECTORIO_RESULTADOS = (
    ROOT
    / "results"
    / "comparativa_300ep"
    / f"cnn_V3_100000_{EXPERIMENTO}_seed_{SEED}_{ETIQUETA_ENTRENAMIENTO}"
)

PREFIJO = (
    f"cnn_V3_100000_{EXPERIMENTO}_seed_{SEED}_{ETIQUETA_ENTRENAMIENTO}"
)

ARCHIVO_MODELO = (
    DIRECTORIO_RESULTADOS
    / f"{PREFIJO}_mejor.keras"
)

ARCHIVO_HISTORIAL = (
    DIRECTORIO_RESULTADOS
    / f"{PREFIJO}_historial.csv"
)

ARCHIVO_PREPROCESADO = (
    DIRECTORIO_RESULTADOS
    / f"{PREFIJO}_preprocesado.npz"
)

ARCHIVO_RESULTADOS = (
    DIRECTORIO_RESULTADOS
    / f"{PREFIJO}_resultados.txt"
)

ARCHIVO_MATRIZ = (
    DIRECTORIO_RESULTADOS
    / f"{PREFIJO}_matriz_confusion.txt"
)

ARCHIVO_PREDICCIONES = (
    DIRECTORIO_RESULTADOS
    / f"{PREFIJO}_predicciones_test.npz"
)

ARCHIVO_CONFIGURACION = (
    DIRECTORIO_RESULTADOS
    / f"{PREFIJO}_config.json"
)


# =============================================================================
# 2. REPRODUCIBILIDAD
# =============================================================================

tf.keras.utils.set_random_seed(SEED)

if DIRECTORIO_RESULTADOS.exists():
    raise FileExistsError(
        "El directorio de resultados ya existe y no se sobrescribira:\n"
        + str(DIRECTORIO_RESULTADOS)
    )
DIRECTORIO_RESULTADOS.mkdir(
    parents=True,
    exist_ok=False,
)


# =============================================================================
# 3. INFORMACION INICIAL
# =============================================================================

print("=" * 78)
print("COMPARATIVA CNN V3.1 - 100000 GRUPOS - MAXIMO 300 EPOCAS")
print("=" * 78)
print("Experimento:", EXPERIMENTO)
print("TensorFlow:", tf.__version__)
print(
    "GPU disponibles:",
    tf.config.list_physical_devices("GPU"),
)
print("Dataset:", ARCHIVO_H5)
print("Resultados:", DIRECTORIO_RESULTADOS)
print("Seed:", SEED)
print("Batch size:", BATCH_SIZE)
print("Epocas maximas:", EPOCHS)

if not ARCHIVO_H5.exists():
    raise FileNotFoundError(
        "No existe el HDF5:\n"
        + str(ARCHIVO_H5)
    )


# =============================================================================
# 4. CARGAR EL HDF5
# =============================================================================

print()
print("Cargando el dataset...")

with h5py.File(
    ARCHIVO_H5,
    "r",
) as f:

    obligatorios = {
        "X",
        "y",
        "split",
        "grupo",
        "accepted_groups",
        "rejected_groups",
        "channel_names",
    }

    faltantes = obligatorios - set(f.keys())

    if faltantes:
        raise KeyError(
            "Faltan datasets obligatorios: "
            + str(sorted(faltantes))
        )

    print("Forma original de X:", f["X"].shape)
    print("Tipo original de X:", f["X"].dtype)

    X = f["X"][:].astype(
        np.float32,
        copy=False,
    )

    y = f["y"][:].astype(
        np.int32
    )

    split = np.array([
        valor.decode("utf-8")
        if isinstance(
            valor,
            (bytes, np.bytes_),
        )
        else str(valor)
        for valor in f["split"][:]
    ])

    grupos = f["grupo"][:].astype(
        np.int32
    )

    nombres_canales_originales = np.array([
        valor.decode("utf-8")
        if isinstance(
            valor,
            (bytes, np.bytes_),
        )
        else str(valor)
        for valor in f["channel_names"][:]
    ])

    accepted_groups = int(
        f["accepted_groups"][()]
    )

    rejected_groups = int(
        f["rejected_groups"][()]
    )

    if "config_json" in f:
        config_simulador = f["config_json"][()]

        if isinstance(
            config_simulador,
            (bytes, np.bytes_),
        ):
            config_simulador = (
                config_simulador.decode(
                    "utf-8"
                )
            )
    else:
        config_simulador = None


# =============================================================================
# 5. SELECCIONAR CANALES
# =============================================================================

if EXPERIMENTO == "obs1":
    indices_canales = [0, 1]

elif EXPERIMENTO == "obs2":
    indices_canales = [2, 3]

else:
    indices_canales = [0, 1, 2, 3]

X = X[:, :, indices_canales]

nombres_canales = (
    nombres_canales_originales[
        indices_canales
    ]
)

print()
print("Canales seleccionados:")
print(nombres_canales.tolist())
print("Forma tras seleccionar canales:", X.shape)


# =============================================================================
# 6. VALIDACIONES
# =============================================================================

if X.ndim != 3:
    raise ValueError(
        "X debe tener tres dimensiones."
    )

if X.shape[1] != 300:
    raise ValueError(
        "Se esperaban 300 instantes."
    )

numero_canales = (
    2
    if EXPERIMENTO in {"obs1", "obs2"}
    else 4
)

if X.shape[2] != numero_canales:
    raise ValueError(
        "Número incorrecto de canales."
    )

if not (
    len(X)
    == len(y)
    == len(split)
    == len(grupos)
):
    raise ValueError(
        "X, y, split y grupo tienen longitudes distintas."
    )

if not np.all(np.isfinite(X)):
    raise ValueError(
        "X contiene NaN o infinitos."
    )

if set(np.unique(y).tolist()) != {
    0,
    1,
    2,
    3,
}:
    raise ValueError(
        "Las etiquetas deben ser 0, 1, 2 y 3."
    )


# =============================================================================
# 7. SEPARAR TRAIN, VALIDATION Y TEST
# =============================================================================

train_mask = split == "train"
val_mask = split == "val"
test_mask = split == "test"

X_train = X[train_mask]
y_train = y[train_mask]
groups_train = grupos[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]
groups_val = grupos[val_mask]

X_test = X[test_mask]
y_test = y[test_mask]
groups_test = grupos[test_mask]

del X
del y
del split
del grupos
del train_mask
del val_mask
del test_mask

print()
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

set_train = set(groups_train.tolist())
set_val = set(groups_val.tolist())
set_test = set(groups_test.tolist())

if not set_train.isdisjoint(set_val):
    raise ValueError(
        "Hay grupos compartidos entre train y validation."
    )

if not set_train.isdisjoint(set_test):
    raise ValueError(
        "Hay grupos compartidos entre train y test."
    )

if not set_val.isdisjoint(set_test):
    raise ValueError(
        "Hay grupos compartidos entre validation y test."
    )

print(
    "[OK] No hay grupos compartidos entre los splits."
)

groups_test_guardados = groups_test.copy()

del groups_train
del groups_val
del groups_test
del set_train
del set_val
del set_test


# =============================================================================
# 8. NORMALIZACION GLOBAL POR CANAL
# =============================================================================

media = X_train.mean(
    axis=(0, 1),
    keepdims=True,
).astype(
    np.float32
)

desviacion = X_train.std(
    axis=(0, 1),
    keepdims=True,
).astype(
    np.float32
)

if not np.all(np.isfinite(media)):
    raise ValueError(
        "La media contiene valores no finitos."
    )

if not np.all(np.isfinite(desviacion)):
    raise ValueError(
        "La desviación contiene valores no finitos."
    )

if np.any(desviacion < 1e-12):
    raise ValueError(
        "Algún canal tiene desviación prácticamente nula."
    )

print()
print(
    "Media por canal:",
    media.reshape(-1),
)

print(
    "Desviación por canal:",
    desviacion.reshape(-1),
)

X_train -= media
X_train /= desviacion + 1e-8

X_val -= media
X_val /= desviacion + 1e-8

X_test -= media
X_test /= desviacion + 1e-8

np.savez(
    ARCHIVO_PREPROCESADO,
    media=media,
    desviacion=desviacion,
    modos=MODOS,
    canales=nombres_canales,
    experimento=EXPERIMENTO,
    longitud_temporal=300,
    numero_canales=numero_canales,
    seed=SEED,
)


# =============================================================================
# 9. MODELO BASELINE
# =============================================================================

def crear_modelo_baseline(n_canales):

    return tf.keras.Sequential([
        tf.keras.layers.Input(
            shape=(300, n_canales),
            name="entrada",
        ),

        tf.keras.layers.Conv1D(
            filters=32,
            kernel_size=7,
            activation="relu",
            padding="same",
            name="conv_1",
        ),

        tf.keras.layers.MaxPooling1D(
            pool_size=2,
            name="pool_1",
        ),

        tf.keras.layers.Conv1D(
            filters=64,
            kernel_size=5,
            activation="relu",
            padding="same",
            name="conv_2",
        ),

        tf.keras.layers.MaxPooling1D(
            pool_size=2,
            name="pool_2",
        ),

        tf.keras.layers.Conv1D(
            filters=128,
            kernel_size=3,
            activation="relu",
            padding="same",
            name="conv_3",
        ),

        tf.keras.layers.GlobalAveragePooling1D(
            name="global_average_pooling",
        ),

        tf.keras.layers.Dense(
            units=64,
            activation="relu",
            name="dense_1",
        ),

        tf.keras.layers.Dropout(
            rate=0.30,
            name="dropout",
        ),

        tf.keras.layers.Dense(
            units=4,
            activation="softmax",
            name="clasificacion",
        ),
    ])


# =============================================================================
# 10. MODELO DE DOS RAMAS CON PESOS COMPARTIDOS
# =============================================================================

def crear_extractor_compartido():

    entrada = tf.keras.layers.Input(
        shape=(300, 2),
        name="entrada_extractor",
    )

    x = tf.keras.layers.Conv1D(
        filters=32,
        kernel_size=7,
        activation="relu",
        padding="same",
        name="shared_conv_1",
    )(entrada)

    x = tf.keras.layers.MaxPooling1D(
        pool_size=2,
        name="shared_pool_1",
    )(x)

    x = tf.keras.layers.Conv1D(
        filters=64,
        kernel_size=5,
        activation="relu",
        padding="same",
        name="shared_conv_2",
    )(x)

    x = tf.keras.layers.MaxPooling1D(
        pool_size=2,
        name="shared_pool_2",
    )(x)

    x = tf.keras.layers.Conv1D(
        filters=128,
        kernel_size=3,
        activation="relu",
        padding="same",
        name="shared_conv_3",
    )(x)

    salida = tf.keras.layers.GlobalAveragePooling1D(
        name="shared_global_average_pooling",
    )(x)

    return tf.keras.Model(
        inputs=entrada,
        outputs=salida,
        name="extractor_compartido",
    )


def crear_modelo_dos_ramas():

    entrada_obs1 = tf.keras.layers.Input(
        shape=(300, 2),
        name="entrada_obs1",
    )

    entrada_obs2 = tf.keras.layers.Input(
        shape=(300, 2),
        name="entrada_obs2",
    )

    extractor = crear_extractor_compartido()

    caracteristicas_obs1 = extractor(
        entrada_obs1
    )

    caracteristicas_obs2 = extractor(
        entrada_obs2
    )

    fusion = tf.keras.layers.Concatenate(
        name="fusion_observatorios",
    )([
        caracteristicas_obs1,
        caracteristicas_obs2,
    ])

    x = tf.keras.layers.Dense(
        units=64,
        activation="relu",
        name="dense_1",
    )(fusion)

    x = tf.keras.layers.Dropout(
        rate=0.30,
        name="dropout",
    )(x)

    salida = tf.keras.layers.Dense(
        units=4,
        activation="softmax",
        name="clasificacion",
    )(x)

    return tf.keras.Model(
        inputs=[
            entrada_obs1,
            entrada_obs2,
        ],
        outputs=salida,
        name="cnn_dos_ramas_compartidas",
    )


model = crear_modelo_baseline(
    n_canales=numero_canales
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()


# =============================================================================
# 11. PREPARAR ENTRADAS
# =============================================================================

entrada_train = X_train
entrada_val = X_val
entrada_test = X_test


# =============================================================================
# 12. GUARDAR CONFIGURACION
# =============================================================================

config_entrenamiento = {
    "dataset": str(ARCHIVO_H5),
    "experimento": EXPERIMENTO,
    "canales": nombres_canales.tolist(),
    "directorio_resultados": str(
        DIRECTORIO_RESULTADOS
    ),
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "epochs_maximas": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "early_stopping_patience": (
        EARLY_STOPPING_PATIENCE
    ),
    "reduce_lr_patience": (
        REDUCE_LR_PATIENCE
    ),
    "train_shape": list(
        X_train.shape
    ),
    "validation_shape": list(
        X_val.shape
    ),
    "test_shape": list(
        X_test.shape
    ),
    "numero_parametros": int(
        model.count_params()
    ),
    "protocolo_entrenamiento": ETIQUETA_ENTRENAMIENTO,
    "reduce_lr_factor": 0.5,
    "min_learning_rate": 1e-6,
    "pesos_compartidos": False,
    "simulador_config_json": (
        config_simulador
    ),
}

with open(
    ARCHIVO_CONFIGURACION,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        config_entrenamiento,
        f,
        indent=2,
        ensure_ascii=False,
    )


# =============================================================================
# 13. CALLBACKS
# =============================================================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=ARCHIVO_MODELO,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),

    tf.keras.callbacks.CSVLogger(
        filename=ARCHIVO_HISTORIAL,
        separator=",",
        append=False,
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=REDUCE_LR_PATIENCE,
        min_lr=1e-6,
        verbose=1,
    ),
]


# =============================================================================
# 14. ENTRENAMIENTO
# =============================================================================

print()
print("=" * 78)
print("INICIANDO ENTRENAMIENTO")
print("Experimento:", EXPERIMENTO)
print("=" * 78)

history = model.fit(
    entrada_train,
    y_train,
    validation_data=(
        entrada_val,
        y_val,
    ),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=callbacks,
    verbose=2,
)


# =============================================================================
# 15. EVALUACION
# =============================================================================

# Corregido 24/11/2026 (revision, I1/R3.5): el test se evalua SIEMPRE con los
# pesos de la mejor epoca, recargando mejor.keras desde disco. Antes se usaba
# el modelo en memoria, que solo tiene esos pesos si EarlyStopping los
# restaura, y eso depende de la version de Keras cuando se llega al limite
# de epocas sin que salte el early stopping.

if not ARCHIVO_MODELO.exists():
    raise FileNotFoundError(
        "No existe el checkpoint de la mejor epoca:\n"
        + str(ARCHIVO_MODELO)
    )

print()
print("Recargando la mejor epoca desde:", ARCHIVO_MODELO)

model = tf.keras.models.load_model(
    ARCHIVO_MODELO
)

test_loss, test_accuracy = model.evaluate(
    entrada_test,
    y_test,
    batch_size=BATCH_SIZE,
    verbose=2,
)

mejor_epoca = int(
    np.argmin(
        history.history["val_loss"]
    )
    + 1
)

mejor_val_loss = float(
    np.min(
        history.history["val_loss"]
    )
)

mejor_val_accuracy = float(
    history.history["val_accuracy"][
        mejor_epoca - 1
    ]
)

probabilidades = model.predict(
    entrada_test,
    batch_size=BATCH_SIZE,
    verbose=2,
)

y_pred = np.argmax(
    probabilidades,
    axis=1,
).astype(
    np.int32
)

matriz = tf.math.confusion_matrix(
    y_test,
    y_pred,
    num_classes=4,
).numpy()

np.savetxt(
    ARCHIVO_MATRIZ,
    matriz,
    fmt="%d",
    header=(
        "Filas: clase real. "
        "Columnas: clase predicha.\n"
        "Orden: free_euler, lvlh_nadir, "
        "sun_pointing, inertial_pointing"
    ),
)


# =============================================================================
# 16. METRICAS
# =============================================================================

resultados_clase = []

for clase in range(4):

    tp = int(matriz[clase, clase])

    fp = int(
        np.sum(matriz[:, clase])
        - tp
    )

    fn = int(
        np.sum(matriz[clase, :])
        - tp
    )

    support = int(
        np.sum(matriz[clase, :])
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2.0
        * precision
        * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    resultados_clase.append({
        "modo": str(MODOS[clase]),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "correctas": tp,
        "support": support,
    })

precision_macro = float(
    np.mean([
        resultado["precision"]
        for resultado in resultados_clase
    ])
)

recall_macro = float(
    np.mean([
        resultado["recall"]
        for resultado in resultados_clase
    ])
)

f1_macro = float(
    np.mean([
        resultado["f1"]
        for resultado in resultados_clase
    ])
)

lvlh_como_inercial = int(
    matriz[1, 3]
)

inercial_como_lvlh = int(
    matriz[3, 1]
)

total_lvlh = int(
    np.sum(matriz[1, :])
)

total_inercial = int(
    np.sum(matriz[3, :])
)

fraccion_lvlh_como_inercial = (
    lvlh_como_inercial / total_lvlh
    if total_lvlh > 0
    else 0.0
)

fraccion_inercial_como_lvlh = (
    inercial_como_lvlh / total_inercial
    if total_inercial > 0
    else 0.0
)

np.savez(
    ARCHIVO_PREDICCIONES,
    y_true=y_test,
    y_pred=y_pred,
    probabilities=probabilidades.astype(
        np.float32
    ),
    group_id=groups_test_guardados,
    class_names=MODOS,
)


# =============================================================================
# 17. GUARDAR RESUMEN
# =============================================================================

with open(
    ARCHIVO_RESULTADOS,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "RESULTADOS COMPARATIVA CNN V3.1 "
        "100000 GRUPOS - PROTOCOLO 300 EPOCAS\n"
    )

    f.write("=" * 78 + "\n")
    f.write(f"Experimento: {EXPERIMENTO}\n")
    f.write(f"Dataset: {ARCHIVO_H5}\n")
    f.write(f"Seed: {SEED}\n")
    f.write(
        f"Canales: {nombres_canales.tolist()}\n"
    )
    f.write(
        f"Grupos aceptados: {accepted_groups}\n"
    )
    f.write(
        f"Grupos rechazados: {rejected_groups}\n"
    )
    f.write(f"Train: {X_train.shape}\n")
    f.write(f"Validation: {X_val.shape}\n")
    f.write(f"Test: {X_test.shape}\n")
    f.write(
        f"Parametros del modelo: "
        f"{model.count_params()}\n"
    )
    f.write(f"Batch size: {BATCH_SIZE}\n")
    f.write(
        "Epocas ejecutadas: "
        f"{len(history.history['loss'])}\n"
    )
    f.write(f"Mejor epoca: {mejor_epoca}\n")
    f.write(
        "Modelo evaluado en test: "
        f"{ARCHIVO_MODELO.name} (recargado de disco)\n"
    )
    f.write(
        f"Mejor validation loss: "
        f"{mejor_val_loss:.8f}\n"
    )
    f.write(
        "Validation accuracy en mejor epoca: "
        f"{mejor_val_accuracy:.8f}\n"
    )
    f.write(
        f"Test loss: {test_loss:.8f}\n"
    )
    f.write(
        f"Test accuracy: {test_accuracy:.8f}\n"
    )
    f.write(
        f"Precision macro: {precision_macro:.8f}\n"
    )
    f.write(
        f"Recall macro: {recall_macro:.8f}\n"
    )
    f.write(
        f"F1 macro: {f1_macro:.8f}\n"
    )

    f.write("\nMetricas por clase:\n")

    for resultado in resultados_clase:
        f.write(
            "{:<20s} "
            "precision={:.8f} "
            "recall={:.8f} "
            "f1={:.8f} "
            "correctas={} "
            "support={}\n".format(
                resultado["modo"],
                resultado["precision"],
                resultado["recall"],
                resultado["f1"],
                resultado["correctas"],
                resultado["support"],
            )
        )

    f.write(
        "\nConfusion LVLH-inercial:\n"
    )

    f.write(
        "LVLH predicho como inercial: "
        "{} de {} ({:.8f})\n".format(
            lvlh_como_inercial,
            total_lvlh,
            fraccion_lvlh_como_inercial,
        )
    )

    f.write(
        "Inercial predicho como LVLH: "
        "{} de {} ({:.8f})\n".format(
            inercial_como_lvlh,
            total_inercial,
            fraccion_inercial_como_lvlh,
        )
    )

    f.write("\nMatriz de confusion:\n")
    f.write(np.array2string(matriz))
    f.write("\n")


# =============================================================================
# 18. MOSTRAR RESULTADOS
# =============================================================================

print()
print("=" * 78)
print("RESULTADOS FINALES")
print("=" * 78)
print("Experimento:", EXPERIMENTO)
print("Mejor epoca:", mejor_epoca)
print(
    "Test accuracy: {:.6f}".format(
        test_accuracy
    )
)
print(
    "F1 macro: {:.6f}".format(
        f1_macro
    )
)

for resultado in resultados_clase:
    print(
        "{:<20s} "
        "precision={:.4f} "
        "recall={:.4f} "
        "f1={:.4f}".format(
            resultado["modo"],
            resultado["precision"],
            resultado["recall"],
            resultado["f1"],
        )
    )

print()
print(
    "LVLH -> inercial:",
    lvlh_como_inercial,
    "de",
    total_lvlh,
)

print(
    "Inercial -> LVLH:",
    inercial_como_lvlh,
    "de",
    total_inercial,
)

print()
print("Matriz de confusion:")
print(matriz)
print()
print("[OK] ENTRENAMIENTO FINALIZADO")