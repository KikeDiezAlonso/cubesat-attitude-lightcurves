# =============================================================================
# reevaluar_checkpoint.py   (tarea I1 de la revision, atiende R3.5)
#
# Que hace: para obs1, obs2 y fusion_temprana carga el modelo guardado en
# disco (mejor.keras = pesos de la epoca con menor val_loss) y el
# preprocesado.npz (media y desviacion por canal), rehace EXACTAMENTE el mismo
# test que entrenar_comparativa_V3_100000_300ep.py y recalcula exactitud,
# F1 macro y matriz de confusion. Despues lo compara con lo que se publico
# (resultados.txt y predicciones_test.npz).
#
# No entrena nada y no sobrescribe nada: escribe un unico informe nuevo en
# results/comparativa_300ep/reevaluacion_mejor_keras.txt
# =============================================================================

import os
import re
from pathlib import Path

import h5py
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"
import tensorflow as tf

ROOT = Path(os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset03")
ARCHIVO_H5 = ROOT / "data" / "cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5"
DIR_COMP = ROOT / "results" / "comparativa_300ep"
ARCHIVO_INFORME = DIR_COMP / "reevaluacion_mejor_keras.txt"

SEED = 12345
ETIQUETA = "max300ep_es20_rlr7"
BATCH_SIZE = 256
MODOS = ["free_euler", "lvlh_nadir", "sun_pointing", "inertial_pointing"]

# Mismos canales que el script original (seccion 5)
CANALES = {
    "obs1": [0, 1],
    "obs2": [2, 3],
    "fusion_temprana": [0, 1, 2, 3],
}

lineas = []  # todo lo que se imprime se guarda tambien en el informe


def log(*args):
    texto = " ".join(str(a) for a in args)
    print(texto, flush=True)
    lineas.append(texto)


def metricas(y_true, y_pred):
    """Exactitud, F1 macro y matriz, con las mismas formulas del original."""
    matriz = tf.math.confusion_matrix(y_true, y_pred, num_classes=4).numpy()
    f1s = []
    for c in range(4):
        tp = matriz[c, c]
        fp = matriz[:, c].sum() - tp
        fn = matriz[c, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
    exactitud = float(np.trace(matriz) / matriz.sum())
    return exactitud, float(np.mean(f1s)), matriz


def leer_publicado(archivo):
    """Saca 'Test accuracy', 'F1 macro' y 'Mejor epoca' de resultados.txt."""
    texto = archivo.read_text(encoding="utf-8")
    acc = float(re.search(r"Test accuracy:\s*([\d.]+)", texto).group(1))
    f1 = float(re.search(r"F1 macro:\s*([\d.]+)", texto).group(1))
    ep = int(re.search(r"Mejor epoca:\s*(\d+)", texto).group(1))
    ejec = int(re.search(r"Epocas ejecutadas:\s*(\d+)", texto).group(1))
    return acc, f1, ep, ejec


# -----------------------------------------------------------------------------
# 1. Versiones (para saber como se comporta restore_best_weights)
# -----------------------------------------------------------------------------
try:
    import keras
    version_keras = keras.__version__
except Exception:
    version_keras = "no se pudo importar keras"

log("=" * 78)
log("REEVALUACION CON mejor.keras  (I1 / R3.5)")
log("=" * 78)
log("TensorFlow:", tf.__version__)
log("Keras:", version_keras)
log("GPU:", tf.config.list_physical_devices("GPU"))

# -----------------------------------------------------------------------------
# 2. Cargar el HDF5 igual que el original (X, y, split, grupo)
# -----------------------------------------------------------------------------
log("Cargando", ARCHIVO_H5)
with h5py.File(ARCHIVO_H5, "r") as f:
    X = f["X"][:].astype(np.float32, copy=False)
    y = f["y"][:].astype(np.int32)
    split = np.array([
        v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
        for v in f["split"][:]
    ])
    grupos = f["grupo"][:].astype(np.int32)

train_mask = split == "train"
test_mask = split == "test"
y_test = y[test_mask]
grupos_test = grupos[test_mask]
log("Test:", int(test_mask.sum()), "curvas")

# -----------------------------------------------------------------------------
# 3. Un experimento cada vez
# -----------------------------------------------------------------------------
resumen = []

for exp, canales in CANALES.items():
    log()
    log("-" * 78)
    log("EXPERIMENTO:", exp)
    log("-" * 78)

    prefijo = f"cnn_V3_100000_{exp}_seed_{SEED}_{ETIQUETA}"
    carpeta = DIR_COMP / prefijo

    # 3a. Normalizacion: la guardada en preprocesado.npz ...
    pre = np.load(carpeta / f"{prefijo}_preprocesado.npz", allow_pickle=True)
    media = pre["media"].astype(np.float32)
    desviacion = pre["desviacion"].astype(np.float32)

    # ... y comprobamos que coincide con la que sale de recalcularla con train
    X_train = X[train_mask][:, :, canales]
    media_rec = X_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    desv_rec = X_train.std(axis=(0, 1), keepdims=True).astype(np.float32)
    del X_train
    log("Media guardada    :", media.reshape(-1))
    log("Media recalculada :", media_rec.reshape(-1))
    log("Desv. guardada    :", desviacion.reshape(-1))
    log("Desv. recalculada :", desv_rec.reshape(-1))
    log("Normalizacion identica:",
        bool(np.allclose(media, media_rec, rtol=1e-5, atol=1e-7)
             and np.allclose(desviacion, desv_rec, rtol=1e-5, atol=1e-7)))

    # 3b. Test normalizado exactamente como en el original
    X_test = X[test_mask][:, :, canales].copy()
    X_test -= media
    X_test /= desviacion + 1e-8

    # 3c. Modelo de la mejor epoca, leido del disco
    modelo = tf.keras.models.load_model(carpeta / f"{prefijo}_mejor.keras")
    prob = modelo.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(prob, axis=1).astype(np.int32)
    acc, f1, matriz = metricas(y_test, y_pred)

    # 3d. Lo publicado
    acc_pub, f1_pub, ep_pub, ejec_pub = leer_publicado(
        carpeta / f"{prefijo}_resultados.txt")
    pred_pub = np.load(carpeta / f"{prefijo}_predicciones_test.npz")
    mismo_orden = bool(np.array_equal(pred_pub["y_true"], y_test)
                       and np.array_equal(pred_pub["group_id"], grupos_test))
    coincidencia = float(np.mean(pred_pub["y_pred"] == y_pred))
    dif_prob = float(np.max(np.abs(pred_pub["probabilities"] - prob)))

    log("Epocas ejecutadas / mejor epoca (publicado):", ejec_pub, "/", ep_pub)
    log(f"Exactitud  mejor.keras = {acc:.8f}   publicada = {acc_pub:.8f}"
        f"   diferencia = {acc - acc_pub:+.8f}")
    log(f"F1 macro   mejor.keras = {f1:.8f}   publicado = {f1_pub:.8f}"
        f"   diferencia = {f1 - f1_pub:+.8f}")
    log("Mismo test (mismas etiquetas y grupos, mismo orden):", mismo_orden)
    log(f"Predicciones iguales a las publicadas: {100 * coincidencia:.4f} %")
    log(f"Max. diferencia en probabilidades: {dif_prob:.2e}")
    log("Matriz de confusion con mejor.keras (filas real, columnas predicha):")
    log(np.array2string(matriz))

    resumen.append((exp, acc, acc_pub, f1, f1_pub, coincidencia, dif_prob))
    del X_test, modelo
    tf.keras.backend.clear_session()

# -----------------------------------------------------------------------------
# 4. Resumen y veredicto
# -----------------------------------------------------------------------------
log()
log("=" * 78)
log("RESUMEN")
log("=" * 78)
log(f"{'experimento':<17}{'acc_mejor':>11}{'acc_pub':>11}"
    f"{'F1_mejor':>11}{'F1_pub':>11}{'%iguales':>10}{'max_dprob':>11}")
for exp, acc, accp, f1, f1p, coin, dp in resumen:
    log(f"{exp:<17}{acc:>11.6f}{accp:>11.6f}{f1:>11.6f}{f1p:>11.6f}"
        f"{100 * coin:>10.4f}{dp:>11.1e}")

log()
for exp, acc, accp, f1, f1p, coin, dp in resumen:
    # Tolerancia: pequenas diferencias numericas GPU pueden cambiar
    # alguna prediccion empatada; mas de 0.1 % ya seria otro modelo.
    if coin > 0.999 and dp < 1e-3:
        log(f"{exp}: lo publicado SE CALCULO con los pesos de mejor.keras.")
    else:
        log(f"{exp}: lo publicado NO corresponde a mejor.keras "
            f"(se evaluo con otros pesos).")

ARCHIVO_INFORME.write_text("\n".join(lineas) + "\n", encoding="utf-8")
print()
print("[OK] Informe guardado en", ARCHIVO_INFORME)
