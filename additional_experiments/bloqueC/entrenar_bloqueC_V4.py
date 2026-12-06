"""
Bloque C de la revisión de Mathematics: entrenamientos sobre los datasets V4
(D-base, D-euler, D-ap1) con la partición por grupos guardada en el HDF5.

Parte de generalizacion_satelite/entrenar_generalizacion_V4.py. La red, el
preprocesado y el protocolo (300 épocas máx., EarlyStopping 20,
ReduceLROnPlateau 7, batch 256, lr 1e-3, evaluación de mejor.keras recargado de
disco) son EXACTAMENTE los del artículo. Lo nuevo es que los canales de entrada
se pueden RECONSTRUIR desde las variables crudas que guarda V4 por estación
(magnitud aparente sin ruido, extinción, distancia), con otro modelo de ruido,
otra longitud de ventana o una estación duplicada:

    Δm(t) = m(t) - A(t) - 5 log10(d(t) / d_ref),   y luego se le resta su media

que es la misma fórmula del simulador (normalize_magnitude_curve). Antes de usar
nada reconstruido, el script comprueba que con el ruido ORIGINAL la
reconstrucción reproduce la X guardada; si no, se detiene.

  CNN_H5          HDF5 V4 (por defecto dataset04/data/D-base_V4.h5)
  CNN_VARIANTE    una de VARIANTES (abajo)
  CNN_SEED        semilla de la red (inicialización y orden de lotes)
  CNN_SEMILLA_RUIDO  semilla de las nuevas realizaciones de ruido (fija: 4242),
                  igual para todas las semillas de la red
  CNN_ROBUSTEZ    1 = al acabar, evaluar el modelo en test con desfases entre
                  estaciones y errores de corrección (R3.8), sin reentrenar
  CNN_MAX_GRUPOS  solo para pruebas: usar un subconjunto de grupos

Revisor que atiende cada variante:
  obs1, obs2, fusion            referencia (y R3.4b en D-euler y D-ap1)
  coincidentes_obs1             R3.1b: geometría de Obs1 con dos ruidos independientes
  obs1_150, fusion_150          R3.2: 1 estación × 300 s frente a 2 estaciones × 150 s
  *_sinruido                    R3.3 / R1.5: sin ruido
  fusion_sigma_distancia        R3.3: σ que solo depende de la distancia y la extinción
  fusion_sigma_constante        R3.3: la misma σ en todas las curvas (varianza igualada)
  fusion_solo_dm, _solo_cosphi  R1.5: ablación de canales
  *_snr3, *_snr30               R1.6: curva frente a SNR_ref (10 es la referencia)
"""

import os
import json
import time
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
DIR_RESULTADOS = Path(os.environ.get("CNN_RESULTS", str(ROOT / "results" / "bloqueC")))

VARIANTE = os.environ.get("CNN_VARIANTE", "fusion")
SEED = int(os.environ.get("CNN_SEED", "12345"))
SEMILLA_RUIDO = int(os.environ.get("CNN_SEMILLA_RUIDO", "4242"))
ROBUSTEZ = os.environ.get("CNN_ROBUSTEZ", "0") == "1"
EPOCHS = int(os.environ.get("CNN_EPOCHS", "300"))
MAX_GRUPOS = int(os.environ.get("CNN_MAX_GRUPOS", "0"))

BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 20
REDUCE_LR_PATIENCE = 7

# Canales: ("dm", estación, ruido) o ("cp", estación).
#   ruido: original   la realización guardada en el HDF5 (la de X)
#          nueva      otra realización con el MISMO modelo de ruido (σ = 1,0857/SNR)
#          ninguno    sin ruido
#          snrK       σ = 1,0857/SNR con SNR_ref = K (el dataset usa SNR_ref = 10)
#          distancia  σ calculada con una magnitud que solo depende de d y A
#          constante  σ igual en todos los puntos y curvas
DM1, CP1 = ("dm", 1, "original"), ("cp", 1)
DM2, CP2 = ("dm", 2, "original"), ("cp", 2)


def dm(est, ruido):
    return ("dm", est, ruido)


VARIANTES = {
    "obs1":                   dict(canales=[DM1, CP1]),
    "obs2":                   dict(canales=[DM2, CP2]),
    "fusion":                 dict(canales=[DM1, CP1, DM2, CP2]),
    "coincidentes_obs1":      dict(canales=[DM1, CP1, dm(1, "nueva"), CP1]),
    "obs1_150":               dict(canales=[DM1, CP1], longitud=150),
    "fusion_150":             dict(canales=[DM1, CP1, DM2, CP2], longitud=150),
    "obs1_sinruido":          dict(canales=[dm(1, "ninguno"), CP1]),
    "fusion_sinruido":        dict(canales=[dm(1, "ninguno"), CP1, dm(2, "ninguno"), CP2]),
    "fusion_sigma_distancia": dict(canales=[dm(1, "distancia"), CP1, dm(2, "distancia"), CP2]),
    "fusion_sigma_constante": dict(canales=[dm(1, "constante"), CP1, dm(2, "constante"), CP2]),
    "fusion_solo_dm":         dict(canales=[DM1, DM2]),
    "fusion_solo_cosphi":     dict(canales=[CP1, CP2]),
    "obs1_snr3":              dict(canales=[dm(1, "snr3"), CP1]),
    "fusion_snr3":            dict(canales=[dm(1, "snr3"), CP1, dm(2, "snr3"), CP2]),
    "obs1_snr30":             dict(canales=[dm(1, "snr30"), CP1]),
    "fusion_snr30":           dict(canales=[dm(1, "snr30"), CP1, dm(2, "snr30"), CP2]),
}
if VARIANTE not in VARIANTES:
    raise ValueError(f"Variante no reconocida: {VARIANTE}. Opciones: {sorted(VARIANTES)}")
CANALES = VARIANTES[VARIANTE]["canales"]
LONGITUD = int(VARIANTES[VARIANTE].get("longitud", 300))
# Se puede usar la X guardada tal cual (sin reconstruir) si la variante solo usa
# canales originales con la ventana completa.
USA_X_GUARDADA = LONGITUD == 300 and all(c[0] == "cp" or c[2] == "original" for c in CANALES)
if ROBUSTEZ and not USA_X_GUARDADA:
    raise ValueError("CNN_ROBUSTEZ=1 solo tiene sentido con canales originales y 300 s.")

# R3.8: perturbaciones de test (el modelo se entrena con datos ideales).
DESFASES_S = [1, 2, 3, 4, 5]                 # retraso del reloj de Obs2
ERRORES_CORRECCION_MAG = [0.05, 0.10]        # RMS del error de corrección
TAU_ERROR_CORRECCION_S = 60.0                # tiempo de correlación del error

MODOS = np.array(["free_euler", "lvlh_nadir", "sun_pointing", "inertial_pointing"])
DATASET = ARCHIVO_H5.stem
ETIQUETA = f"max{EPOCHS}ep_es{EARLY_STOPPING_PATIENCE}_rlr{REDUCE_LR_PATIENCE}"
SUB = f"_sub{MAX_GRUPOS}grupos" if MAX_GRUPOS > 0 else ""
PREFIJO = f"cnn_{DATASET}{SUB}_{VARIANTE}_seed_{SEED}_{ETIQUETA}"
DIR = DIR_RESULTADOS / PREFIJO

# Relanzar es seguro: si ya terminó, no se repite; si quedó a medias, se aparta.
if (DIR / f"{PREFIJO}_resultados.txt").exists():
    print(f"[YA HECHO] {DIR}\nNo se repite. Bórralo a mano si quieres rehacerlo.")
    raise SystemExit(0)
if DIR.exists():
    aparte = DIR.with_name(DIR.name + time.strftime(".incompleto_%Y%m%d_%H%M%S"))
    DIR.rename(aparte)
    print(f"AVISO: había un intento incompleto; se ha movido a {aparte}")
DIR.mkdir(parents=True)

tf.keras.utils.set_random_seed(SEED)

print("=" * 78)
print("BLOQUE C - CNN - DATASETS V4 (partición por grupos)")
print("=" * 78)
print("Variante:", VARIANTE, "| Canales:", CANALES, "| Longitud:", LONGITUD, "s")
print("Semilla red:", SEED, "| Semilla ruido:", SEMILLA_RUIDO, "| Robustez R3.8:", ROBUSTEZ)
print("TensorFlow:", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
print("Dataset:", ARCHIVO_H5)
print("Resultados:", DIR)


# =============================================================================
# 2. CARGA
# =============================================================================

def _txt(a):
    return np.array([v.decode("utf-8").strip() if isinstance(v, (bytes, np.bytes_)) else str(v).strip()
                     for v in a])


t0 = time.time()
with h5py.File(ARCHIVO_H5, "r") as f:
    if not bool(f.attrs.get("complete", True)):
        print("AVISO: el HDF5 no está marcado como completo (attrs['complete'] = False).")
    cfg_sim = json.loads(f.attrs["config_json"])
    D_REF = float(cfg_sim["distancia_referencia_m"])
    SNR_REF = float(cfg_sim["snr_referencia"])
    MAG_REF_SNR = float(cfg_sim["magnitud_referencia_snr"])

    y = f["y"][:].astype(np.int32)
    split = _txt(f["split"][:])
    grupos = f["grupo"][:].astype(np.int32)
    satelites = _txt(f["satelite"][:])
    sel = np.ones(len(y), dtype=bool)
    if MAX_GRUPOS > 0:
        unicos = np.unique(grupos)
        if MAX_GRUPOS < len(unicos):
            elegidos = np.random.default_rng(777).choice(unicos, MAX_GRUPOS, replace=False)
            sel = np.isin(grupos, elegidos)
    y, split, grupos, satelites = y[sel], split[sel], grupos[sel], satelites[sel]

    X_guardada = f["X"][:].astype(np.float32, copy=False)[sel]      # (N, 300, 4)
    necesita_crudas = (not USA_X_GUARDADA) or ROBUSTEZ
    crudas = {}
    if necesita_crudas:
        for est, suf, sufd in ((1, "", "_m"), (2, "_obs2", "_obs2_m")):
            crudas[est] = {
                "m_obs": f["observed_magnitude" + suf][:][sel].astype(np.float64),
                "m_app": f["apparent_magnitude" + suf][:][sel].astype(np.float64),
                "ext": f["extinction" + suf][:][sel].astype(np.float64),
                "dist": f["distance" + sufd][:][sel].astype(np.float64),
                "sigma": f["sigma_mag" + suf][:][sel].astype(np.float64),
            }
print(f"Lectura: {time.time() - t0:.0f} s | curvas: {len(y)} | grupos: {len(np.unique(grupos))}")

if set(np.unique(y).tolist()) != {0, 1, 2, 3}:
    raise ValueError("Las etiquetas deben ser 0, 1, 2 y 3.")
if not np.all(np.isfinite(X_guardada)):
    raise ValueError("X contiene NaN o infinitos.")

idx = {k: np.flatnonzero(split == k) for k in ("train", "val", "test")}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    if np.intersect1d(grupos[idx[a]], grupos[idx[b]]).size:
        raise ValueError(f"Hay grupos compartidos entre {a} y {b}.")
info_split = {k: {"muestras": int(len(v)), "grupos": int(len(np.unique(grupos[v])))} for k, v in idx.items()}
print("Partición (grupos guardada):", json.dumps(info_split))


# =============================================================================
# 3. CONSTRUCCIÓN DE LOS CANALES
# =============================================================================

def delta_mag(m, ext, dist, L):
    """Δm del simulador (normalize_magnitude_curve) sobre los primeros L segundos."""
    x = m[:, :L] - ext[:, :L] - 5.0 * np.log10(dist[:, :L] / D_REF)
    return x - x.mean(axis=1, keepdims=True)


def snr_de(m, snr_ref):
    return snr_ref * 10.0 ** (-0.4 * (m - MAG_REF_SNR))


# Constantes de los modelos de ruido de control (se calculan con TRAIN).
CTE = {}
if crudas:
    tr = idx["train"]
    # 'distancia': magnitud de un objeto «medio» que solo cambia con d y A:
    #   m_d(t) = M0 + 5 log10(d/d_ref) + A(t), con M0 = mediana de la magnitud
    #   reducida media de las curvas de train (las dos estaciones).
    red = [np.mean(crudas[e]["m_app"][tr] - crudas[e]["ext"][tr]
                   - 5.0 * np.log10(crudas[e]["dist"][tr] / D_REF), axis=1) for e in (1, 2)]
    CTE["M0"] = float(np.median(np.concatenate(red)))
    # 'constante': mediana de σ de todos los puntos de train (las dos estaciones).
    CTE["sigma0"] = float(np.median(np.concatenate([crudas[e]["sigma"][tr].ravel() for e in (1, 2)])))
    print(f"Constantes de control: M0 = {CTE['M0']:.3f} mag | sigma0 = {CTE['sigma0']:.4f} mag")

    # Comprobación: con el ruido original, la reconstrucción debe dar la X guardada.
    for e, col in ((1, 0), (2, 2)):
        rec = delta_mag(crudas[e]["m_obs"], crudas[e]["ext"], crudas[e]["dist"], 300)
        dif = float(np.max(np.abs(rec - X_guardada[:, :, col])))
        print(f"Comprobación reconstrucción Obs{e}: máx |Δm_rec - X| = {dif:.2e} mag")
        if dif > 1e-3:
            raise RuntimeError("La reconstrucción de Δm no reproduce la X guardada. "
                               "No se sigue: avisa a Claude con este log.")

CODIGO_RUIDO = {"nueva": 1, "snr3": 2, "snr30": 3, "distancia": 4, "constante": 5}


def magnitud_con_ruido(est, ruido):
    """Magnitud aparente observada de la estación 'est' con el modelo de ruido dado."""
    c = crudas[est]
    if ruido == "original":
        return c["m_obs"]
    if ruido == "ninguno":
        return c["m_app"]
    # Generador propio por (estación, modelo de ruido): así obs1_snr3 y
    # fusion_snr3 comparten la misma realización de Obs1.
    rng = np.random.default_rng([SEMILLA_RUIDO, est, CODIGO_RUIDO[ruido]])
    if ruido == "nueva":
        sigma = 1.0857 / snr_de(c["m_app"], SNR_REF)
    elif ruido.startswith("snr"):
        sigma = 1.0857 / snr_de(c["m_app"], float(ruido[3:]))
    elif ruido == "distancia":
        m_d = CTE["M0"] + 5.0 * np.log10(c["dist"] / D_REF) + c["ext"]
        sigma = 1.0857 / snr_de(m_d, SNR_REF)
    elif ruido == "constante":
        sigma = np.full_like(c["m_app"], CTE["sigma0"])
    else:
        raise ValueError(ruido)
    return c["m_app"] + rng.normal(0.0, 1.0, size=sigma.shape) * sigma


def construir_X(L=LONGITUD):
    if USA_X_GUARDADA:
        col = {DM1: 0, CP1: 1, DM2: 2, CP2: 3}
        return np.ascontiguousarray(X_guardada[:, :L, [col[c] for c in CANALES]])
    out = []
    for c in CANALES:
        if c[0] == "cp":
            out.append(X_guardada[:, :L, 1 if c[1] == 1 else 3].astype(np.float64))
        else:
            m = magnitud_con_ruido(c[1], c[2])
            out.append(delta_mag(m, crudas[c[1]]["ext"], crudas[c[1]]["dist"], L))
    return np.stack(out, axis=2).astype(np.float32)


X = construir_X()
nombres_canales = [("Δm" if c[0] == "dm" else "cosφ") + f"_obs{c[1]}" + (f"[{c[2]}]" if c[0] == "dm" else "")
                   for c in CANALES]
print("X:", X.shape, "| canales:", nombres_canales)
if not np.all(np.isfinite(X)):
    raise ValueError("X contiene NaN o infinitos tras la construcción.")

X_train, y_train = X[idx["train"]], y[idx["train"]]
X_val, y_val = X[idx["val"]], y[idx["val"]]
X_test, y_test = X[idx["test"]], y[idx["test"]]
del X

media = X_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
desviacion = X_train.std(axis=(0, 1), keepdims=True).astype(np.float32)
if np.any(desviacion < 1e-12):
    raise ValueError("Algún canal tiene desviación prácticamente nula.")
for A in (X_train, X_val, X_test):
    A -= media
    A /= desviacion + 1e-8

np.savez(DIR / f"{PREFIJO}_preprocesado.npz", media=media, desviacion=desviacion, modos=MODOS,
         canales=np.array(nombres_canales), variante=VARIANTE, longitud_temporal=LONGITUD,
         numero_canales=X_train.shape[2], seed=SEED, semilla_ruido=SEMILLA_RUIDO)


# =============================================================================
# 4. MODELO (idéntico al del artículo)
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
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

config = {
    "dataset": str(ARCHIVO_H5), "max_grupos": MAX_GRUPOS, "variante": VARIANTE,
    "canales": nombres_canales, "longitud": LONGITUD, "split": "grupos (guardada en el HDF5)",
    "particion": info_split, "seed": SEED, "semilla_ruido": SEMILLA_RUIDO,
    "constantes_ruido": CTE, "usa_X_guardada": USA_X_GUARDADA, "robustez": ROBUSTEZ,
    "batch_size": BATCH_SIZE, "epochs_maximas": EPOCHS, "learning_rate": LEARNING_RATE,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE, "reduce_lr_patience": REDUCE_LR_PATIENCE,
    "reduce_lr_factor": 0.5, "min_learning_rate": 1e-6,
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
t0 = time.time()
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
                    callbacks=callbacks, verbose=2)
minutos = (time.time() - t0) / 60

# Se evalúa SIEMPRE el checkpoint de mínima val_loss, recargado de disco (I1).
model = tf.keras.models.load_model(ARCHIVO_MODELO)


# =============================================================================
# 6. MÉTRICAS
# =============================================================================

def metricas(y_true, y_pred):
    M = np.zeros((4, 4), dtype=np.int64)
    np.add.at(M, (y_true, y_pred), 1)
    por_clase = []
    for c in range(4):
        tp = M[c, c]
        p = tp / M[:, c].sum() if M[:, c].sum() else 0.0
        r = tp / M[c, :].sum() if M[c, :].sum() else 0.0
        por_clase.append({"modo": str(MODOS[c]), "precision": float(p), "recall": float(r),
                          "f1": float(2 * p * r / (p + r)) if p + r else 0.0})
    m_bin = np.isin(y_true, [1, 3])        # R3.4c: LVLH frente a inercial
    return {"accuracy": float(np.mean(y_pred == y_true)),
            "f1_macro": float(np.mean([d["f1"] for d in por_clase])),
            "lvlh_vs_inercial": float(np.mean(y_pred[m_bin] == y_true[m_bin])),
            "por_clase": por_clase, "matriz": M}


test_loss, _ = model.evaluate(X_test, y_test, batch_size=BATCH_SIZE, verbose=2)
prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=2)
y_pred = np.argmax(prob, axis=1).astype(np.int32)
R = metricas(y_test, y_pred)
mejor_epoca = int(np.argmin(history.history["val_loss"]) + 1)

np.savetxt(DIR / f"{PREFIJO}_matriz_confusion.txt", R["matriz"], fmt="%d",
           header="Filas: clase real. Columnas: clase predicha.\n"
                  "Orden: free_euler, lvlh_nadir, sun_pointing, inertial_pointing")
np.savez(DIR / f"{PREFIJO}_predicciones_test.npz", y_true=y_test, y_pred=y_pred,
         probabilities=prob.astype(np.float32), group_id=grupos[idx["test"]],
         test_index=idx["test"], satelite=satelites[idx["test"]], class_names=MODOS)


# =============================================================================
# 7. ROBUSTEZ R3.8 (solo evaluación; el modelo se entrenó con datos ideales)
# =============================================================================

robustez = {}
if ROBUSTEZ:
    te = idx["test"]
    col_dm = {c[1]: k for k, c in enumerate(CANALES) if c[0] == "dm"}   # estación -> columna

    def evaluar(Xp, nombre):
        Xp = (Xp - media) / (desviacion + 1e-8)
        yp = np.argmax(model.predict(Xp, batch_size=BATCH_SIZE, verbose=0), axis=1)
        r = metricas(y_test, yp)
        robustez[nombre] = {k: r[k] for k in ("accuracy", "f1_macro", "lvlh_vs_inercial")}
        print(f"  {nombre:<28s} acc {r['accuracy']:.4f} | F1 {r['f1_macro']:.4f} | "
              f"LVLH-in {r['lvlh_vs_inercial']:.4f}")

    def base_test():
        return np.ascontiguousarray(X_guardada[te][:, :, [{DM1: 0, CP1: 1, DM2: 2, CP2: 3}[c] for c in CANALES]])

    print("\nROBUSTEZ R3.8 (test perturbado, modelo entrenado sin perturbar):")
    evaluar(base_test(), "sin_perturbar")

    # (a) Desfase de reloj de Obs2: sus fotometrías corresponden a t + Δ, pero
    #     se etiquetan, corrigen (distancia, extinción) y emparejan con cos φ en t.
    if 2 in col_dm:
        c2 = crudas[2]
        for D in DESFASES_S:
            j = np.minimum(np.arange(300) + D, 299)        # el último punto se repite
            m_desf = c2["m_obs"][te][:, j]
            Xp = base_test()
            Xp[:, :, col_dm[2]] = delta_mag(m_desf, c2["ext"][te], c2["dist"][te], 300)
            evaluar(Xp, f"desfase_{D}s")

    # (b) Error residual en las correcciones de distancia y extinción: un error
    #     que varía despacio a lo largo del paso (Gauss-Markov, τ = 60 s) con RMS
    #     a, independiente en cada estación. (Un error constante no influye,
    #     porque se resta la media de Δm.)
    rho = np.exp(-1.0 / TAU_ERROR_CORRECCION_S)
    for a in ERRORES_CORRECCION_MAG:
        Xp = base_test()
        for est, k in col_dm.items():
            rng = np.random.default_rng([SEMILLA_RUIDO, 100 + est, int(round(1000 * a))])
            e = np.empty((len(te), 300))
            e[:, 0] = rng.normal(0.0, a, len(te))
            for t in range(1, 300):
                e[:, t] = rho * e[:, t - 1] + rng.normal(0.0, a * np.sqrt(1 - rho ** 2), len(te))
            x = Xp[:, :, k].astype(np.float64) + e
            Xp[:, :, k] = x - x.mean(axis=1, keepdims=True)
        evaluar(Xp, f"error_correccion_{a:.2f}mag")

    with open(DIR / f"{PREFIJO}_robustez.json", "w", encoding="utf-8") as fh:
        json.dump(robustez, fh, indent=2)


# =============================================================================
# 8. SALIDAS DE TEXTO
# =============================================================================

with open(DIR / f"{PREFIJO}_resultados.txt", "w", encoding="utf-8") as fh:
    fh.write("RESULTADOS BLOQUE C - CNN - " + DATASET + "\n" + "=" * 78 + "\n")
    for k, v in (("Variante", VARIANTE), ("Seed", SEED), ("Semilla ruido", SEMILLA_RUIDO),
                 ("Canales", nombres_canales), ("Longitud", LONGITUD),
                 ("Particion detalle", json.dumps(info_split)),
                 ("Parametros", model.count_params()),
                 ("Epocas ejecutadas", len(history.history["loss"])), ("Mejor epoca", mejor_epoca),
                 ("Minutos de entrenamiento", f"{minutos:.1f}"),
                 ("Mejor val_loss", f"{min(history.history['val_loss']):.8f}"),
                 ("Test loss", f"{test_loss:.8f}"), ("Test accuracy", f"{R['accuracy']:.8f}"),
                 ("F1 macro", f"{R['f1_macro']:.8f}"),
                 ("Exactitud binaria LVLH vs inercial", f"{R['lvlh_vs_inercial']:.8f}")):
        fh.write(f"{k}: {v}\n")
    for d in R["por_clase"]:
        fh.write(f"{d['modo']:<20s} precision={d['precision']:.4f} recall={d['recall']:.4f} f1={d['f1']:.4f}\n")
    fh.write("\nMatriz de confusion (filas reales, columnas predichas):\n" + np.array2string(R["matriz"]) + "\n")
    if robustez:
        fh.write("\nRobustez R3.8 (test perturbado):\n")
        for k, v in robustez.items():
            fh.write(f"  {k:<28s} acc={v['accuracy']:.4f} f1={v['f1_macro']:.4f} "
                     f"lvlh_in={v['lvlh_vs_inercial']:.4f}\n")

print("\n" + "=" * 78)
print(f"{DATASET} | {VARIANTE} | seed {SEED} | mejor época {mejor_epoca} | {minutos:.1f} min")
print(f"Test accuracy {R['accuracy']:.4f} | F1 macro {R['f1_macro']:.4f} | "
      f"LVLH vs inercial {R['lvlh_vs_inercial']:.4f}")
print(R["matriz"])
print("[OK] ENTRENAMIENTO FINALIZADO")
