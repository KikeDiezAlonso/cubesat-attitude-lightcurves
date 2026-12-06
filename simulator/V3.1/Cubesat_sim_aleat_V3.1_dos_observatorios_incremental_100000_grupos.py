"""
Simulador sintético de curvas de luz de CubeSats/nanosatélites.



El objetivo del código es generar un dataset sintético de curvas de luz para
cuatro modos de actitud:

    0. free_euler
    1. lvlh_nadir
    2. sun_pointing
    3. inertial_pointing

El dataset se genera en grupos emparejados. Cada grupo contiene cuatro curvas:
una por cada modo de actitud. Dentro de un grupo se mantienen fijas la misma órbita, actitud, forma y
propiedades ópticas. Cada curva se observa simultáneamente desde dos
localizaciones terrestres, generando cuatro canales temporales.

De esta manera, las diferencias entre curvas dentro de un mismo grupo se deben
principalmente al modo de actitud, y no a cambios de órbita, distancia,
fase, altura o tamaño del satélite.
"""

import os
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import warnings
# Oculta warnings de librerías externas para mantener limpia la salida.
# Durante depuración puede ser recomendable desactivar esta línea.
import numpy as np
import h5py
from skyfield.api import load, wgs84
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation as R_scipy

warnings.filterwarnings("ignore")


# =============================================================================
# 1. CONFIGURACIÓN GENERAL
# =============================================================================

@dataclass
class SimConfig:
    """
    Configuración global del simulador.

    Esta clase agrupa los parámetros principales para evitar tener constantes
    globales dispersas por todo el código.

    Parámetros principales
    ----------------------
    n_muestras_por_clase : int
        Número de muestras que se desea generar para cada clase. Como el dataset
        se genera por grupos emparejados, este número equivale al número de
        grupos completos aceptados.

    ventana_simulacion : int
        Duración de cada curva en segundos. Se usa una cadencia de 1 Hz.

    archivo_salida : str
        Nombre del archivo HDF5 (.h5) donde se guardará el dataset.

    seed : int or None
        Semilla aleatoria. Si es None, cada ejecución será distinta. Si es un
        entero, la simulación será reproducible.

    debug : bool
        Si True, imprime información detallada de generación y rechazos.
    """

    # Dataset
    #Son valores por defecto. Se sobrescriben si se indican otros en la función main
    n_muestras_por_clase: int = 5
    ventana_simulacion: int = 300
    archivo_salida: str = "cubesat_simdataset.h5"

    # Reproducibilidad
    #La semilla puede ser un entero (ahora está fijada siempre a 12345 por lo que todas las simulaciones debieran dar dataset similares, cosa
    #interesante para reproducibilidad) o None, lo que quiere decir que en cada ejecución la semilla cambia (y con ella los datasets).
    seed: int | None = 12345
    debug: bool = True

    # Error efectivo de apuntado para los tres modos controlados.
    # Proceso Gauss-Markov 3D a 1 Hz, común a LVLH, solar e inercial.
    pointing_error_rho: float = 0.95
    pointing_error_rms_deg: float = 0.01
    pointing_error_max_deg: float = 0.10

    
    
    # Límites de seguridad para evitar bucles infinitos si los filtros son demasiado restrictivos.
    # max_grupos_intentados limita los grupos completos candidatos; max_intentos_geometria limita
    # los intentos de encontrar una geometría orbital válida dentro de cada

    # Límites de intentos
    max_grupos_intentados: int = 2_000_000
    max_intentos_geometria: int = 3000

    # Observatorio 1: localización original.
    nombre_observador_1: str = "observatorio_1"
    lat_observador_1_deg: float = 43.02
    lon_observador_1_deg: float = -5.90
    elevacion_observador_1_m: float = 0.0

    # Observatorio 2: Toulouse. Coordenadas acordadas para la primera prueba.
    # Separación superficial aproximada: 596.6 km; orientación casi E-W.
    nombre_observador_2: str = "toulouse"
    lat_observador_2_deg: float = 43.600000
    lon_observador_2_deg: float = 1.433056
    elevacion_observador_2_m: float = 0.0

    # Condiciones geométricas de observación
    altura_minima_grados: float = 10.0

    
    # Distancia topocéntrica mínima satélite-observador permitida durante la ventana.
    # Actúa como filtro de seguridad para evitar pasos extremadamente cercanos,
    # donde el término fotométrico 1/d² podría dominar artificialmente la 

    distancia_minima_m: float = 300_000.0

    # Condición de oscuridad local
    
    # Filtro opcional de oscuridad local del observador. Si está activo (true), solo se aceptan
    # ventanas en las que el Sol permanece bajo el horizonte durante toda la simulación.
    # Si está desactivado (false), se generan curvas fotométricas idealizadas: se modela la luz
    # reflejada por el satélite, pero no el fondo de cielo diurno ni la detectabilidad.

    filtrar_observador_oscuro: bool = True

    #En el caso de que el filtro anterior esté marcado como True, solo se aceptan geometrías en las que el Sol esté por debajo de -6 grados del horizonte
    altura_sol_maxima_observador_deg: float = -6.0

    # Iluminación del satélite
    #El primer filtro controla que el satélite esté fuera de la sombra de la Tierra o no (osea, iluminado por el Sol o no), mientras que el segundo
    #controla cuántos puntos no iluminados podría tener una trayectoria antes de descartarla, en el caso de que esté marcado True. 
    filtrar_satelite_iluminado: bool = True
    max_puntos_no_iluminados: int = 30

    # Fotometría
    constante_solar: float = 1361.0
    mag_sol: float = -26.74
    ua_metros: float = 149_597_870_700.0

    # Extinción atmosférica
    k_extincion: float = 0.2

    # Reflectancia
    # Parámetros del modelo de reflectancia superficial.
    # rho_diff controla la reflexión difusa Lambertiana, que produce variaciones suaves.
    # rho_spec controla la reflexión especular tipo Phong, responsable de posibles glints.
    # shininess regula la anchura del glint: valores altos generan destellos más estrec

    #rho_diff: float = 0.20
    #rho_spec: float = 0.80
    #shininess: int = 100

    # Ruido
    #sigma_ruido_mag: float = 0.05

    # Filtros fotométricos previos a la normalización
    mag_min_admisible: float = -5.0
    mag_max_admisible: float = 20.0

    # Modelo fotometrico empirico dependiente de la magnitud aparente.
    # Calibracion provisional: magnitud 14 corresponde a SNR 10.
    magnitud_referencia_snr: float = 14.0
    snr_referencia: float = 10.0
    snr_minima: float = 10.0
    fraccion_minima_snr: float = 0.90
    max_nans_curva: int = 20

    # Normalización
    distancia_referencia_m: float = 500_000.0

    # Descargar / cargar TLEs
    url_celestrak: str = (
        "https://celestrak.org/NORAD/elements/gp.php?"
        "GROUP=cubesat&FORMAT=tle"
    )
    archivo_tle_local: str = "cubesats_modernos.txt"


@dataclass
class CubesatShape:
    """
    Forma geométrica simplificada del CubeSat.

    El satélite se modela como un paralelepípedo rectangular con dimensiones
    Lx, Ly, Lz en metros, alineado con los ejes del sistema cuerpo.

    El sistema cuerpo tiene seis caras con normales:
        +X, -X, +Y, -Y, +Z, -Z
    """

    name: str
    Lx: float
    Ly: float
    Lz: float


@dataclass
class Face:
    """
    Cara plana del paralelepípedo.

    normal_body : ndarray
        Normal unitaria de la cara en coordenadas cuerpo.

    area : float
        Área de la cara en m².

    name : str
        Nombre de la cara, por ejemplo '+X'.
    """

    normal_body: np.ndarray
    area: float
    name: str


MODOS = [
    "free_euler",
    "lvlh_nadir",
    "sun_pointing",
    "inertial_pointing",
]

NOMBRES_LEGIBLES = {
    "free_euler": "inactivo / Euler libre",
    "lvlh_nadir": "nadir / LVLH",
    "sun_pointing": "apuntamiento solar",
    "inertial_pointing": "apuntamiento inercial / star",
}

FORMAS_CUBESAT = [
    CubesatShape("1U", 0.10, 0.10, 0.10),
    CubesatShape("2U", 0.10, 0.10, 0.20),
    CubesatShape("3U", 0.10, 0.10, 0.30),
    CubesatShape("3U_alargado_Y", 0.10, 0.30, 0.10),
    CubesatShape("6U_aprox", 0.10, 0.20, 0.30),
]


# =============================================================================
# 2. UTILIDADES MATEMÁTICAS
# =============================================================================

def unit(v, eps=1e-15):
    
    """
    Devuelve el vector unitario asociado a v.

    Si ||v|| es menor que eps, se devuelve v sin normalizar para evitar
    divisiones por cero o amplificación de errores numéricos.

    Parameters
    ----------
    v : array-like
        Vector de entrada.

    eps : float
        Umbral mínimo de norma para considerar que el vector se puede
        normalizar con seguridad.
    """


    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)

    if n < eps:
        return v

    return v / n


def rotation_about_axis(axis, angle_rad):
    """
    Matriz de rotación alrededor de un eje arbitrario.

    axis : array-like
        Eje de rotación.

    angle_rad : float
        Ángulo en radianes.

    Devuelve
    --------
    R : ndarray, shape (3, 3)
        Matriz de rotación activa.

    Se usa para modelar roll, drift y errores de apuntamiento.
    """

    axis = unit(axis)
    return R_scipy.from_rotvec(axis * angle_rad).as_matrix()


def frame_from_z(z_axis, roll_rad=0.0, ref=None):
    """
    Construye una matriz cuerpo -> inercial imponiendo que el eje +Z del cuerpo
    apunte en la dirección z_axis.

    Apuntar un eje no determina completamente la actitud. Queda un grado de
    libertad: el roll alrededor de z_axis. Ese roll se introduce mediante
    roll_rad.

    Devuelve
    --------
    R_body_to_inertial : ndarray, shape (3, 3)
        Matriz cuyas columnas son los ejes cuerpo X, Y, Z expresados en el
        sistema inercial.
    """

    z = unit(z_axis)

    if ref is None:
        ref = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(z, ref)) > 0.9:
            ref = np.array([0.0, 1.0, 0.0])
    else:
        ref = unit(ref)

    x = np.cross(ref, z)

    if np.linalg.norm(x) < 1e-12:
        ref = np.array([1.0, 0.0, 0.0])
        x = np.cross(ref, z)

    x = unit(x)
    y = unit(np.cross(z, x))

    c = np.cos(roll_rad)
    s = np.sin(roll_rad)

    x_roll = c * x + s * y
    y_roll = -s * x + c * y

    return np.column_stack((x_roll, y_roll, z))


def generate_gauss_markov_pointing_error(cfg, rng):
    """
    Genera un único error efectivo de apuntado con memoria temporal.

    Se utiliza el mismo proceso Gauss-Markov tridimensional en los modos
    controlados LVLH/nadir, solar e inercial:

        delta_theta[i+1] = rho * delta_theta[i] + sigma_innov * epsilon[i]

    pointing_error_rms_deg representa la norma RMS tridimensional estacionaria.
    La norma total se limita radialmente a pointing_error_max_deg, sin recortar
    las componentes de forma independiente.
    """
    rho = float(cfg.pointing_error_rho)
    if not 0.0 <= rho < 1.0:
        raise ValueError("pointing_error_rho debe cumplir 0 <= rho < 1.")

    rms_rad = np.deg2rad(cfg.pointing_error_rms_deg)
    max_rad = np.deg2rad(cfg.pointing_error_max_deg)
    if rms_rad < 0.0:
        raise ValueError("pointing_error_rms_deg no puede ser negativo.")
    if max_rad <= 0.0:
        raise ValueError("pointing_error_max_deg debe ser positivo.")

    sigma_component = rms_rad / np.sqrt(3.0)
    sigma_innov = sigma_component * np.sqrt(1.0 - rho**2)

    errors = np.zeros((cfg.ventana_simulacion, 3), dtype=float)
    errors[0] = rng.normal(0.0, sigma_component, size=3)

    norm0 = np.linalg.norm(errors[0])
    if norm0 > max_rad:
        errors[0] *= max_rad / norm0

    for i in range(1, cfg.ventana_simulacion):
        innovation = rng.normal(0.0, sigma_innov, size=3)
        errors[i] = rho * errors[i - 1] + innovation

        norm_i = np.linalg.norm(errors[i])
        if norm_i > max_rad:
            errors[i] *= max_rad / norm_i

    return errors


def apply_pointing_error(R_nominal, delta_theta):
    """Aplica un vector de error de rotación a una actitud nominal."""
    R_error = R_scipy.from_rotvec(delta_theta).as_matrix()
    return R_error @ R_nominal

def simple_airmass(alt_deg):
    """
    Modelo simple de masa de aire.

    Para una altura h sobre el horizonte:
        X(h) ≈ 1 / sin(h)

    Para alturas muy bajas se limita el valor a 10 para evitar divergencias.
    """

    alt_rad = np.radians(alt_deg)
    return np.where(alt_deg > 5.0, 1.0 / np.sin(alt_rad), 10.0)


# =============================================================================
# 3. GEOMETRÍA DEL CUBESAT
# =============================================================================

def build_box_faces(shape):
    """
    Construye las seis caras de un paralelepípedo.

    Si las dimensiones son Lx, Ly, Lz:

        área de caras ±X = Ly Lz
        área de caras ±Y = Lx Lz
        área de caras ±Z = Lx Ly
    """

    Lx, Ly, Lz = shape.Lx, shape.Ly, shape.Lz

    return [
        Face(unit([+1, 0, 0]), Ly * Lz, "+X"),
        Face(unit([-1, 0, 0]), Ly * Lz, "-X"),
        Face(unit([0, +1, 0]), Lx * Lz, "+Y"),
        Face(unit([0, -1, 0]), Lx * Lz, "-Y"),
        Face(unit([0, 0, +1]), Lx * Ly, "+Z"),
        Face(unit([0, 0, -1]), Lx * Ly, "-Z"),
    ]


def box_inertia(shape, mass=1.0):
    """
    Momentos principales de inercia de un paralelepípedo homogéneo.

        Ix = m/12 (Ly² + Lz²)
        Iy = m/12 (Lx² + Lz²)
        Iz = m/12 (Lx² + Ly²)
    """

    Lx, Ly, Lz = shape.Lx, shape.Ly, shape.Lz

    Ix = mass / 12.0 * (Ly**2 + Lz**2)
    Iy = mass / 12.0 * (Lx**2 + Lz**2)
    Iz = mass / 12.0 * (Lx**2 + Ly**2)

    return Ix, Iy, Iz


# =============================================================================
# 4. RECURSOS SKYFIELD Y GEOMETRÍA ORBITAL
# =============================================================================

def load_resources(cfg):
    """Carga Skyfield, TLEs y los dos observatorios terrestres."""
    print("Iniciando simulador V3 con dos observatorios...")
    ts = load.timescale()
    eph = load("de421.bsp")
    cubesats = load.tle_file(
        cfg.url_celestrak,
        filename=cfg.archivo_tle_local,
    )
    print(f"Cargados {len(cubesats)} CubeSats desde TLEs.")

    observer_1 = wgs84.latlon(
        cfg.lat_observador_1_deg,
        cfg.lon_observador_1_deg,
        elevation_m=cfg.elevacion_observador_1_m,
    )
    observer_2 = wgs84.latlon(
        cfg.lat_observador_2_deg,
        cfg.lon_observador_2_deg,
        elevation_m=cfg.elevacion_observador_2_m,
    )
    return ts, eph, cubesats, observer_1, observer_2


def sun_altitude_from_observer(eph, observer, times):
    """
    Altura aparente del Sol vista desde el observador terrestre.

    Esta es la forma robusta en Skyfield para calcular coordenadas horizontales
    topocéntricas del Sol:

        (earth + observer).at(t).observe(sun).apparent().altaz()
    """

    return (
        (eph["earth"] + observer)
        .at(times)
        .observe(eph["sun"])
        .apparent()
        .altaz()[0]
        .degrees
    )


def choose_window_inside_pass(times_events, events, cfg, ts, rng):
    """
    Selecciona una ventana temporal dentro de un paso observable.

    Skyfield devuelve eventos asociados a una altura mínima:
        0 = rise,
        1 = culminate,
        2 = set

    Esta función busca tripletas rise-culminate-set y elige una subventana
    aleatoria de duración cfg.ventana_simulacion que quede dentro del paso.

    Esto es mejor que empezar siempre justo en el rise, porque evita ventanas
    artificialmente pegadas al horizonte.
    """

    candidate_windows = []

    for i in range(len(events) - 2):
        if events[i] == 0 and events[i + 1] == 1 and events[i + 2] == 2:
            t_rise = times_events[i]
            t_set = times_events[i + 2]

            duration_s = (t_set.tt - t_rise.tt) * 86400.0

            if duration_s >= cfg.ventana_simulacion:
                candidate_windows.append((t_rise, t_set, duration_s))

    if len(candidate_windows) == 0:
        return None

    t_rise, t_set, duration_s = candidate_windows[
        rng.integers(0, len(candidate_windows))
    ]

    max_offset_s = duration_s - cfg.ventana_simulacion
    offset_s = rng.uniform(0.0, max_offset_s)

    t_start = ts.tt_jd(t_rise.tt + offset_s / 86400.0)

    return t_start


def observer_geometry(
    satellite,
    observer,
    observer_name,
    times,
    eph,
    pos_sat,
    v_sun,
    cfg,
):
    """Calcula la geometría topocéntrica para un observatorio."""
    topocentric = (satellite - observer).at(times)
    alt, az, dist = topocentric.altaz()
    alt_deg = alt.degrees
    dist_m = dist.m

    if np.min(alt_deg) < cfg.altura_minima_grados:
        return None, f"altitud_baja_{observer_name}"
    if np.min(dist_m) < cfg.distancia_minima_m:
        return None, f"distancia_muy_corta_{observer_name}"

    if cfg.filtrar_observador_oscuro:
        try:
            sun_alt_deg = sun_altitude_from_observer(eph, observer, times)
        except Exception:
            return None, f"error_altura_sol_{observer_name}"
        if np.max(sun_alt_deg) > cfg.altura_sol_maxima_observador_deg:
            return None, f"observador_no_oscuro_{observer_name}"
    else:
        sun_alt_deg = np.full(cfg.ventana_simulacion, np.nan)

    pos_obs = observer.at(times).position.m
    vec_sat_obs = pos_obs - pos_sat
    dist_vector_m = np.linalg.norm(vec_sat_obs, axis=0)
    v_obs = vec_sat_obs / dist_vector_m
    cos_phi = np.einsum("ij,ij->j", v_sun, v_obs)
    airmass = simple_airmass(alt_deg)
    extinction = cfg.k_extincion * airmass

    return {
        "observer_name": observer_name,
        "pos_obs": pos_obs,
        "v_obs": v_obs,
        "dist_obs_m": dist_m,
        "cos_phi": cos_phi,
        "alt_deg": alt_deg,
        "az_deg": az.degrees,
        "sun_alt_deg": sun_alt_deg,
        "extinction": extinction,
    }, "ok"


def simultaneous_window_start(
    satellite,
    observer_1,
    observer_2,
    t0,
    t1,
    cfg,
    ts,
    rng,
):
    """Devuelve el inicio de un solapamiento visible de al menos 300 s."""
    intervals = []
    for observer in (observer_1, observer_2):
        times_events, events = satellite.find_events(
            observer,
            t0,
            t1,
            altitude_degrees=cfg.altura_minima_grados,
        )
        current = []
        for i in range(len(events) - 2):
            if events[i] == 0 and events[i + 1] == 1 and events[i + 2] == 2:
                current.append((times_events[i].tt, times_events[i + 2].tt))
        intervals.append(current)

    candidates = []
    for start_1, end_1 in intervals[0]:
        for start_2, end_2 in intervals[1]:
            start = max(start_1, start_2)
            end = min(end_1, end_2)
            duration_s = (end - start) * 86400.0
            if duration_s >= cfg.ventana_simulacion:
                candidates.append((start, end, duration_s))

    if not candidates:
        return None

    start, end, duration_s = candidates[rng.integers(0, len(candidates))]
    max_offset_s = duration_s - cfg.ventana_simulacion
    offset_s = rng.uniform(0.0, max_offset_s)
    return ts.tt_jd(start + offset_s / 86400.0)


def find_valid_geometry(
    cfg,
    ts,
    eph,
    cubesats,
    observer_1,
    observer_2,
    rng,
    base_time_tt,
):
    """Busca 300 s simultáneos válidos para los dos observatorios."""
    rejections = {}

    def reject(reason):
        rejections[reason] = rejections.get(reason, 0) + 1

    for attempt in range(1, cfg.max_intentos_geometria + 1):
        if cfg.debug and attempt % 100 == 0:
            print(f"  Intento geometría {attempt}/{cfg.max_intentos_geometria}")
            print(f"  Rechazos acumulados: {rejections}")

        satellite = rng.choice(cubesats)
        t_offset_days = rng.uniform(0.0, 5.0)
        t0 = ts.tt_jd(base_time_tt + t_offset_days)
        t1 = ts.tt_jd(t0.tt + 1.0)

        # Se calcula explícitamente la intersección de los pasos visibles
        # desde ambos observatorios, evitando elegir primero una ventana que
        # solo sea útil para una estación.
        t_start = simultaneous_window_start(
            satellite=satellite,
            observer_1=observer_1,
            observer_2=observer_2,
            t0=t0,
            t1=t1,
            cfg=cfg,
            ts=ts,
            rng=rng,
        )
        if t_start is None:
            reject("sin_ventana_simultanea_300s")
            continue

        times = ts.tt_jd(
            t_start.tt + np.arange(cfg.ventana_simulacion) / 86400.0
        )
        sat_geo = satellite.at(times)
        pos_sat = sat_geo.position.m
        vel_sat = sat_geo.velocity.m_per_s
        pos_sun = eph["earth"].at(times).observe(eph["sun"]).position.m
        vec_sat_sun = pos_sun - pos_sat
        dist_sat_sun_m = np.linalg.norm(vec_sat_sun, axis=0)
        v_sun = vec_sat_sun / dist_sat_sun_m

        if cfg.filtrar_satelite_iluminado:
            try:
                sunlit = sat_geo.is_sunlit(eph)
            except Exception:
                reject("error_sunlit")
                continue
            if np.sum(~sunlit) > cfg.max_puntos_no_iluminados:
                reject("satelite_no_iluminado")
                continue
        else:
            sunlit = np.ones(cfg.ventana_simulacion, dtype=bool)

        geom_1, reason_1 = observer_geometry(
            satellite=satellite,
            observer=observer_1,
            observer_name=cfg.nombre_observador_1,
            times=times,
            eph=eph,
            pos_sat=pos_sat,
            v_sun=v_sun,
            cfg=cfg,
        )
        if geom_1 is None:
            reject(reason_1)
            continue

        geom_2, reason_2 = observer_geometry(
            satellite=satellite,
            observer=observer_2,
            observer_name=cfg.nombre_observador_2,
            times=times,
            eph=eph,
            pos_sat=pos_sat,
            v_sun=v_sun,
            cfg=cfg,
        )
        if geom_2 is None:
            reject(reason_2)
            continue

        # Ángulo instantáneo entre ambas líneas de visión.
        cos_baseline = np.einsum("ij,ij->j", geom_1["v_obs"], geom_2["v_obs"])
        baseline_angle_deg = np.degrees(
            np.arccos(np.clip(cos_baseline, -1.0, 1.0))
        )

        shared = {
            "satellite": satellite,
            "satellite_name": getattr(satellite, "name", "nombre_no_disponible"),
            "times": times,
            "pos_sat": pos_sat,
            "vel_sat": vel_sat,
            "v_sun": v_sun,
            "dist_sun_m": dist_sat_sun_m,
            "sunlit": sunlit,
            "observer_1": geom_1,
            "observer_2": geom_2,
            "baseline_angle_deg": baseline_angle_deg,
        }

        if cfg.debug:
            print()
            print("[OK] Geometría simultánea válida")
            print("Satélite:", shared["satellite_name"])
            print(
                "Altitud obs1: {:.2f}-{:.2f} deg".format(
                    np.min(geom_1["alt_deg"]), np.max(geom_1["alt_deg"])
                )
            )
            print(
                "Altitud obs2: {:.2f}-{:.2f} deg".format(
                    np.min(geom_2["alt_deg"]), np.max(geom_2["alt_deg"])
                )
            )
            print(
                "Ángulo líneas de visión: {:.2f}-{:.2f} deg".format(
                    np.min(baseline_angle_deg), np.max(baseline_angle_deg)
                )
            )

        return shared

    if cfg.debug:
        print()
        print("[ERROR] No se encontró geometría simultánea válida.")
        print("Motivos de rechazo:", rejections)
    return None


# =============================================================================
# 5. MODELOS DE ACTITUD
# =============================================================================

def attitude_free_euler(shape, cfg, rng):
    """
    Modelo de rotación libre.

    Se integra la dinámica de un cuerpo rígido sin torques externos:

        I_x dω_x/dt = (I_y - I_z) ω_y ω_z
        I_y dω_y/dt = (I_z - I_x) ω_z ω_x
        I_z dω_z/dt = (I_x - I_y) ω_x ω_y

    La orientación se propaga mediante un cuaternión cuerpo -> inercial.

    Este modo representa un CubeSat inactivo o en tumbling.
    """

    Ix, Iy, Iz = box_inertia(shape, mass=1.0)

    w0 = rng.uniform(-3.0, 3.0, size=3)

    q0 = R_scipy.random(random_state=rng).as_quat()

    def rhs(t, state):
        qx, qy, qz, qw = state[0:4]
        wx, wy, wz = state[4:7]

        dwx = ((Iy - Iz) / Ix) * wy * wz
        dwy = ((Iz - Ix) / Iy) * wz * wx
        dwz = ((Ix - Iy) / Iz) * wx * wy

        dqx = 0.5 * (qw * wx + qy * wz - qz * wy)
        dqy = 0.5 * (qw * wy + qz * wx - qx * wz)
        dqz = 0.5 * (qw * wz + qx * wy - qy * wx)
        dqw = -0.5 * (qx * wx + qy * wy + qz * wz)

        return [dqx, dqy, dqz, dqw, dwx, dwy, dwz]

    t_eval = np.arange(cfg.ventana_simulacion, dtype=float)

    sol = solve_ivp(
        rhs,
        [0.0, float(cfg.ventana_simulacion - 1)],
        list(q0) + list(w0),
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
        max_step=0.2,
    )

    if not sol.success or sol.y.shape[1] != cfg.ventana_simulacion:
        return None

    qs = sol.y[0:4, :].T
    qs /= np.linalg.norm(qs, axis=1)[:, None]

    return R_scipy.from_quat(qs).as_matrix()


def attitude_lvlh_nadir(geom, cfg, rng):
    """Modo nadir/LVLH con el error efectivo Gauss-Markov común."""
    pos_sat = geom["pos_sat"]
    vel_sat = geom["vel_sat"]
    matrices = np.zeros((cfg.ventana_simulacion, 3, 3))
    roll0 = rng.uniform(0.0, 2.0 * np.pi)
    pointing_errors = generate_gauss_markov_pointing_error(cfg, rng)

    for i in range(cfg.ventana_simulacion):
        r = pos_sat[:, i]
        v = vel_sat[:, i]
        z = -unit(r)
        x = v - np.dot(v, z) * z
        if np.linalg.norm(x) < 1e-12:
            x = np.array([1.0, 0.0, 0.0])
        x = unit(x)
        y = unit(np.cross(z, x))
        x = unit(np.cross(y, z))
        R_lvlh = np.column_stack((x, y, z))
        R_roll = rotation_about_axis(z, roll0)
        R_nominal = R_roll @ R_lvlh
        matrices[i] = apply_pointing_error(R_nominal, pointing_errors[i])

    return matrices, pointing_errors


def attitude_sun_pointing(geom, cfg, rng):
    """Modo solar con el error efectivo Gauss-Markov común."""
    v_sun = geom["v_sun"]
    matrices = np.zeros((cfg.ventana_simulacion, 3, 3))
    roll0 = rng.uniform(0.0, 2.0 * np.pi)
    pointing_errors = generate_gauss_markov_pointing_error(cfg, rng)

    for i in range(cfg.ventana_simulacion):
        z = v_sun[:, i]
        R_nominal = frame_from_z(z, roll_rad=roll0, ref=None)
        matrices[i] = apply_pointing_error(R_nominal, pointing_errors[i])

    return matrices, pointing_errors


def attitude_inertial_pointing(cfg, rng):
    """Modo inercial con el error efectivo Gauss-Markov común."""
    R0 = R_scipy.random(random_state=rng).as_matrix()
    matrices = np.zeros((cfg.ventana_simulacion, 3, 3))
    pointing_errors = generate_gauss_markov_pointing_error(cfg, rng)

    for i in range(cfg.ventana_simulacion):
        matrices[i] = apply_pointing_error(R0, pointing_errors[i])

    return matrices, pointing_errors

def generate_attitude_matrices(mode, geom, shape, cfg, rng):
    """
    Devuelve la actitud y el error de apuntado aplicado.

    Para free_euler el error de apuntado no es aplicable y se representa con
    NaN. Para los tres modos controlados se devuelve el vector de rotación
    Gauss-Markov utilizado en cada instante.
    """
    if mode == "free_euler":
        attitude = attitude_free_euler(shape, cfg, rng)
        pointing_errors = np.full(
            (cfg.ventana_simulacion, 3),
            np.nan,
            dtype=float,
        )
        return attitude, pointing_errors

    if mode == "lvlh_nadir":
        return attitude_lvlh_nadir(geom, cfg, rng)

    if mode == "sun_pointing":
        return attitude_sun_pointing(geom, cfg, rng)

    if mode == "inertial_pointing":
        return attitude_inertial_pointing(cfg, rng)

    raise ValueError(f"Modo no reconocido: {mode}")


# =============================================================================
# 6. MODELO FOTOMÉTRICO
# =============================================================================

def reflected_flux_face(n, s, o, area, solar_irradiance, cfg,group_params):
    """
    Flujo reflejado por una cara plana.

    Variables
    ---------
    n : normal unitaria de la cara en inercial.
    s : vector unitario satélite -> Sol.
    o : vector unitario satélite -> observador.

    Definiciones
    ------------
        μ_s = max(0, n · s)
        μ_o = max(0, n · o)

    La cara contribuye si:
        μ_s > 0  y  μ_o > 0

    Término difuso Lambertiano:
        F_d ∝ (ρ_d / π) μ_s μ_o

    Término especular tipo Phong:
        r = 2(n·s)n - s
        F_s ∝ ρ_s μ_s max(0, r·o)^α

    El resultado aún no incluye la dilución 1/d² hacia el observador.
    """

    n = unit(n)
    s = unit(s)
    o = unit(o)

    mu_s = max(0.0, float(np.dot(n, s)))
    mu_o = max(0.0, float(np.dot(n, o)))

    if mu_s <= 0.0 or mu_o <= 0.0:
        return 0.0

    lambert = (group_params["rho_diff"] / np.pi) * mu_s * mu_o

    r = 2.0 * mu_s * n - s
    r = unit(r)

    spec_angle = max(0.0, float(np.dot(r, o)))
    specular = (group_params["rho_spec"]* mu_s* (spec_angle ** group_params["shininess"]))

    return solar_irradiance * area * (lambert + specular)


def light_curve_from_geometry_and_attitude(
    geom_shared,
    geom_observer,
    attitude_matrices,
    faces,
    cfg,
    group_params,
):
    """
    Calcula la curva de magnitudes aparentes.

    Para cada instante:
        1. Si el satélite no está iluminado, se asigna NaN.
        2. Se rotan las normales de cada cara al marco inercial.
        3. Se suma la contribución difusa y especular de cada cara.
        4. Se divide por la distancia observador-satélite al cuadrado.
        5. Se transforma flujo en magnitud usando el Sol como referencia.
        6. Se añade extinción atmosférica.
    """

    v_sun = geom_shared["v_sun"]
    v_obs = geom_observer["v_obs"]
    dist_obs_m = geom_observer["dist_obs_m"]
    dist_sun_m = geom_shared["dist_sun_m"]
    extinction = geom_observer["extinction"]
    sunlit = geom_shared["sunlit"]

    magnitudes = np.full(cfg.ventana_simulacion, np.nan)

    for i in range(cfg.ventana_simulacion):

        if not sunlit[i]:
            continue

        R_body_to_inertial = attitude_matrices[i]

        s_i = v_sun[:, i]
        o_i = v_obs[:, i]
        d_i = dist_obs_m[i]

        solar_irradiance = cfg.constante_solar * (
            cfg.ua_metros / dist_sun_m[i]
        ) ** 2

        total_flux = 0.0

        for face in faces:
            n_inertial = R_body_to_inertial @ face.normal_body

            face_flux = reflected_flux_face(
                n=n_inertial,
                s=s_i,
                o=o_i,
                area=face.area,
                solar_irradiance=solar_irradiance,
                cfg=cfg,
                group_params=group_params
            )

            total_flux += face_flux / (d_i**2)

        if total_flux > 0.0:
            mag = cfg.mag_sol - 2.5 * np.log10(
                total_flux / cfg.constante_solar
            )
            mag += extinction[i]

            magnitudes[i] = mag

    return magnitudes


# =============================================================================
# 7. POSTPROCESADO
# =============================================================================

def normalize_magnitude_curve(magnitudes, geom, cfg):
    """
    Normaliza la curva de magnitud.

    Partimos de una magnitud aparente m(t). Se retira:
        - la extinción atmosférica A(t),
        - la tendencia de distancia 5 log10(d/d0),
        - el nivel medio temporal.

    Resultado:
        Δm(t) = m(t) - A(t) - 5 log10(d(t)/d0) - media

    Esto fuerza a la red a centrarse en la morfología temporal de la curva.
    """

    extinction = geom["extinction"]
    dist_obs_m = geom["dist_obs_m"]

    distance_correction = 5.0 * np.log10(
        dist_obs_m / cfg.distancia_referencia_m
    )

    x = magnitudes - extinction - distance_correction
    x = x - np.mean(x)

    return x


def snr_from_apparent_magnitude(magnitudes, cfg):
    """Relacion empirica calibrada por mag=14 -> SNR=10."""
    return cfg.snr_referencia * 10.0 ** (
        -0.4 * (magnitudes - cfg.magnitud_referencia_snr)
    )


def postprocess_curve(magnitudes, geom, cfg, rng, group_params):
    """
    Aplica detectabilidad y ruido dependiente de la magnitud aparente.

    El orden es:
        1. validar la magnitud aparente sin ruido;
        2. calcular SNR(t) a partir de la magnitud aparente;
        3. exigir una fraccion minima de puntos con SNR >= umbral;
        4. convertir SNR en sigma de magnitud;
        5. perturbar la magnitud aparente;
        6. corregir extincion/distancia y centrar la curva.
    """
    n_nan = np.isnan(magnitudes).sum()
    if n_nan > cfg.max_nans_curva:
        return None, None, f"demasiados_nans_{n_nan}"
    if np.all(np.isnan(magnitudes)):
        return None, None, "todo_nan"

    # Se conserva el comportamiento previo para los pocos puntos no iluminados:
    # se sustituyen por la media valida antes del calculo fotometrico.
    magnitudes_aparentes = np.nan_to_num(
        magnitudes,
        nan=np.nanmean(magnitudes),
    )

    mag_min = float(np.min(magnitudes_aparentes))
    mag_max = float(np.max(magnitudes_aparentes))
    if mag_min < cfg.mag_min_admisible:
        return None, None, f"demasiado_brillante_{mag_min:.2f}"
    if mag_max > cfg.mag_max_admisible:
        return None, None, f"demasiado_debil_{mag_max:.2f}"

    snr = snr_from_apparent_magnitude(magnitudes_aparentes, cfg)
    fraccion_snr_valida = float(np.mean(snr >= cfg.snr_minima))
    if fraccion_snr_valida < cfg.fraccion_minima_snr:
        return (
            None,
            None,
            f"snr_insuficiente_{fraccion_snr_valida:.3f}",
        )

    sigma_mag = 1.0857 / snr
    ruido_mag = rng.normal(0.0, sigma_mag)
    magnitudes_observadas = magnitudes_aparentes + ruido_mag

    delta_mag = normalize_magnitude_curve(
        magnitudes_observadas,
        geom,
        cfg,
    )
    sample = np.stack(
        (delta_mag, geom["cos_phi"]),
        axis=1,
    )

    photometry = {
        "apparent_magnitude": magnitudes_aparentes,
        "observed_magnitude": magnitudes_observadas,
        "snr": snr,
        "sigma_mag": sigma_mag,
        "snr_min": float(np.min(snr)),
        "snr_mean": float(np.mean(snr)),
        "snr_max": float(np.max(snr)),
        "fraction_snr_valid": fraccion_snr_valida,
        "apparent_mag_min": mag_min,
        "apparent_mag_mean": float(np.mean(magnitudes_aparentes)),
        "apparent_mag_max": mag_max,
    }
    return sample, photometry, "ok"


# =============================================================================
# 8. GENERACIÓN DE MUESTRAS Y GRUPOS
# =============================================================================

def generate_sample(mode, geom, shape, cfg, rng, group_params):
    """Genera una actitud común y dos curvas fotométricas simultáneas."""
    faces = build_box_faces(shape)
    attitude, pointing_errors = generate_attitude_matrices(
        mode=mode,
        geom=geom,
        shape=shape,
        cfg=cfg,
        rng=rng,
    )
    if attitude is None:
        return None, None, None, "fallo_actitud"

    magnitudes_1 = light_curve_from_geometry_and_attitude(
        geom_shared=geom,
        geom_observer=geom["observer_1"],
        attitude_matrices=attitude,
        faces=faces,
        cfg=cfg,
        group_params=group_params,
    )
    magnitudes_2 = light_curve_from_geometry_and_attitude(
        geom_shared=geom,
        geom_observer=geom["observer_2"],
        attitude_matrices=attitude,
        faces=faces,
        cfg=cfg,
        group_params=group_params,
    )

    # El ruido se realiza de forma independiente para cada observatorio.
    sample_1, photometry_1, reason_1 = postprocess_curve(
        magnitudes=magnitudes_1,
        geom=geom["observer_1"],
        cfg=cfg,
        rng=rng,
        group_params=group_params,
    )
    if sample_1 is None:
        return None, None, None, "obs1_" + reason_1

    sample_2, photometry_2, reason_2 = postprocess_curve(
        magnitudes=magnitudes_2,
        geom=geom["observer_2"],
        cfg=cfg,
        rng=rng,
        group_params=group_params,
    )
    if sample_2 is None:
        return None, None, None, "obs2_" + reason_2

    # Orden de canales: delta_mag_1, cos_phi_1, delta_mag_2, cos_phi_2.
    sample = np.concatenate((sample_1, sample_2), axis=1)
    photometry = {
        "observer_1": photometry_1,
        "observer_2": photometry_2,
    }
    return sample, pointing_errors, photometry, "ok"


def generate_paired_group(geom, shape, cfg, rng, group_params):
    """Genera las cuatro curvas y conserva apuntado y fotometria."""
    X_group = []
    y_group = []
    pointing_error_group = []
    photometry_group = []
    reasons = {}

    for label, mode in enumerate(MODOS):
        sample, pointing_errors, photometry, reason = generate_sample(
            mode=mode,
            geom=geom,
            shape=shape,
            cfg=cfg,
            rng=rng,
            group_params=group_params,
        )
        reasons[mode] = reason
        if sample is None:
            return None, None, None, None, reasons

        X_group.append(sample)
        y_group.append(label)
        pointing_error_group.append(pointing_errors)
        photometry_group.append(photometry)

    return (
        X_group,
        y_group,
        pointing_error_group,
        photometry_group,
        reasons,
    )

def _string_dtype(length):
    return f"S{length}"


def _create_incremental_h5(path, cfg, base_time_tt):
    """Crea un HDF5 preasignado y marcado como incompleto."""
    n_groups = int(cfg.n_muestras_por_clase)
    n_samples = 4 * n_groups
    nt = int(cfg.ventana_simulacion)

    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as f:
        f.attrs["complete"] = False
        f.attrs["accepted_groups"] = 0
        f.attrs["rejected_groups"] = 0
        f.attrs["base_time_tt"] = float(base_time_tt)
        f.attrs["rng_state_json"] = ""
        config_text = json.dumps(asdict(cfg), indent=2)
        f.attrs["config_json"] = config_text

        # Compatibilidad con las CNN V3 anteriores, que leen estos valores
        # como datasets escalares y no como atributos.
        f.create_dataset("accepted_groups", data=np.asarray(0, dtype=np.int32))
        f.create_dataset("rejected_groups", data=np.asarray(0, dtype=np.int32))
        f.create_dataset("config_json", data=np.bytes_(config_text))

        # Series temporales grandes. Float32 reduce a la mitad el espacio.
        temporal = {
            "X": (n_samples, nt, 4),
            "pointing_error_rotvec_rad": (n_samples, nt, 3),
            "pointing_error_norm_deg": (n_samples, nt),
            "apparent_magnitude": (n_samples, nt),
            "observed_magnitude": (n_samples, nt),
            "apparent_magnitude_obs2": (n_samples, nt),
            "observed_magnitude_obs2": (n_samples, nt),
            "snr": (n_samples, nt),
            "snr_obs2": (n_samples, nt),
            "sigma_mag": (n_samples, nt),
            "sigma_mag_obs2": (n_samples, nt),
        }
        for name, shape in temporal.items():
            if len(shape) == 3:
                chunks = (1, shape[1], shape[2])
            else:
                chunks = (1, shape[1])
            f.create_dataset(
                name,
                shape=shape,
                dtype=np.float32,
                chunks=chunks,
                compression="gzip",
                compression_opts=4,
            )

        # Metadatos por muestra.
        for name in (
            "rho_diff", "rho_spec", "Lx", "Ly", "Lz", "snr_min",
            "snr_min_obs2", "snr_mean", "snr_max", "fraction_snr_valid",
            "apparent_mag_min", "apparent_mag_mean", "apparent_mag_max",
            "apparent_mag_min_obs2", "apparent_mag_mean_obs2",
            "apparent_mag_max_obs2", "alt_min_deg", "alt_max_deg",
            "dist_min_m", "dist_max_m", "cos_phi_min", "cos_phi_max",
            "alt_min_obs2_deg", "alt_max_obs2_deg", "dist_min_obs2_m",
            "dist_max_obs2_m", "cos_phi_min_obs2", "cos_phi_max_obs2",
            "baseline_angle_min_deg", "baseline_angle_mean_deg",
            "baseline_angle_max_deg",
        ):
            f.create_dataset(name, shape=(n_samples,), dtype=np.float32)

        f.create_dataset("y", shape=(n_samples,), dtype=np.int8)
        f.create_dataset("grupo", shape=(n_samples,), dtype=np.int32)
        f.create_dataset("shininess", shape=(n_samples,), dtype=np.int16)
        f.create_dataset("pointing_error_applies", shape=(n_samples,), dtype=np.bool_)
        f.create_dataset("satelite", shape=(n_samples,), dtype=_string_dtype(96))
        f.create_dataset("forma", shape=(n_samples,), dtype=_string_dtype(32))
        f.create_dataset("split", shape=(n_samples,), dtype=_string_dtype(5))

        # Metadatos globales.
        f.create_dataset("modos", data=np.asarray(MODOS, dtype="S32"))
        f.create_dataset(
            "nombres_legibles",
            data=np.asarray([NOMBRES_LEGIBLES[m] for m in MODOS], dtype="S64"),
        )
        f.create_dataset(
            "channel_names",
            data=np.asarray([
                "delta_mag_obs1",
                "cos_phi_obs1",
                "delta_mag_obs2",
                "cos_phi_obs2",
            ], dtype="S32"),
        )
        f.flush()


def _write_accepted_group(
    f,
    group_id,
    X_group,
    y_group,
    pointing_error_group,
    photometry_group,
    geom,
    shape,
    group_params,
):
    """Escribe directamente las cuatro muestras de un grupo aceptado."""
    start = 4 * group_id
    stop = start + 4
    rows = slice(start, stop)

    X_arr = np.asarray(X_group, dtype=np.float32)
    y_arr = np.asarray(y_group, dtype=np.int8)
    pointing_arr = np.asarray(pointing_error_group, dtype=np.float32)

    f["X"][rows] = X_arr
    f["y"][rows] = y_arr
    f["grupo"][rows] = group_id
    f["pointing_error_rotvec_rad"][rows] = pointing_arr
    f["pointing_error_norm_deg"][rows] = np.rad2deg(
        np.linalg.norm(pointing_arr, axis=2)
    ).astype(np.float32)
    f["pointing_error_applies"][rows] = y_arr != 0

    satellite_name = str(geom["satellite_name"]).encode("utf-8")[:96]
    shape_name = str(shape.name).encode("utf-8")[:32]
    f["satelite"][rows] = satellite_name
    f["forma"][rows] = shape_name
    f["Lx"][rows] = shape.Lx
    f["Ly"][rows] = shape.Ly
    f["Lz"][rows] = shape.Lz
    f["rho_diff"][rows] = group_params["rho_diff"]
    f["rho_spec"][rows] = group_params["rho_spec"]
    f["shininess"][rows] = group_params["shininess"]

    g1 = geom["observer_1"]
    g2 = geom["observer_2"]
    baseline = geom["baseline_angle_deg"]

    # Geometría común a las cuatro clases del grupo.
    common = {
        "alt_min_deg": np.min(g1["alt_deg"]),
        "alt_max_deg": np.max(g1["alt_deg"]),
        "dist_min_m": np.min(g1["dist_obs_m"]),
        "dist_max_m": np.max(g1["dist_obs_m"]),
        "cos_phi_min": np.min(g1["cos_phi"]),
        "cos_phi_max": np.max(g1["cos_phi"]),
        "alt_min_obs2_deg": np.min(g2["alt_deg"]),
        "alt_max_obs2_deg": np.max(g2["alt_deg"]),
        "dist_min_obs2_m": np.min(g2["dist_obs_m"]),
        "dist_max_obs2_m": np.max(g2["dist_obs_m"]),
        "cos_phi_min_obs2": np.min(g2["cos_phi"]),
        "cos_phi_max_obs2": np.max(g2["cos_phi"]),
        "baseline_angle_min_deg": np.min(baseline),
        "baseline_angle_mean_deg": np.mean(baseline),
        "baseline_angle_max_deg": np.max(baseline),
    }
    for name, value in common.items():
        f[name][rows] = np.float32(value)

    for local_idx, photometry in enumerate(photometry_group):
        row = start + local_idx
        p1 = photometry["observer_1"]
        p2 = photometry["observer_2"]

        f["apparent_magnitude"][row] = np.asarray(p1["apparent_magnitude"], dtype=np.float32)
        f["observed_magnitude"][row] = np.asarray(p1["observed_magnitude"], dtype=np.float32)
        f["snr"][row] = np.asarray(p1["snr"], dtype=np.float32)
        f["sigma_mag"][row] = np.asarray(p1["sigma_mag"], dtype=np.float32)
        f["snr_min"][row] = p1["snr_min"]
        f["snr_mean"][row] = p1["snr_mean"]
        f["snr_max"][row] = p1["snr_max"]
        f["fraction_snr_valid"][row] = p1["fraction_snr_valid"]
        f["apparent_mag_min"][row] = p1["apparent_mag_min"]
        f["apparent_mag_mean"][row] = p1["apparent_mag_mean"]
        f["apparent_mag_max"][row] = p1["apparent_mag_max"]

        f["apparent_magnitude_obs2"][row] = np.asarray(p2["apparent_magnitude"], dtype=np.float32)
        f["observed_magnitude_obs2"][row] = np.asarray(p2["observed_magnitude"], dtype=np.float32)
        f["snr_obs2"][row] = np.asarray(p2["snr"], dtype=np.float32)
        f["sigma_mag_obs2"][row] = np.asarray(p2["sigma_mag"], dtype=np.float32)
        f["snr_min_obs2"][row] = p2["snr_min"]
        f["apparent_mag_min_obs2"][row] = p2["apparent_mag_min"]
        f["apparent_mag_mean_obs2"][row] = p2["apparent_mag_mean"]
        f["apparent_mag_max_obs2"][row] = p2["apparent_mag_max"]


def _assign_group_splits(f, n_groups, seed):
    """Asigna 70/15/15 por grupos usando una semilla separada."""
    split_rng = np.random.default_rng(seed)
    all_groups = np.arange(n_groups, dtype=np.int32)
    split_rng.shuffle(all_groups)

    n_train = int(0.70 * n_groups)
    n_val = int(0.15 * n_groups)
    train_groups = all_groups[:n_train]
    val_groups = all_groups[n_train:n_train + n_val]

    group_split = np.full(n_groups, b"test", dtype="S5")
    group_split[train_groups] = b"train"
    group_split[val_groups] = b"val"

    # Cada grupo ocupa cuatro filas consecutivas.
    f["split"][:] = np.repeat(group_split, 4)


def generate_dataset_incremental(cfg):
    """
    Genera el dataset V3 escribiendo cada grupo aceptado directamente en HDF5.

    Si existe un archivo .incomplete.h5 compatible, reanuda desde el último
    grupo comprometido. El modelo físico de generación no cambia.
    """
    final_path = Path(cfg.archivo_salida).expanduser().resolve()
    incomplete_path = final_path.with_name(final_path.stem + ".incomplete.h5")

    ts, eph, cubesats, observer_1, observer_2 = load_resources(cfg)

    if incomplete_path.exists():
        with h5py.File(incomplete_path, "r") as f:
            if bool(f.attrs.get("complete", False)):
                raise RuntimeError("El archivo incompleto figura como completo.")
            accepted_groups = int(f.attrs["accepted_groups"])
            rejected_groups = int(f.attrs["rejected_groups"])
            base_time_tt = float(f.attrs["base_time_tt"])
            rng_state_json = f.attrs["rng_state_json"]
            stored_config = json.loads(f.attrs["config_json"])

        if int(stored_config["n_muestras_por_clase"]) != int(cfg.n_muestras_por_clase):
            raise RuntimeError("El objetivo del archivo incompleto no coincide con cfg.")
        if int(stored_config["ventana_simulacion"]) != int(cfg.ventana_simulacion):
            raise RuntimeError("La ventana del archivo incompleto no coincide con cfg.")

        rng = np.random.default_rng()
        if rng_state_json:
            rng.bit_generator.state = json.loads(rng_state_json)
        else:
            raise RuntimeError("El archivo incompleto no contiene estado RNG válido.")

        print(f"Reanudando: {accepted_groups} grupos aceptados y {rejected_groups} rechazados.")
    else:
        rng = np.random.default_rng(cfg.seed)
        base_time_tt = float(ts.now().tt)
        accepted_groups = 0
        rejected_groups = 0
        _create_incremental_h5(incomplete_path, cfg, base_time_tt)
        with h5py.File(incomplete_path, "r+") as f:
            f.attrs["rng_state_json"] = json.dumps(rng.bit_generator.state)
            f.flush()

    with h5py.File(incomplete_path, "r+") as f:
        while accepted_groups < cfg.n_muestras_por_clase:
            if accepted_groups + rejected_groups >= cfg.max_grupos_intentados:
                raise RuntimeError("Se alcanzó el máximo de grupos intentados.")

            # IMPORTANTE: find_valid_geometry debe recibir base_time_tt.
            geom = find_valid_geometry(
                cfg=cfg,
                ts=ts,
                eph=eph,
                cubesats=cubesats,
                observer_1=observer_1,
                observer_2=observer_2,
                rng=rng,
                base_time_tt=base_time_tt,
            )

            if geom is None:
                rejected_groups += 1
                # Se guarda estado también tras un rechazo para reanudación exacta.
                f.attrs["rejected_groups"] = rejected_groups
                f["rejected_groups"][()] = rejected_groups
                f.attrs["rng_state_json"] = json.dumps(rng.bit_generator.state)
                if rejected_groups % 100 == 0:
                    f.flush()
                continue

            shape = rng.choice(FORMAS_CUBESAT)
            group_params = {
                "rho_diff": rng.choice([0.10, 0.25, 0.40]),
                "rho_spec": rng.choice([0.20, 0.50, 0.80]),
                "shininess": rng.choice([20, 80, 200]),
            }

            (
                X_group,
                y_group,
                pointing_error_group,
                photometry_group,
                reasons,
            ) = generate_paired_group(
                geom=geom,
                shape=shape,
                cfg=cfg,
                rng=rng,
                group_params=group_params,
            )

            if X_group is None:
                rejected_groups += 1
                f.attrs["rejected_groups"] = rejected_groups
                f["rejected_groups"][()] = rejected_groups
                f.attrs["rng_state_json"] = json.dumps(rng.bit_generator.state)
                if rejected_groups % 100 == 0:
                    f.flush()
                continue

            _write_accepted_group(
                f=f,
                group_id=accepted_groups,
                X_group=X_group,
                y_group=y_group,
                pointing_error_group=pointing_error_group,
                photometry_group=photometry_group,
                geom=geom,
                shape=shape,
                group_params=group_params,
            )

            # El grupo solo se considera comprometido después de escribirlo entero.
            accepted_groups += 1
            f.attrs["accepted_groups"] = accepted_groups
            f.attrs["rejected_groups"] = rejected_groups
            f["accepted_groups"][()] = accepted_groups
            f["rejected_groups"][()] = rejected_groups
            f.attrs["rng_state_json"] = json.dumps(rng.bit_generator.state)
            f.flush()

            if accepted_groups % 10 == 0 or accepted_groups == cfg.n_muestras_por_clase:
                attempted = accepted_groups + rejected_groups
                percentage = 100.0 * accepted_groups / cfg.n_muestras_por_clase
                print(
                    "\rProgreso: {}/{} aceptados | {} rechazados | "
                    "{} intentados | {:.2f}%".format(
                        accepted_groups,
                        cfg.n_muestras_por_clase,
                        rejected_groups,
                        attempted,
                        percentage,
                    ),
                    end="",
                    flush=True,
                )

        _assign_group_splits(f, accepted_groups, cfg.seed)
        f.attrs["complete"] = True
        f.attrs["accepted_groups"] = accepted_groups
        f.attrs["rejected_groups"] = rejected_groups
        f["accepted_groups"][()] = accepted_groups
        f["rejected_groups"][()] = rejected_groups
        f.flush()

    if final_path.exists():
        raise FileExistsError(f"Ya existe el archivo final: {final_path}")
    incomplete_path.rename(final_path)

    print("\n" + "=" * 72)
    print("DATASET GENERADO CON EXITO")
    print(f"Archivo: {final_path}")
    print(f"X: ({4 * accepted_groups}, {cfg.ventana_simulacion}, 4)")
    print(f"y: ({4 * accepted_groups},)")
    print(f"Grupos aceptados: {accepted_groups}")
    print(f"Grupos rechazados: {rejected_groups}")
    print("=" * 72)


def main():
    cfg = SimConfig(
        n_muestras_por_clase=100000,
        ventana_simulacion=300,
        archivo_salida=(
            os.environ.get("CUBESATS_WORK", "cubesats_work") + "/dataset03/data/"
            "cubesat_simdatasetV3_2obs_100000grupos_seed12345.h5"
            
        ),
        seed=12345,
        debug=False,
    )
    generate_dataset_incremental(cfg)


if __name__ == "__main__":
    main()
