"""
Simulador sintético de curvas de luz de CubeSats observados desde dos
estaciones. Versión V4 (revisión de Mathematics, noviembre de 2026).

Parte de V3.1 (Cubesat_sim_aleat_V3.1_dos_observatorios_incremental_100000_grupos.py).
La física por defecto (preset "base") es la de V3.1. Los cambios de V4 están
marcados en el código con la etiqueta [V4]:

    1. Época fija y reproducible: cada grupo toma un instante aleatorio
       uniforme en [2026-01-01 00:00 UTC, +365 d) a partir de la semilla.
    2. Re-epocado del TLE en ese instante (propagación SGP4 siempre < 1 día).
    3. Ventana configurable (300 s o 600 s).
    4. Recuento de TODOS los motivos de rechazo, también los intentos de
       geometría (antes solo se contaban los grupos).
    5. Se guardan, por estación: magnitud sin ruido (con NaN), extinción,
       distancia, altura e iluminación; y por grupo el instante inicial,
       el TLE usado y la ω inicial de Euler.
    6. Parámetros configurables: ω de Euler, error de apuntado y promediado
       de exposición.
    7. Cálculo fotométrico vectorizado (mismo resultado que V3.1, más rápido).

Modos de actitud (etiquetas):
    0. free_euler   1. lvlh_nadir   2. sun_pointing   3. inertial_pointing

Uso (ejemplos):
    python Cubesat_sim_V4.py --preset base  --n-grupos 100 --salida piloto_base.h5
    python Cubesat_sim_V4.py --preset euler --n-grupos 20000 --salida D-euler.h5
"""

from dataclasses import dataclass, asdict, replace
from pathlib import Path
import argparse
import json
import time
import warnings

import numpy as np
import h5py
from skyfield.api import load, wgs84, EarthSatellite
from sgp4.api import Satrec, WGS72
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation as R_scipy

warnings.filterwarnings("ignore")

VERSION_SIMULADOR = "V4.0"


# =============================================================================
# 1. CONFIGURACIÓN GENERAL
# =============================================================================

@dataclass
class SimConfig:
    """Configuración global. Los valores por defecto reproducen V3.1."""

    # Dataset
    n_muestras_por_clase: int = 5          # = número de grupos aceptados
    ventana_simulacion: int = 300          # s, cadencia 1 Hz
    archivo_salida: str = "cubesat_simdatasetV4.h5"
    nombre_preset: str = "base"

    # Reproducibilidad
    seed: int | None = 12345
    debug: bool = False
    # [V4] Trozos para ejecución en paralelo (job array de SLURM).
    # El trozo k usa la semilla seed_dataset + k. -1 = sin trocear.
    trozo: int = -1
    seed_dataset: int | None = 12345

    # [V4] Época temporal.
    #   "fija": instante uniforme en [epoca_referencia_utc, +duracion_epoca_dias)
    #   "v31" : comportamiento de V3.1 (ts.now() + U(0,5) días). Solo para
    #           la prueba de regresión; no usar para datasets nuevos.
    modo_epoca: str = "fija"
    epoca_referencia_utc: str = "2026-01-01T00:00:00"
    duracion_epoca_dias: float = 365.0
    # [V4] Re-epocar el TLE al instante elegido (ver make_satellite_at).
    reepocar_tle: bool = True

    # [V4] Rotación libre (Euler).
    #   "componentes": V3.1, cada componente de ω ~ U(-max, max) en rad/s.
    #   "modulo"     : |ω| ~ U(min, max) en °/s, dirección isótropa.
    euler_omega_modo: str = "componentes"
    euler_omega_comp_max_rad_s: float = 3.0
    euler_omega_min_deg_s: float = 0.5
    euler_omega_max_deg_s: float = 5.0

    # Error efectivo de apuntado (Gauss-Markov 3D a 1 Hz, modos controlados).
    pointing_error_rho: float = 0.95
    pointing_error_rms_deg: float = 0.01
    pointing_error_max_deg: float = 0.10

    # [V4] Promediado de exposición: cada muestra de 1 s es la media del flujo
    # en n_subexposicion instantes repartidos en [t-0.5 s, t+0.5 s].
    # 1 = muestreo instantáneo (V3.1).
    n_subexposicion: int = 1

    # Límites de intentos
    max_grupos_intentados: int = 2_000_000
    max_intentos_geometria: int = 3000

    # Observatorios
    nombre_observador_1: str = "observatorio_1"
    lat_observador_1_deg: float = 43.02
    lon_observador_1_deg: float = -5.90
    elevacion_observador_1_m: float = 0.0

    nombre_observador_2: str = "toulouse"
    lat_observador_2_deg: float = 43.600000
    lon_observador_2_deg: float = 1.433056
    elevacion_observador_2_m: float = 0.0

    # Condiciones geométricas
    altura_minima_grados: float = 10.0
    distancia_minima_m: float = 300_000.0
    filtrar_observador_oscuro: bool = True
    altura_sol_maxima_observador_deg: float = -6.0
    filtrar_satelite_iluminado: bool = True
    max_puntos_no_iluminados: int = 30

    # Fotometría
    constante_solar: float = 1361.0
    mag_sol: float = -26.74
    ua_metros: float = 149_597_870_700.0
    k_extincion: float = 0.2

    mag_min_admisible: float = -5.0
    mag_max_admisible: float = 20.0
    magnitud_referencia_snr: float = 14.0
    snr_referencia: float = 10.0
    snr_minima: float = 10.0
    fraccion_minima_snr: float = 0.90
    max_nans_curva: int = 20

    distancia_referencia_m: float = 500_000.0

    url_celestrak: str = (
        "https://celestrak.org/NORAD/elements/gp.php?GROUP=cubesat&FORMAT=tle"
    )
    archivo_tle_local: str = "cubesats_modernos.txt"


# [V4] Presets de los datasets de la revisión. Solo cambian lo indicado.
PRESETS = {
    # D-base: física de V3.1.
    "base": dict(),
    # D-euler: rotación lenta (pocos °/s) con promediado de exposición de 1 s.
    "euler": dict(
        euler_omega_modo="modulo",
        euler_omega_min_deg_s=0.5,
        euler_omega_max_deg_s=5.0,
        n_subexposicion=10,
    ),
    # D-ap1: error de apuntado de 1° RMS. La saturación se fija en 10·RMS,
    # igual que en V3.1 (0,1° para 0,01°): en la práctica nunca actúa.
    "ap1": dict(
        pointing_error_rms_deg=1.0,
        pointing_error_max_deg=10.0,
    ),
}


@dataclass
class CubesatShape:
    name: str
    Lx: float
    Ly: float
    Lz: float


@dataclass
class Face:
    normal_body: np.ndarray
    area: float
    name: str


MODOS = ["free_euler", "lvlh_nadir", "sun_pointing", "inertial_pointing"]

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
# 2. UTILIDADES MATEMÁTICAS (sin cambios respecto a V3.1)
# =============================================================================

def unit(v, eps=1e-15):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < eps:
        return v
    return v / n


def unit_rows(v, eps=1e-15):
    """[V4] Normaliza por filas un array (..., 3)."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n < eps, v, v / np.where(n < eps, 1.0, n))


def rotation_about_axis(axis, angle_rad):
    axis = unit(axis)
    return R_scipy.from_rotvec(axis * angle_rad).as_matrix()


def frame_from_z(z_axis, roll_rad=0.0, ref=None):
    """Matriz cuerpo -> inercial con +Z del cuerpo apuntando a z_axis."""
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
    c, s = np.cos(roll_rad), np.sin(roll_rad)
    return np.column_stack((c * x + s * y, -s * x + c * y, z))


def generate_gauss_markov_pointing_error(cfg, rng):
    """Error de apuntado Gauss-Markov 3D a 1 Hz (igual que V3.1)."""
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
        errors[i] = rho * errors[i - 1] + rng.normal(0.0, sigma_innov, size=3)
        norm_i = np.linalg.norm(errors[i])
        if norm_i > max_rad:
            errors[i] *= max_rad / norm_i
    return errors


def simple_airmass(alt_deg):
    alt_rad = np.radians(alt_deg)
    return np.where(alt_deg > 5.0, 1.0 / np.sin(alt_rad), 10.0)


# =============================================================================
# 3. GEOMETRÍA DEL CUBESAT (sin cambios)
# =============================================================================

def build_box_faces(shape):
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
    Lx, Ly, Lz = shape.Lx, shape.Ly, shape.Lz
    return (
        mass / 12.0 * (Ly**2 + Lz**2),
        mass / 12.0 * (Lx**2 + Lz**2),
        mass / 12.0 * (Lx**2 + Ly**2),
    )


# =============================================================================
# 4. RECURSOS SKYFIELD Y GEOMETRÍA ORBITAL
# =============================================================================

def load_resources(cfg):
    print(f"Iniciando simulador {VERSION_SIMULADOR} (preset '{cfg.nombre_preset}')...")
    ts = load.timescale()
    eph = load("de421.bsp")
    # [V4] Los TLE deben estar congelados en un fichero local: si faltase,
    # Skyfield descargaría unos nuevos de CelesTrak y el dataset ya no
    # sería reproducible. Por eso se exige que exista.
    if not Path(cfg.archivo_tle_local).is_file():
        raise FileNotFoundError(f"No existe el fichero de TLE local: {cfg.archivo_tle_local}")
    cubesats = load.tle_file(cfg.url_celestrak, filename=cfg.archivo_tle_local)
    print(f"Cargados {len(cubesats)} CubeSats desde TLEs.")
    observer_1 = wgs84.latlon(cfg.lat_observador_1_deg, cfg.lon_observador_1_deg,
                              elevation_m=cfg.elevacion_observador_1_m)
    observer_2 = wgs84.latlon(cfg.lat_observador_2_deg, cfg.lon_observador_2_deg,
                              elevation_m=cfg.elevacion_observador_2_m)
    return ts, eph, cubesats, observer_1, observer_2


def make_satellite_at(satellite, t_new, ts):
    """
    [V4] Re-epoca un TLE al instante t_new.

    Propagar con SGP4 un TLE de mayo de 2026 hasta cualquier fecha de 2026
    acumula meses de frenado atmosférico (algunos satélites llegan a
    reentrar) y errores crecientes. En lugar de eso se construye un TLE
    nuevo con época t_new que conserva los elementos medios del real
    (inclinación i, excentricidad e, movimiento medio n y B*) y en el que el
    nodo Ω, el argumento del perigeo ω y la anomalía media M se han avanzado
    con las tasas seculares de J2 que calcula el propio SGP4:

        Ω(t_new) = Ω0 + dΩ/dt · Δt,   ω(t_new) = ω0 + dω/dt · Δt,
        M(t_new) = M0 + dM/dt · Δt.

    Así la órbita es la de un satélite real, la propagación posterior dura
    menos de un día, y el plano orbital precesa como en la realidad (en las
    órbitas heliosíncronas se conserva la hora local del nodo).
    """
    m = satellite.model
    dt_min = (t_new.tt - satellite.epoch.tt) * 1440.0
    two_pi = 2.0 * np.pi
    sat_new = Satrec()
    sat_new.sgp4init(
        WGS72, "i", m.satnum,
        t_new.ut1 - 2433281.5,                 # días desde 1949-12-31 00:00 UT
        m.bstar, m.ndot, m.nddot, m.ecco,
        (m.argpo + m.argpdot * dt_min) % two_pi,
        m.inclo,
        (m.mo + m.mdot * dt_min) % two_pi,
        m.no_kozai,
        (m.nodeo + m.nodedot * dt_min) % two_pi,
    )
    return EarthSatellite.from_satrec(sat_new, ts)


def sun_altitude_from_observer(eph, observer, times):
    return (eph["earth"] + observer).at(times).observe(eph["sun"]).apparent().altaz()[0].degrees


def observer_geometry(satellite, observer, observer_name, times, eph, pos_sat, v_sun, cfg):
    """Geometría topocéntrica para un observatorio (igual que V3.1)."""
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
    v_obs = vec_sat_obs / np.linalg.norm(vec_sat_obs, axis=0)
    cos_phi = np.einsum("ij,ij->j", v_sun, v_obs)
    extinction = cfg.k_extincion * simple_airmass(alt_deg)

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


def simultaneous_window_start(satellite, observer_1, observer_2, t0, t1, cfg, ts, rng):
    """Inicio de un solapamiento visible de al menos ventana_simulacion s."""
    intervals = []
    for observer in (observer_1, observer_2):
        times_events, events = satellite.find_events(
            observer, t0, t1, altitude_degrees=cfg.altura_minima_grados)
        current = []
        for i in range(len(events) - 2):
            if events[i] == 0 and events[i + 1] == 1 and events[i + 2] == 2:
                current.append((times_events[i].tt, times_events[i + 2].tt))
        intervals.append(current)

    candidates = []
    for start_1, end_1 in intervals[0]:
        for start_2, end_2 in intervals[1]:
            start, end = max(start_1, start_2), min(end_1, end_2)
            duration_s = (end - start) * 86400.0
            if duration_s >= cfg.ventana_simulacion:
                candidates.append((start, end, duration_s))
    if not candidates:
        return None

    start, end, duration_s = candidates[rng.integers(0, len(candidates))]
    offset_s = rng.uniform(0.0, duration_s - cfg.ventana_simulacion)
    return ts.tt_jd(start + offset_s / 86400.0)


def find_valid_geometry(cfg, ts, eph, cubesats, observer_1, observer_2, rng,
                        base_time_tt, rejections):
    """
    Busca una ventana simultánea válida para los dos observatorios.

    [V4] `rejections` es un diccionario global que acumula TODOS los motivos
    de rechazo de los intentos de geometría. Devuelve (geom, n_intentos).
    """
    def reject(reason):
        rejections[reason] = rejections.get(reason, 0) + 1

    W = cfg.ventana_simulacion

    for attempt in range(1, cfg.max_intentos_geometria + 1):
        if cfg.debug and attempt % 100 == 0:
            print(f"  Intento geometría {attempt}/{cfg.max_intentos_geometria}")

        # Mismo orden de sorteos que V3.1: primero satélite, después instante.
        satellite_tle = rng.choice(cubesats)
        tle_index = next(k for k, s in enumerate(cubesats) if s is satellite_tle)

        if cfg.modo_epoca == "v31":
            t_offset_days = rng.uniform(0.0, 5.0)
        elif cfg.modo_epoca == "fija":
            # [V4] instante uniforme dentro del año de referencia.
            t_offset_days = rng.uniform(0.0, cfg.duracion_epoca_dias)
        else:
            raise ValueError(f"modo_epoca no reconocido: {cfg.modo_epoca}")

        t0 = ts.tt_jd(base_time_tt + t_offset_days)
        t1 = ts.tt_jd(t0.tt + 1.0)

        if cfg.reepocar_tle and cfg.modo_epoca == "fija":
            satellite = make_satellite_at(satellite_tle, t0, ts)
        else:
            satellite = satellite_tle

        t_start = simultaneous_window_start(satellite, observer_1, observer_2,
                                            t0, t1, cfg, ts, rng)
        if t_start is None:
            reject(f"sin_ventana_simultanea_{W}s")
            continue

        times = ts.tt_jd(t_start.tt + np.arange(W) / 86400.0)
        sat_geo = satellite.at(times)
        pos_sat = sat_geo.position.m
        vel_sat = sat_geo.velocity.m_per_s
        if not np.all(np.isfinite(pos_sat)):
            reject("error_sgp4")
            continue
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
            sunlit = np.ones(W, dtype=bool)

        geom_1, reason_1 = observer_geometry(satellite, observer_1, cfg.nombre_observador_1,
                                             times, eph, pos_sat, v_sun, cfg)
        if geom_1 is None:
            reject(reason_1)
            continue
        geom_2, reason_2 = observer_geometry(satellite, observer_2, cfg.nombre_observador_2,
                                             times, eph, pos_sat, v_sun, cfg)
        if geom_2 is None:
            reject(reason_2)
            continue

        cos_baseline = np.einsum("ij,ij->j", geom_1["v_obs"], geom_2["v_obs"])
        baseline_angle_deg = np.degrees(np.arccos(np.clip(cos_baseline, -1.0, 1.0)))

        return {
            "satellite": satellite,
            "satellite_name": getattr(satellite_tle, "name", "nombre_no_disponible"),
            "tle_index": tle_index,
            "satnum": int(satellite_tle.model.satnum),
            "t_ref_tt": float(t0.tt),
            "t_start_tt": float(t_start.tt),
            "t_start_utc": t_start.utc_strftime("%Y-%m-%dT%H:%M:%S"),
            "times": times,
            "pos_sat": pos_sat,
            "vel_sat": vel_sat,
            "v_sun": v_sun,
            "dist_sun_m": dist_sat_sun_m,
            "sunlit": sunlit,
            "observer_1": geom_1,
            "observer_2": geom_2,
            "baseline_angle_deg": baseline_angle_deg,
        }, attempt

    reject("geometria_agotada")
    return None, cfg.max_intentos_geometria


# =============================================================================
# 4b. [V4] REJILLA FINA PARA EL PROMEDIADO DE EXPOSICIÓN
# =============================================================================

def subexposure_offsets(cfg):
    """Desfases (s) de las subexposiciones respecto al centro de cada muestra."""
    N = int(cfg.n_subexposicion)
    if N < 1:
        raise ValueError("n_subexposicion debe ser >= 1.")
    return (np.arange(N) + 0.5) / N - 0.5          # N=1 -> [0.0]


def fine_times(cfg):
    """Instantes (s desde el inicio de la ventana) de la rejilla fina."""
    W = cfg.ventana_simulacion
    return (np.arange(W)[:, None] + subexposure_offsets(cfg)[None, :]).ravel()


def interp_rows(t_fine, y):
    """
    Interpola linealmente y (3, W) o (W,) muestreado en t = 0..W-1 a t_fine,
    extrapolando linealmente en los bordes. Para N=1 devuelve y exactamente.
    """
    y = np.asarray(y, dtype=float)
    W = y.shape[-1]
    i0 = np.clip(np.floor(t_fine).astype(int), 0, W - 2)
    w = t_fine - i0
    return y[..., i0] * (1.0 - w) + y[..., i0 + 1] * w


# =============================================================================
# 5. MODELOS DE ACTITUD
# =============================================================================
# [V4] Cada función devuelve la actitud en la rejilla fina (W·N instantes).
# Con N = 1 la rejilla fina es la de 1 Hz y el resultado es el de V3.1.

def attitude_free_euler(shape, cfg, rng):
    """Rotación libre (ecuaciones de Euler + cuaternión cuerpo -> inercial)."""
    Ix, Iy, Iz = box_inertia(shape, mass=1.0)

    if cfg.euler_omega_modo == "componentes":           # V3.1
        a = cfg.euler_omega_comp_max_rad_s
        w0 = rng.uniform(-a, a, size=3)
    elif cfg.euler_omega_modo == "modulo":              # [V4]
        direction = unit(rng.normal(size=3))
        modulus = np.deg2rad(rng.uniform(cfg.euler_omega_min_deg_s,
                                         cfg.euler_omega_max_deg_s))
        w0 = modulus * direction
    else:
        raise ValueError(f"euler_omega_modo no reconocido: {cfg.euler_omega_modo}")

    q0 = R_scipy.random(random_state=rng).as_quat()

    def rhs(t, state):
        qx, qy, qz, qw = state[0:4]
        wx, wy, wz = state[4:7]
        return [
            0.5 * (qw * wx + qy * wz - qz * wy),
            0.5 * (qw * wy + qz * wx - qx * wz),
            0.5 * (qw * wz + qx * wy - qy * wx),
            -0.5 * (qx * wx + qy * wy + qz * wz),
            ((Iy - Iz) / Ix) * wy * wz,
            ((Iz - Ix) / Iy) * wz * wx,
            ((Ix - Iy) / Iz) * wx * wy,
        ]

    t_eval = fine_times(cfg)
    sol = solve_ivp(rhs, [t_eval[0], t_eval[-1]], list(q0) + list(w0),
                    t_eval=t_eval, rtol=1e-8, atol=1e-10, max_step=0.2)
    if not sol.success or sol.y.shape[1] != len(t_eval):
        return None, w0

    qs = sol.y[0:4, :].T
    qs /= np.linalg.norm(qs, axis=1)[:, None]
    return R_scipy.from_quat(qs).as_matrix(), w0


def _errors_to_fine(errors, cfg):
    """[V4] Lleva el error Gauss-Markov de 1 Hz a la rejilla fina."""
    if cfg.n_subexposicion == 1:
        return errors
    return interp_rows(fine_times(cfg), errors.T).T


def _apply_errors(R_nominal, errors_fine):
    """R = R_error · R_nominal, vectorizado (igual que V3.1)."""
    return np.einsum("nij,njk->nik", R_scipy.from_rotvec(errors_fine).as_matrix(), R_nominal)


def attitude_lvlh_nadir(geom_fine, cfg, rng):
    pos_sat = geom_fine["pos_sat"]
    vel_sat = geom_fine["vel_sat"]
    roll0 = rng.uniform(0.0, 2.0 * np.pi)
    pointing_errors = generate_gauss_markov_pointing_error(cfg, rng)

    M = pos_sat.shape[1]
    R_nominal = np.zeros((M, 3, 3))
    for i in range(M):
        r, v = pos_sat[:, i], vel_sat[:, i]
        z = -unit(r)
        x = v - np.dot(v, z) * z
        if np.linalg.norm(x) < 1e-12:
            x = np.array([1.0, 0.0, 0.0])
        x = unit(x)
        y = unit(np.cross(z, x))
        x = unit(np.cross(y, z))
        R_lvlh = np.column_stack((x, y, z))
        R_nominal[i] = rotation_about_axis(z, roll0) @ R_lvlh
    return _apply_errors(R_nominal, _errors_to_fine(pointing_errors, cfg)), pointing_errors


def attitude_sun_pointing(geom_fine, cfg, rng):
    v_sun = geom_fine["v_sun"]
    roll0 = rng.uniform(0.0, 2.0 * np.pi)
    pointing_errors = generate_gauss_markov_pointing_error(cfg, rng)
    M = v_sun.shape[1]
    R_nominal = np.stack([frame_from_z(v_sun[:, i], roll_rad=roll0) for i in range(M)])
    return _apply_errors(R_nominal, _errors_to_fine(pointing_errors, cfg)), pointing_errors


def attitude_inertial_pointing(geom_fine, cfg, rng):
    R0 = R_scipy.random(random_state=rng).as_matrix()
    pointing_errors = generate_gauss_markov_pointing_error(cfg, rng)
    M = geom_fine["v_sun"].shape[1]
    R_nominal = np.broadcast_to(R0, (M, 3, 3))
    return _apply_errors(R_nominal, _errors_to_fine(pointing_errors, cfg)), pointing_errors


def generate_attitude_matrices(mode, geom_fine, shape, cfg, rng):
    """Devuelve (actitud en rejilla fina, error de apuntado a 1 Hz, ω0)."""
    W = cfg.ventana_simulacion
    nan_err = np.full((W, 3), np.nan)
    nan_w = np.full(3, np.nan)
    if mode == "free_euler":
        attitude, w0 = attitude_free_euler(shape, cfg, rng)
        return attitude, nan_err, w0
    if mode == "lvlh_nadir":
        a, e = attitude_lvlh_nadir(geom_fine, cfg, rng)
        return a, e, nan_w
    if mode == "sun_pointing":
        a, e = attitude_sun_pointing(geom_fine, cfg, rng)
        return a, e, nan_w
    if mode == "inertial_pointing":
        a, e = attitude_inertial_pointing(geom_fine, cfg, rng)
        return a, e, nan_w
    raise ValueError(f"Modo no reconocido: {mode}")


# =============================================================================
# 6. MODELO FOTOMÉTRICO
# =============================================================================

def build_fine_geometry(geom, cfg):
    """
    [V4] Geometría en la rejilla fina, interpolada linealmente desde 1 Hz.
    En 1 s la línea de visión cambia menos de ~1°, así que la interpolación
    lineal es más que suficiente. Con N = 1 se devuelven los mismos arrays.
    """
    if cfg.n_subexposicion == 1:
        return {
            "pos_sat": geom["pos_sat"], "vel_sat": geom["vel_sat"],
            "v_sun": geom["v_sun"], "dist_sun_m": geom["dist_sun_m"],
            "v_obs_1": geom["observer_1"]["v_obs"], "dist_1": geom["observer_1"]["dist_obs_m"],
            "v_obs_2": geom["observer_2"]["v_obs"], "dist_2": geom["observer_2"]["dist_obs_m"],
        }
    tf = fine_times(cfg)
    norm_cols = lambda v: v / np.linalg.norm(v, axis=0)
    return {
        "pos_sat": interp_rows(tf, geom["pos_sat"]),
        "vel_sat": interp_rows(tf, geom["vel_sat"]),
        "v_sun": norm_cols(interp_rows(tf, geom["v_sun"])),
        "dist_sun_m": interp_rows(tf, geom["dist_sun_m"]),
        "v_obs_1": norm_cols(interp_rows(tf, geom["observer_1"]["v_obs"])),
        "dist_1": interp_rows(tf, geom["observer_1"]["dist_obs_m"]),
        "v_obs_2": norm_cols(interp_rows(tf, geom["observer_2"]["v_obs"])),
        "dist_2": interp_rows(tf, geom["observer_2"]["dist_obs_m"]),
    }


def total_flux_vectorized(attitude, faces, v_sun, v_obs, dist_obs_m, dist_sun_m, cfg, group_params):
    """
    [V4] Flujo total recibido (W/m², relativo) en cada instante de la rejilla.

    Mismas fórmulas que reflected_flux_face de V3.1, para todas las caras e
    instantes a la vez:
        μs = max(0, n·s), μo = max(0, n·o)       (la cara cuenta si ambos > 0)
        F_d = (ρd/π) μs μo
        r = unit(2 μs n − s),  F_s = ρs μs max(0, r·o)^α
        F = E_sol(t) · Σ A (F_d + F_s) / d²
    """
    normals = np.array([f.normal_body for f in faces])           # (6,3)
    areas = np.array([f.area for f in faces])                     # (6,)
    n = np.einsum("mij,fj->mfi", attitude, normals)               # (M,6,3)
    n = unit_rows(n)
    s = unit_rows(v_sun.T)[:, None, :]                            # (M,1,3)
    o = unit_rows(v_obs.T)[:, None, :]

    mu_s = np.maximum(0.0, np.sum(n * s, axis=-1))                # (M,6)
    mu_o = np.maximum(0.0, np.sum(n * o, axis=-1))
    visible = (mu_s > 0.0) & (mu_o > 0.0)

    lambert = (group_params["rho_diff"] / np.pi) * mu_s * mu_o
    r = unit_rows(2.0 * mu_s[..., None] * n - s)
    spec_angle = np.maximum(0.0, np.sum(r * o, axis=-1))
    specular = group_params["rho_spec"] * mu_s * spec_angle ** group_params["shininess"]

    irradiance = cfg.constante_solar * (cfg.ua_metros / dist_sun_m) ** 2   # (M,)
    face_flux = np.where(visible, irradiance[:, None] * areas[None, :] * (lambert + specular), 0.0)
    return np.sum(face_flux / (dist_obs_m[:, None] ** 2), axis=1)


def light_curve(geom, geom_fine, which, attitude, faces, cfg, group_params):
    """
    Magnitud aparente SIN ruido (incluye extinción), a 1 Hz.
    [V4] Con promediado, se promedia el FLUJO de las N subexposiciones y
    después se pasa a magnitud (así es como integra un detector).
    """
    W, N = cfg.ventana_simulacion, cfg.n_subexposicion
    flux = total_flux_vectorized(attitude, faces, geom_fine["v_sun"],
                                 geom_fine[f"v_obs_{which}"], geom_fine[f"dist_{which}"],
                                 geom_fine["dist_sun_m"], cfg, group_params)
    flux = flux.reshape(W, N).mean(axis=1)

    obs = geom[f"observer_{which}"]
    magnitudes = np.full(W, np.nan)
    ok = geom["sunlit"] & (flux > 0.0)
    magnitudes[ok] = cfg.mag_sol - 2.5 * np.log10(flux[ok] / cfg.constante_solar) + obs["extinction"][ok]
    return magnitudes


# =============================================================================
# 7. POSTPROCESADO (sin cambios de física)
# =============================================================================

def normalize_magnitude_curve(magnitudes, geom, cfg):
    distance_correction = 5.0 * np.log10(geom["dist_obs_m"] / cfg.distancia_referencia_m)
    x = magnitudes - geom["extinction"] - distance_correction
    return x - np.mean(x)


def snr_from_apparent_magnitude(magnitudes, cfg):
    return cfg.snr_referencia * 10.0 ** (-0.4 * (magnitudes - cfg.magnitud_referencia_snr))


def postprocess_curve(magnitudes, geom, cfg, rng):
    """Detectabilidad, ruido y normalización (igual que V3.1)."""
    n_nan = int(np.isnan(magnitudes).sum())
    if n_nan > cfg.max_nans_curva:
        return None, None, "demasiados_nans"
    if np.all(np.isnan(magnitudes)):
        return None, None, "todo_nan"

    magnitudes_aparentes = np.nan_to_num(magnitudes, nan=np.nanmean(magnitudes))
    mag_min = float(np.min(magnitudes_aparentes))
    mag_max = float(np.max(magnitudes_aparentes))
    if mag_min < cfg.mag_min_admisible:
        return None, None, "demasiado_brillante"
    if mag_max > cfg.mag_max_admisible:
        return None, None, "demasiado_debil"

    snr = snr_from_apparent_magnitude(magnitudes_aparentes, cfg)
    fraccion_snr_valida = float(np.mean(snr >= cfg.snr_minima))
    if fraccion_snr_valida < cfg.fraccion_minima_snr:
        return None, None, "snr_insuficiente"

    sigma_mag = 1.0857 / snr
    magnitudes_observadas = magnitudes_aparentes + rng.normal(0.0, sigma_mag)
    delta_mag = normalize_magnitude_curve(magnitudes_observadas, geom, cfg)
    sample = np.stack((delta_mag, geom["cos_phi"]), axis=1)

    photometry = {
        "noiseless_magnitude_raw": magnitudes,                  # [V4] con NaN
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

def generate_sample(mode, geom, geom_fine, shape, cfg, rng, group_params):
    faces = build_box_faces(shape)
    attitude, pointing_errors, w0 = generate_attitude_matrices(mode, geom_fine, shape, cfg, rng)
    if attitude is None:
        return None, None, None, None, "fallo_actitud"

    mags_1 = light_curve(geom, geom_fine, 1, attitude, faces, cfg, group_params)
    mags_2 = light_curve(geom, geom_fine, 2, attitude, faces, cfg, group_params)

    sample_1, phot_1, reason_1 = postprocess_curve(mags_1, geom["observer_1"], cfg, rng)
    if sample_1 is None:
        return None, None, None, None, "obs1_" + reason_1
    sample_2, phot_2, reason_2 = postprocess_curve(mags_2, geom["observer_2"], cfg, rng)
    if sample_2 is None:
        return None, None, None, None, "obs2_" + reason_2

    sample = np.concatenate((sample_1, sample_2), axis=1)
    return sample, pointing_errors, {"observer_1": phot_1, "observer_2": phot_2}, w0, "ok"


def generate_paired_group(geom, shape, cfg, rng, group_params):
    """
    Genera las cuatro curvas del grupo. [V4] Devuelve también el motivo del
    rechazo ("<modo>:<motivo>") si alguna falla.
    """
    geom_fine = build_fine_geometry(geom, cfg)
    X_group, y_group, pe_group, ph_group, w_group = [], [], [], [], []
    for label, mode in enumerate(MODOS):
        sample, pe, ph, w0, reason = generate_sample(mode, geom, geom_fine, shape, cfg, rng, group_params)
        if sample is None:
            return None, f"{mode}:{reason}"
        X_group.append(sample)
        y_group.append(label)
        pe_group.append(pe)
        ph_group.append(ph)
        w_group.append(w0)
    return (X_group, y_group, pe_group, ph_group, w_group), "ok"


# =============================================================================
# 9. ESCRITURA HDF5
# =============================================================================

TEMPORAL_FLOAT = [
    # Compatibles con V3.1 (la CNN los lee igual):
    "apparent_magnitude", "observed_magnitude",
    "apparent_magnitude_obs2", "observed_magnitude_obs2",
    "snr", "snr_obs2", "sigma_mag", "sigma_mag_obs2",
    "pointing_error_norm_deg",
    # [V4] nuevos, por estación:
    "noiseless_magnitude_raw", "noiseless_magnitude_raw_obs2",
    "extinction", "extinction_obs2",
    "distance_m", "distance_obs2_m",
    "altitude_deg", "altitude_obs2_deg",
]

SCALAR_FLOAT = [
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
    "euler_omega0_norm_deg_s",                                   # [V4]
]


def _create_incremental_h5(path, cfg, base_time_tt):
    n_groups = int(cfg.n_muestras_por_clase)
    n_samples = 4 * n_groups
    nt = int(cfg.ventana_simulacion)
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as f:
        f.attrs["version_simulador"] = VERSION_SIMULADOR
        f.attrs["complete"] = False
        f.attrs["accepted_groups"] = 0
        f.attrs["rejected_groups"] = 0
        f.attrs["base_time_tt"] = float(base_time_tt)
        f.attrs["rng_state_json"] = ""
        f.attrs["rejection_counts_json"] = "{}"            # [V4]
        f.attrs["geometry_attempts_total"] = 0             # [V4]
        config_text = json.dumps(asdict(cfg), indent=2)
        f.attrs["config_json"] = config_text

        f.create_dataset("accepted_groups", data=np.asarray(0, dtype=np.int32))
        f.create_dataset("rejected_groups", data=np.asarray(0, dtype=np.int32))
        f.create_dataset("config_json", data=np.bytes_(config_text))

        def temporal(name, shape):
            chunks = (1,) + shape[1:]
            f.create_dataset(name, shape=shape, dtype=np.float32, chunks=chunks,
                             compression="gzip", compression_opts=4)

        temporal("X", (n_samples, nt, 4))
        temporal("pointing_error_rotvec_rad", (n_samples, nt, 3))
        for name in TEMPORAL_FLOAT:
            temporal(name, (n_samples, nt))
        f.create_dataset("sunlit", shape=(n_samples, nt), dtype=np.bool_,
                         chunks=(1, nt), compression="gzip", compression_opts=4)

        for name in SCALAR_FLOAT:
            f.create_dataset(name, shape=(n_samples,), dtype=np.float32)
        f.create_dataset("euler_omega0_rad_s", shape=(n_samples, 3), dtype=np.float32)

        f.create_dataset("y", shape=(n_samples,), dtype=np.int8)
        f.create_dataset("grupo", shape=(n_samples,), dtype=np.int32)
        f.create_dataset("shininess", shape=(n_samples,), dtype=np.int16)
        f.create_dataset("pointing_error_applies", shape=(n_samples,), dtype=np.bool_)
        f.create_dataset("satelite", shape=(n_samples,), dtype="S96")
        f.create_dataset("forma", shape=(n_samples,), dtype="S32")
        f.create_dataset("split", shape=(n_samples,), dtype="S5")
        # [V4] tiempo y TLE de cada grupo
        f.create_dataset("t_start_tt_jd", shape=(n_samples,), dtype=np.float64)
        f.create_dataset("t_ref_tt_jd", shape=(n_samples,), dtype=np.float64)
        f.create_dataset("t_start_utc", shape=(n_samples,), dtype="S20")
        f.create_dataset("tle_index", shape=(n_samples,), dtype=np.int16)
        f.create_dataset("satnum", shape=(n_samples,), dtype=np.int32)
        f.create_dataset("geometry_attempts", shape=(n_samples,), dtype=np.int32)

        f.create_dataset("modos", data=np.asarray(MODOS, dtype="S32"))
        f.create_dataset("nombres_legibles",
                         data=np.asarray([NOMBRES_LEGIBLES[m] for m in MODOS], dtype="S64"))
        f.create_dataset("channel_names", data=np.asarray(
            ["delta_mag_obs1", "cos_phi_obs1", "delta_mag_obs2", "cos_phi_obs2"], dtype="S32"))
        f.flush()


def _write_accepted_group(f, group_id, result, geom, shape, group_params, n_attempts):
    X_group, y_group, pe_group, ph_group, w_group = result
    rows = slice(4 * group_id, 4 * group_id + 4)

    y_arr = np.asarray(y_group, dtype=np.int8)
    pe_arr = np.asarray(pe_group, dtype=np.float32)
    w_arr = np.asarray(w_group, dtype=np.float32)

    f["X"][rows] = np.asarray(X_group, dtype=np.float32)
    f["y"][rows] = y_arr
    f["grupo"][rows] = group_id
    f["pointing_error_rotvec_rad"][rows] = pe_arr
    f["pointing_error_norm_deg"][rows] = np.rad2deg(np.linalg.norm(pe_arr, axis=2))
    f["pointing_error_applies"][rows] = y_arr != 0
    f["euler_omega0_rad_s"][rows] = w_arr
    f["euler_omega0_norm_deg_s"][rows] = np.rad2deg(np.linalg.norm(w_arr, axis=1))

    f["satelite"][rows] = str(geom["satellite_name"]).encode("utf-8")[:96]
    f["forma"][rows] = str(shape.name).encode("utf-8")[:32]
    f["Lx"][rows], f["Ly"][rows], f["Lz"][rows] = shape.Lx, shape.Ly, shape.Lz
    f["rho_diff"][rows] = group_params["rho_diff"]
    f["rho_spec"][rows] = group_params["rho_spec"]
    f["shininess"][rows] = group_params["shininess"]
    f["t_start_tt_jd"][rows] = geom["t_start_tt"]
    f["t_ref_tt_jd"][rows] = geom["t_ref_tt"]
    f["t_start_utc"][rows] = geom["t_start_utc"].encode()
    f["tle_index"][rows] = geom["tle_index"]
    f["satnum"][rows] = geom["satnum"]
    f["geometry_attempts"][rows] = n_attempts

    g1, g2 = geom["observer_1"], geom["observer_2"]
    baseline = geom["baseline_angle_deg"]
    common = {
        "alt_min_deg": np.min(g1["alt_deg"]), "alt_max_deg": np.max(g1["alt_deg"]),
        "dist_min_m": np.min(g1["dist_obs_m"]), "dist_max_m": np.max(g1["dist_obs_m"]),
        "cos_phi_min": np.min(g1["cos_phi"]), "cos_phi_max": np.max(g1["cos_phi"]),
        "alt_min_obs2_deg": np.min(g2["alt_deg"]), "alt_max_obs2_deg": np.max(g2["alt_deg"]),
        "dist_min_obs2_m": np.min(g2["dist_obs_m"]), "dist_max_obs2_m": np.max(g2["dist_obs_m"]),
        "cos_phi_min_obs2": np.min(g2["cos_phi"]), "cos_phi_max_obs2": np.max(g2["cos_phi"]),
        "baseline_angle_min_deg": np.min(baseline),
        "baseline_angle_mean_deg": np.mean(baseline),
        "baseline_angle_max_deg": np.max(baseline),
    }
    for name, value in common.items():
        f[name][rows] = np.float32(value)

    # [V4] series geométricas por estación (iguales en las 4 filas del grupo)
    for name, arr in (("extinction", g1["extinction"]), ("extinction_obs2", g2["extinction"]),
                      ("distance_m", g1["dist_obs_m"]), ("distance_obs2_m", g2["dist_obs_m"]),
                      ("altitude_deg", g1["alt_deg"]), ("altitude_obs2_deg", g2["alt_deg"])):
        f[name][rows] = np.broadcast_to(np.asarray(arr, dtype=np.float32), (4, len(arr)))
    f["sunlit"][rows] = np.broadcast_to(geom["sunlit"], (4, len(geom["sunlit"])))

    for k, ph in enumerate(ph_group):
        row = 4 * group_id + k
        p1, p2 = ph["observer_1"], ph["observer_2"]
        for suffix, p in (("", p1), ("_obs2", p2)):
            f["noiseless_magnitude_raw" + suffix][row] = p["noiseless_magnitude_raw"]
            f["apparent_magnitude" + suffix][row] = p["apparent_magnitude"]
            f["observed_magnitude" + suffix][row] = p["observed_magnitude"]
            f["snr" + suffix][row] = p["snr"]
            f["sigma_mag" + suffix][row] = p["sigma_mag"]
            f["snr_min" + suffix][row] = p["snr_min"]
            f["apparent_mag_min" + suffix][row] = p["apparent_mag_min"]
            f["apparent_mag_mean" + suffix][row] = p["apparent_mag_mean"]
            f["apparent_mag_max" + suffix][row] = p["apparent_mag_max"]
        f["snr_mean"][row] = p1["snr_mean"]
        f["snr_max"][row] = p1["snr_max"]
        f["fraction_snr_valid"][row] = p1["fraction_snr_valid"]


def _assign_group_splits(f, n_groups, seed):
    """70/15/15 por grupos con semilla separada (igual que V3.1)."""
    split_rng = np.random.default_rng(seed)
    all_groups = np.arange(n_groups, dtype=np.int32)
    split_rng.shuffle(all_groups)
    n_train, n_val = int(0.70 * n_groups), int(0.15 * n_groups)
    group_split = np.full(n_groups, b"test", dtype="S5")
    group_split[all_groups[:n_train]] = b"train"
    group_split[all_groups[n_train:n_train + n_val]] = b"val"
    f["split"][:] = np.repeat(group_split, 4)


def _save_state(f, rng, rejections, accepted, rejected, attempts_total):
    f.attrs["accepted_groups"] = accepted
    f.attrs["rejected_groups"] = rejected
    f["accepted_groups"][()] = accepted
    f["rejected_groups"][()] = rejected
    f.attrs["rng_state_json"] = json.dumps(rng.bit_generator.state)
    f.attrs["rejection_counts_json"] = json.dumps(rejections, sort_keys=True)
    f.attrs["geometry_attempts_total"] = attempts_total


# =============================================================================
# 10. BUCLE PRINCIPAL
# =============================================================================

def generate_dataset_incremental(cfg, ts_now_override=None):
    """Genera el dataset escribiendo cada grupo aceptado en HDF5 (reanudable)."""
    final_path = Path(cfg.archivo_salida).expanduser().resolve()
    incomplete_path = final_path.with_name(final_path.stem + ".incomplete.h5")
    if final_path.exists():
        raise FileExistsError(f"Ya existe el archivo final: {final_path}")

    ts, eph, cubesats, observer_1, observer_2 = load_resources(cfg)

    if incomplete_path.exists():
        with h5py.File(incomplete_path, "r") as f:
            if bool(f.attrs.get("complete", False)):
                raise RuntimeError("El archivo incompleto figura como completo.")
            accepted = int(f.attrs["accepted_groups"])
            rejected = int(f.attrs["rejected_groups"])
            base_time_tt = float(f.attrs["base_time_tt"])
            rng_state_json = f.attrs["rng_state_json"]
            rejections = json.loads(f.attrs["rejection_counts_json"])
            attempts_total = int(f.attrs["geometry_attempts_total"])
            stored = json.loads(f.attrs["config_json"])
        # [V4] Se exige que TODA la configuración coincida, no solo dos campos.
        current = asdict(cfg)
        diffs = [k for k in current if k != "debug" and stored.get(k) != current[k]]
        if diffs:
            raise RuntimeError(f"La configuración no coincide con el archivo incompleto: {diffs}")
        if not rng_state_json:
            raise RuntimeError("El archivo incompleto no contiene estado RNG válido.")
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(rng_state_json)
        print(f"Reanudando: {accepted} grupos aceptados y {rejected} rechazados.")
    else:
        rng = np.random.default_rng(cfg.seed)
        if cfg.modo_epoca == "fija":
            # [V4] época de referencia fija (por defecto 2026-01-01 00:00 UTC)
            y, mo, rest = cfg.epoca_referencia_utc.split("-")
            d, hms = rest.split("T")
            hh, mm, ss = (float(x) for x in hms.split(":"))
            base_time_tt = float(ts.utc(int(y), int(mo), int(d), hh, mm, ss).tt)
        else:
            base_time_tt = float(ts_now_override if ts_now_override is not None else ts.now().tt)
        accepted = rejected = attempts_total = 0
        rejections = {}
        _create_incremental_h5(incomplete_path, cfg, base_time_tt)
        with h5py.File(incomplete_path, "r+") as f:
            f.attrs["rng_state_json"] = json.dumps(rng.bit_generator.state)

    t_start_wall = time.time()
    with h5py.File(incomplete_path, "r+") as f:
        while accepted < cfg.n_muestras_por_clase:
            if accepted + rejected >= cfg.max_grupos_intentados:
                raise RuntimeError("Se alcanzó el máximo de grupos intentados.")

            geom, n_attempts = find_valid_geometry(cfg, ts, eph, cubesats, observer_1,
                                                   observer_2, rng, base_time_tt, rejections)
            attempts_total += n_attempts
            if geom is None:
                rejected += 1
                _save_state(f, rng, rejections, accepted, rejected, attempts_total)
                continue

            shape = rng.choice(FORMAS_CUBESAT)
            group_params = {
                "rho_diff": rng.choice([0.10, 0.25, 0.40]),
                "rho_spec": rng.choice([0.20, 0.50, 0.80]),
                "shininess": rng.choice([20, 80, 200]),
            }
            result, reason = generate_paired_group(geom, shape, cfg, rng, group_params)

            if result is None:
                rejected += 1
                key = "grupo_" + reason                       # [V4]
                rejections[key] = rejections.get(key, 0) + 1
                _save_state(f, rng, rejections, accepted, rejected, attempts_total)
                if rejected % 100 == 0:
                    f.flush()
                continue

            _write_accepted_group(f, accepted, result, geom, shape, group_params, n_attempts)
            accepted += 1
            _save_state(f, rng, rejections, accepted, rejected, attempts_total)
            f.flush()

            if accepted % 10 == 0 or accepted == cfg.n_muestras_por_clase:
                el = time.time() - t_start_wall
                print(f"Progreso: {accepted}/{cfg.n_muestras_por_clase} aceptados | "
                      f"{rejected} grupos rechazados | {attempts_total} intentos de geometría | "
                      f"{el / 60:.1f} min", flush=True)

        _assign_group_splits(f, accepted, cfg.seed)
        f.attrs["complete"] = True
        _save_state(f, rng, rejections, accepted, rejected, attempts_total)
        f.flush()

    incomplete_path.rename(final_path)

    print("\n" + "=" * 72)
    print("DATASET GENERADO CON EXITO")
    print(f"Archivo: {final_path}")
    print(f"Grupos aceptados: {accepted} | grupos rechazados: {rejected} | "
          f"intentos de geometría: {attempts_total}")
    print("Motivos de rechazo:")
    for k, v in sorted(rejections.items(), key=lambda kv: -kv[1]):
        print(f"  {k:45s} {v}")
    print("=" * 72)


def build_config_from_args(argv=None):
    p = argparse.ArgumentParser(description="Simulador de curvas de luz de CubeSats V4")
    p.add_argument("--preset", choices=sorted(PRESETS), default="base")
    p.add_argument("--n-grupos", type=int, required=True)
    p.add_argument("--salida", required=True, help="ruta del HDF5 final")
    p.add_argument("--seed", type=int, default=12345,
                   help="semilla del dataset; el trozo k usa seed + k")
    p.add_argument("--trozo", type=int, default=-1,
                   help="índice del trozo (0, 1, 2...) en ejecuciones paralelas")
    p.add_argument("--ventana", type=int, default=300, help="segundos (300 o 600)")
    p.add_argument("--debug", action="store_true")
    a = p.parse_args(argv)
    seed_trozo = a.seed + max(a.trozo, 0)
    cfg = SimConfig(n_muestras_por_clase=a.n_grupos, archivo_salida=a.salida,
                    seed=seed_trozo, seed_dataset=a.seed, trozo=a.trozo,
                    ventana_simulacion=a.ventana, debug=a.debug,
                    nombre_preset=a.preset)
    return replace(cfg, **PRESETS[a.preset])


if __name__ == "__main__":
    generate_dataset_incremental(build_config_from_args())
