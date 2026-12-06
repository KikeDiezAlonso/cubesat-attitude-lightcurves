import sys, time, numpy as np, h5py
import skyfield.timelib as tl
FIX = None
orig_now = tl.Timescale.now
def fixed_now(self):
    return self.tt_jd(2461327.5)   # ~2026-10-13, como el 100k
tl.Timescale.now = fixed_now
import v31, v4
N=6
c3 = v31.SimConfig(n_muestras_por_clase=N, ventana_simulacion=300, archivo_salida="reg_v31.h5", seed=12345, debug=False)
t=time.time(); v31.generate_dataset_incremental(c3); print("V3.1 s/grupo", (time.time()-t)/N)
c4 = v4.SimConfig(n_muestras_por_clase=N, ventana_simulacion=300, archivo_salida="reg_v4.h5", seed=12345, modo_epoca="v31", reepocar_tle=False)
t=time.time(); v4.generate_dataset_incremental(c4); print("V4 s/grupo", (time.time()-t)/N)
a=h5py.File("reg_v31.h5"); b=h5py.File("reg_v4.h5")
for k in ["X","apparent_magnitude","observed_magnitude_obs2","snr","pointing_error_rotvec_rad","rho_diff","shininess","alt_min_deg","baseline_angle_mean_deg"]:
    x,y=a[k][:],b[k][:]; print(k, "max|dif| =", np.nanmax(np.abs(x.astype(float)-y.astype(float))))
print("satelites iguales:", (a["satelite"][:]==b["satelite"][:]).all(), " rechazados", a.attrs["rejected_groups"], b.attrs["rejected_groups"])
print("rechazos V4:", b.attrs["rejection_counts_json"])
