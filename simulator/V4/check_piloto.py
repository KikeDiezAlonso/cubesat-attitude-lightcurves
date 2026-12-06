import sys, h5py, numpy as np, json
from collections import Counter
for p in sys.argv[1:]:
    f = h5py.File(p, "r"); cfg = json.loads(f.attrs["config_json"])
    y = f["y"][:]; X = f["X"][:]
    print(f"== {p.split('/')[-1]}  preset={cfg['nombre_preset']} grupos={f.attrs['accepted_groups']} complete={f.attrs['complete']}")
    print("  NaN en X:", int(np.isnan(X).sum()), "| y por clase:", np.bincount(y))
    meses = Counter(s.decode()[5:7] for s in f["t_start_utc"][::4]); print("  meses:", dict(sorted(meses.items())))
    hh = Counter(int(s.decode()[11:13]) for s in f["t_start_utc"][::4]); print("  horas UTC:", dict(sorted(hh.items())))
    print("  TLE distintos:", len(set(f["tle_index"][::4])), "| satnum distintos:", len(set(f["satnum"][::4])))
    w = f["euler_omega0_norm_deg_s"][y == 0]; print(f"  |w0| Euler (deg/s): min {w.min():.2f} med {np.median(w):.2f} max {w.max():.2f}")
    pe = f["pointing_error_norm_deg"][y != 0]; print(f"  apuntado RMS (deg): {np.sqrt(np.nanmean(pe**2)):.3f}, max {np.nanmax(pe):.3f}")
    for c in range(4):
        print(f"  clase {c}: std(dm obs1) med {np.median(X[y==c,:,0].std(1)):.3f} | mag med {np.median(f['apparent_magnitude'][y==c]):.2f} | SNR min med {np.median(f['snr_min'][y==c]):.1f}")
    print("  alt min obs1 (deg) med", round(float(np.median(f['alt_min_deg'][::4])),1), "| dist min km med", round(float(np.median(f['dist_min_m'][::4]))/1e3))
    print("  split:", Counter(f["split"][::4]))
