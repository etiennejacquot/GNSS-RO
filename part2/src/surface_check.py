"""Part 2 gate: surface fields of the model-level
files vs the single-level files, along the occultation plane.

  dps = exp(lnsp) - sp [hPa]; dzs = (z_level1 - zs)/g0 [geopotential m]
Both differences are bicubically interpolated to the plane columns (|s| <= 1250 km) and linearly in time to
the event mid-time, i.e. exactly where the 2D field uses them.
Pass: |dps| <= 2 hPa and |dzs| <= 50 m within |s| <= 200 km. If it fails: stop and report.
Also: where the domain-wide maxima are.

Output: results/surface_check.csv
Usage (from part2/): ../.venv/bin/python -I src/surface_check.py > results/plane_l137_surface_gate_stdout.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import atmosphere2d as A  # noqa: E402
import collocate as C  # noqa: E402
import era5_model_levels as ML  # noqa: E402
import era5_refractivity as er  # noqa: E402
import era5_compare as M  # noqa: E402
import plane as P  # noqa: E402

PS_TOL_HPA, ZS_TOL_M, S_GATE_KM = 2.0, 50.0, 200.0


def main():
    pd.set_option("display.width", 200)
    ds_ml, _ = ML.load_model_levels()
    ds_plev = ML.plev_at_model_level_hours(C.load_era5(Path("data/raw/era5_plev")), ds_ml)
    dps = np.exp(ds_ml.lnsp.values) / 100.0 - ds_plev.sp.values / 100.0          # [time, lat, lon] hPa
    dzs = (ds_ml.z_sfc.values - ds_plev.zs.values) / er.G0                       # geopotential m
    hs = ds_plev.zs.values / er.G0

    rows = []
    la, lo = ds_ml.latitude.values, ds_ml.longitude.values
    for name, d in (("dps_hPa", dps), ("dzs_m", dzs)):
        it, i, j = np.unravel_index(np.argmax(np.abs(d)), d.shape)
        rows.append({"region": "domain (grid points, both hours)", "quantity": name, "n": d.size,
                     "mean": d.mean(), "rms": np.sqrt(np.mean(d ** 2)), "max_abs": np.abs(d).max(),
                     "lat_at_max": la[i], "lon_at_max": lo[j], "terrain_m_at_max": hs[it, i, j],
                     "hour_at_max": str(ds_ml.valid_time.values[it])[:13]})

    g = P.load_geometry(M.STAMP)
    _, meta = M.load_obs()
    t_s = float(M.gps_to_era5_seconds(meta["t_mid_gps"], ds_ml))
    s = np.arange(-A.S_MAX_KM, A.S_MAX_KM + 0.5 * A.DS_KM, A.DS_KM)
    lat, lon = P.column_positions(g, s)
    tg = (ds_ml.valid_time.values - ds_ml.valid_time.values[0]).astype("timedelta64[s]").astype(float)
    tt = np.full(s.size, t_s)
    on = {k: C.in_time(C.horizontal(v, la, lo, lat, lon, "bicubic"), tg, tt, "linear")
          for k, v in (("dps_hPa", dps), ("dzs_m", dzs), ("terrain_m", hs))}
    for region, m in (("plane |s|<=1250 km", np.abs(s) <= A.S_MAX_KM), ("plane |s|<=200 km", np.abs(s) <= S_GATE_KM)):
        for name in ("dps_hPa", "dzs_m"):
            d = on[name][m]
            k = int(np.argmax(np.abs(d)))
            rows.append({"region": region, "quantity": name, "n": int(m.sum()), "mean": d.mean(),
                         "rms": np.sqrt(np.mean(d ** 2)), "max_abs": np.abs(d).max(), "s_at_max_km": s[m][k],
                         "lat_at_max": lat[m][k], "lon_at_max": lon[m][k], "terrain_m_at_max": on["terrain_m"][m][k],
                         "terrain_max_m_in_region": on["terrain_m"][m].max()})
    df = pd.DataFrame(rows)
    gate = df[df.region == "plane |s|<=200 km"].set_index("quantity").max_abs
    ok = bool(gate["dps_hPa"] <= PS_TOL_HPA and gate["dzs_m"] <= ZS_TOL_M)
    df["gate_pass"] = ok
    df.to_csv(Path("results") / "surface_check.csv", index=False, float_format="%.6g")
    print(f"Mid-time t_s = {t_s:.1f} s after {ds_ml.valid_time.values[0]}")
    print(df.round(4).to_string(index=False))
    print(f"\nGate (|dps| <= {PS_TOL_HPA} hPa and |dzs| <= {ZS_TOL_M} m within |s| <= {S_GATE_KM} km): "
          f"{'PASS' if ok else 'FAIL'} (max |dps| {gate['dps_hPa']:.3f} hPa, max |dzs| {gate['dzs_m']:.2f} m)")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
