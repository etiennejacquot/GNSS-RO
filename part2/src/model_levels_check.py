"""Part 2 steps 1-2: verify and inspect the ERA5 model-level files (T12), then the independent geopotential check.

T15: ERA5's own pressure-level geopotential vs this project's hydrostatic integration of the model-level
t, q from the surface geopotential, evaluated at the 37 pressures with Phi linear in ln p inside each model layer. Valid where the
pressure level is above ground (p < ps of both files), all 5810 points, both hours.
Pass: per level |mean dh| <= 1 m and RMS <= 2 m; overall max |dh| <= 10 m. If it fails: stop and report, no tuning.
Diagnostic only: model-level T interpolated to the 37 pressures (linear in ln p, the ECMWF page's custom-pressure-level
method) under pairings (i) and (iii) vs ERA5 pressure-level T.

Outputs: results/model_levels_check.json, results/plane_l137_geopotential_check.csv, results/plane_l137_temperature_diag.csv
Usage (from part2/): ../.venv/bin/python -I src/model_levels_check.py > results/plane_l137_inputs_check_stdout.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collocate as C  # noqa: E402
import era5_refractivity as er  # noqa: E402
import era5_model_levels as ML  # noqa: E402

RES = Path("results")
MEAN_TOL_M, RMS_TOL_M, MAX_TOL_M = 1.0, 2.0, 10.0       # T15 (pre-registered)


def stats(x):
    x = x[np.isfinite(x)]
    return {"n": int(x.size), "mean": float(x.mean()), "rms": float(np.sqrt(np.mean(x ** 2))),
            "max_abs": float(np.abs(x).max()), "min": float(x.min()), "max": float(x.max())}


def inputs_check(ds_ml, inv, ds_plev):
    man = ML.verify_manifest()
    tab = ML.l137_table()
    ab = inv["ab"]
    da = np.abs(ab["a_Pa"] - tab["a_Pa"])
    db = np.abs(ab["b"] - tab["b"])
    ps_ml = np.exp(ds_ml.lnsp.values) / 100.0
    sp_plev = ds_plev.sp.values / 100.0
    info = {
        "manifest": man,
        "grib": inv["hours"],
        "levels": [int(ds_ml.level.values[0]), int(ds_ml.level.values[-1]), int(ds_ml.level.size)],
        "grid_points": int(ds_ml.latitude.size * ds_ml.longitude.size),
        "lat_range": [float(ds_ml.latitude.min()), float(ds_ml.latitude.max())],
        "lon_range": [float(ds_ml.longitude.min()), float(ds_ml.longitude.max())],
        "grid_identical_to_plev": bool(np.array_equal(ds_ml.latitude.values, ds_plev.latitude.values)
                                     and np.array_equal(ds_ml.longitude.values, ds_plev.longitude.values)),
        "valid_times": [str(t) for t in ds_ml.valid_time.values],
        "valid_times_found_in_plev": bool(np.array_equal(ds_ml.valid_time.values, ds_plev.valid_time.values)),
        "pv_vs_l137_csv": {"max_abs_da_Pa": float(da.max()), "max_abs_db": float(db.max()),
                           "a_printed_precision_Pa": 5e-7, "b_printed_precision": 5e-7},
        "T_range_K": [float(ds_ml.t.min()), float(ds_ml.t.max())],
        "q_range": [float(ds_ml.q.min()), float(ds_ml.q.max())],
        "n_q_negative": int((ds_ml.q.values < 0).sum()),
        "exp_lnsp_minus_plev_sp_hPa": stats((ps_ml - sp_plev).ravel()),
        "z_sfc_minus_M1_zs_m2s2": stats((ds_ml.z_sfc.values - ds_plev.zs.values).ravel()),
    }
    return info


def geopotential_check(ds_ml, ab, ds_plev):
    plev = ds_plev.pressure_level.values.astype(float)
    ps = np.exp(ds_ml.lnsp.values) / 100.0
    rows, all_dh = [], []
    worst = (0.0, None)
    dh_full = np.full((ds_ml.valid_time.size, plev.size) + ps.shape[1:], np.nan)
    for it in range(ds_ml.valid_time.size):
        T = ds_ml.t.values[it].astype(float)
        q = ds_ml.q.values[it].astype(float)
        ph = ML.half_level_pressure(ab["a_Pa"], ab["b"], ps[it])
        phi_half, _ = ML.geopotential_levels(T, q, ph, ds_ml.z_sfc.values[it].astype(float))
        phi_p = ML.geopotential_at_pressure(plev, T, q, ph, phi_half)
        above = (plev[:, None, None] < ps[it][None]) & (plev[:, None, None] < ds_plev.sp.values[it][None] / 100.0)
        dh = (phi_p - ds_plev.z.values[it].astype(float)) / er.G0           # geopotential metres
        dh_full[it] = np.where(above, dh, np.nan)
    for n, p in enumerate(plev):
        x = dh_full[:, n]
        s = stats(x.ravel())
        k = np.nanargmax(np.abs(x))
        it, i, j = np.unravel_index(k, x.shape)
        rows.append({"p_hPa": p, "n_points": s["n"], "mean_dh_m": s["mean"], "rms_dh_m": s["rms"],
                     "max_abs_dh_m": s["max_abs"], "lat_at_max": float(ds_ml.latitude[i]),
                     "lon_at_max": float(ds_ml.longitude[j]), "hour_at_max": str(ds_ml.valid_time.values[it])[:13],
                     "h_era5_mean_km": float(np.nanmean(np.where(np.isfinite(x), ds_plev.z.values[:, n], np.nan)) / er.G0 / 1e3),
                     "pass_mean": abs(s["mean"]) <= MEAN_TOL_M, "pass_rms": s["rms"] <= RMS_TOL_M})
    df = pd.DataFrame(rows)
    gmax = float(df.max_abs_dh_m.max())
    verdict = {"criterion": f"per level |mean| <= {MEAN_TOL_M} m and RMS <= {RMS_TOL_M} m; overall max <= {MAX_TOL_M} m",
               "all_levels_mean_ok": bool(df.pass_mean.all()), "all_levels_rms_ok": bool(df.pass_rms.all()),
               "overall_max_abs_dh_m": gmax, "max_ok": gmax <= MAX_TOL_M,
               "overall": stats(dh_full.ravel())}
    verdict["PASS"] = verdict["all_levels_mean_ok"] and verdict["all_levels_rms_ok"] and verdict["max_ok"]
    return df, verdict


def temperature_diag(ds_ml, ab, ds_plev):
    """Diagnostic: model-level T to the 37 pressures, linear in ln p between full-level nodes, per pairing."""
    plev = ds_plev.pressure_level.values.astype(float)
    ps = np.exp(ds_ml.lnsp.values) / 100.0
    rows = []
    for pairing in ("iii", "i"):
        d = np.full((ds_ml.valid_time.size, plev.size) + ps.shape[1:], np.nan)
        for it in range(ds_ml.valid_time.size):
            ph = ML.half_level_pressure(ab["a_Pa"], ab["b"], ps[it])
            pf = ML.full_level_pressure(ph, pairing)                       # [137, lat, lon], increasing downward
            lpf = np.log(pf)
            T = ds_ml.t.values[it].astype(float)
            for n, p in enumerate(plev):
                lp = np.log(p)
                i = (lpf <= lp).sum(0) - 1                                  # node above (index), -1: above level 1
                ok = (i >= 0) & (i <= ML.NLEV - 2) & (p < ps[it]) & (p < ds_plev.sp.values[it] / 100.0)
                ii = np.clip(i, 0, ML.NLEV - 2)
                l0 = np.take_along_axis(lpf, ii[None], 0)[0]
                l1 = np.take_along_axis(lpf, (ii + 1)[None], 0)[0]
                t0 = np.take_along_axis(T, ii[None], 0)[0]
                t1 = np.take_along_axis(T, (ii + 1)[None], 0)[0]
                Ti = t0 + (t1 - t0) * (lp - l0) / (l1 - l0)
                d[it, n] = np.where(ok, Ti - ds_plev.t.values[it, n], np.nan)
        for n, p in enumerate(plev):
            s = stats(d[:, n].ravel())
            rows.append({"pairing": pairing, "p_hPa": p, "n_points": s["n"], "mean_dT_K": s["mean"],
                         "rms_dT_K": s["rms"], "max_abs_dT_K": s["max_abs"]})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    ds_ml, inv = ML.load_model_levels()
    ds_plev_all = C.load_era5(Path("data/raw/era5_plev"))
    ds_plev = ML.plev_at_model_level_hours(ds_plev_all, ds_ml)
    info = inputs_check(ds_ml, inv, ds_plev)
    info["plev_hours_available"] = [str(t) for t in ds_plev_all.valid_time.values]
    print("T12 inputs:\n" + json.dumps(info, indent=1))
    gc, verdict = geopotential_check(ds_ml, inv["ab"], ds_plev)
    info["T15_geopotential_check"] = verdict
    (RES / "model_levels_check.json").write_text(json.dumps(info, indent=1) + "\n")
    gc.to_csv(RES / "plane_l137_geopotential_check.csv", index=False, float_format="%.6g")
    print("\nT15 geopotential check (model-level integration minus ERA5 pressure-level z, geopotential metres):\n"
          + gc.round(4).to_string(index=False))
    print("\nT15 verdict:", json.dumps(verdict, indent=1))
    td = temperature_diag(ds_ml, inv["ab"], ds_plev)
    td.to_csv(RES / "plane_l137_temperature_diag.csv", index=False, float_format="%.6g")
    print("\nDiagnostic: model-level T (linear in ln p) minus ERA5 pressure-level T [K]:\n"
          + td.pivot(index="p_hPa", columns="pairing", values=["mean_dT_K", "rms_dT_K"]).round(4).to_string())
    if not verdict["PASS"]:
        print("\nT15 FAILED: stop and report (pre-registered; no tuning).")
        sys.exit(1)


if __name__ == "__main__":
    main()
