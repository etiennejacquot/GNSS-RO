"""Inspect downloaded COSMIC-2 atmPrf NetCDF files.

Read-only: raw files are opened with xarray and never modified.

What is checked:
  * dimensions, variables, dtypes, units, long_names, fill values and valid_range;
  * NaN / fill counts, duplicates, monotonicity and sampling step of the height coordinates;
  * physically implausible values (alpha <= 0, N <= 0, very large alpha or N);
  * whether the stored ``Bend_ang`` behaves like an observational or a statistically optimized profile.

Optimization diagnostic (rule fixed before running it on the data):
  CDAAC's optimized bending angle equals the unscaled climatological first guess above 65 km
  (Sokolovskiy 2021, step 26). That first guess is smooth and strictly positive. In 65-80 km we fit
  alpha(h) = A exp(-h/H) to *all* samples (negative ones included, so the fit is not biased by
  excluding them) and compare the residual RMS with the file's ``stdv`` attribute (CDAAC's RMS of
  Bend_ang minus climatology over 60-80 km).
    observational : any alpha <= 0, or residual RMS >= 0.3 * stdv
    optimized-like: no alpha <= 0 and residual RMS < 1e-2 * median(model)
    indeterminate : anything else
  The lag-1 autocorrelation of the residual is reported for information only. It was planned as
  a smoothness criterion but does not discriminate: the 20 m output grid oversamples a profile that
  was already filtered, so noise is correlated from one sample to the next (lag-1 ~ 1).

Usage: ../.venv/bin/python -I src/inspect_data.py data/raw/cosmic2_nrt_2024_001
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import OptimizeWarning, curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import load_inventory  # noqa: E402

PROFILE_VARS = ["Impact_height", "MSL_alt", "Bend_ang", "Bend_ang1", "Bend_ang2", "Bend_ang_stdv",
                "Bend_ang_conf", "Ref", "Ref_L1", "Lat", "Lon", "Azim", "Pres", "Temp"]
OPT_BAND = (65.0, 80.0)
REF_BAND = (40.0, 55.0)


def open_profile(path: str | Path) -> xr.Dataset:
    """Open an atmPrf file. The files have no .nc extension, so the engine is set explicitly.

    xarray's CF decoding replaces _FillValue (-999) with NaN. It does NOT apply ``valid_range``;
    out-of-range values are counted separately in :func:`variable_table`.
    """
    return xr.open_dataset(path, engine="netcdf4", mask_and_scale=True)


def _hrange(h: np.ndarray, ok: np.ndarray) -> tuple[float, float]:
    return (float(h[ok].min()), float(h[ok].max())) if ok.any() else (np.nan, np.nan)


def variable_table(ds: xr.Dataset) -> pd.DataFrame:
    """One row per profile variable: dtype, units, valid count, out-of-range count, value and height range."""
    h = ds["Impact_height"].values.astype(float)
    rows = []
    for v in PROFILE_VARS:
        if v not in ds.variables:
            rows.append({"variable": v, "present": False})
            continue
        da = ds[v]
        x = da.values.astype(float)
        ok = np.isfinite(x)
        vr = da.attrs.get("valid_range")
        n_out = int(((x[ok] < vr[0]) | (x[ok] > vr[1])).sum()) if vr is not None else 0
        hlo, hhi = _hrange(h, ok & np.isfinite(h))
        rows.append({
            "variable": v, "present": True, "dtype": str(da.encoding.get("dtype", da.dtype)),
            "units": da.attrs.get("units", ""), "long_name": da.attrs.get("long_name", "").strip(),
            "fill": da.encoding.get("_FillValue"), "valid_range": None if vr is None else list(map(float, vr)),
            "n": x.size, "n_valid": int(ok.sum()), "n_outside_valid_range": n_out,
            "min": float(np.nanmin(x)) if ok.any() else np.nan, "max": float(np.nanmax(x)) if ok.any() else np.nan,
            "impact_h_min_km": hlo, "impact_h_max_km": hhi,
        })
    return pd.DataFrame(rows)


def _monotonic(x: np.ndarray) -> str:
    d = np.diff(x[np.isfinite(x)])
    if (d < 0).all():
        return "strictly decreasing"
    if (d > 0).all():
        return "strictly increasing"
    return f"NOT monotonic ({int((d >= 0).sum())} non-decreasing, {int((d <= 0).sum())} non-increasing steps)"


def check_profile(ds: xr.Dataset) -> dict:
    """Scalar data-quality checks for one profile."""
    h = ds["Impact_height"].values.astype(float)
    z = ds["MSL_alt"].values.astype(float)
    a = ds["Bend_ang"].values.astype(float)
    N = ds["Ref"].values.astype(float)
    fh, fz = np.isfinite(h), np.isfinite(z)
    dh = np.diff(h[fh])
    oka, okN = np.isfinite(a), np.isfinite(N)
    both = oka & okN & fh & fz
    # Impact_height - MSL_alt should equal (n-1) r ~ N*1e-6 * r if both share one reference radius.
    r = float(ds.attrs["rfict"]) + z
    gap_pred = N * 1e-6 * r
    gap_obs = h - z
    return {
        "fileStamp": ds.attrs["fileStamp"],
        "n_samples": int(h.size),
        "dims": dict(ds.sizes),
        "Impact_height_order": _monotonic(h),
        "MSL_alt_order": _monotonic(z),
        "Impact_height_step_km_median": float(np.median(dh)),
        "Impact_height_step_km_min": float(dh.min()), "Impact_height_step_km_max": float(dh.max()),
        "dup_Impact_height": int(fh.sum() - np.unique(h[fh]).size),
        "dup_MSL_alt": int(fz.sum() - np.unique(z[fz]).size),
        "NaN_Impact_height": int((~fh).sum()), "NaN_MSL_alt": int((~fz).sum()),
        "Bend_ang_valid": int(oka.sum()), "Ref_valid": int(okN.sum()),
        "Bend_ang_nonpositive": int((a[oka] <= 0).sum()),
        "Bend_ang_nonpositive_min_h_km": float(h[oka & (a <= 0)].min()) if (oka & (a <= 0)).any() else np.nan,
        "Bend_ang_max_rad": float(np.nanmax(a)), "Bend_ang_gt_0.1rad": int((a[oka] > 0.1).sum()),
        "Ref_nonpositive": int((N[okN] <= 0).sum()), "Ref_max_N": float(np.nanmax(N)),
        "Ref_gt_500": int((N[okN] > 500).sum()),
        "Ref_gaps_inside_range": int((~okN[np.argmax(okN):len(okN) - np.argmax(okN[::-1])]).sum()) if okN.any() else 0,
        "overlap_Bend_Ref_impact_h_km": _hrange(h, both),
        "lat_drift_deg": float(np.nanmax(ds["Lat"]) - np.nanmin(ds["Lat"])),
        "lon_drift_deg": float(np.nanmax(ds["Lon"]) - np.nanmin(ds["Lon"])),
        "gap_minus_(n-1)r_max_abs_m": float(np.nanmax(np.abs(gap_obs - gap_pred)[okN]) * 1e3),
        "gap_at_bottom_km": float(gap_obs[okN][-1]) if okN.any() else np.nan,
    }


def _expo(h, logA, H):
    return np.exp(logA - h / H)


def optimization_diagnostic(ds: xr.Dataset, band=OPT_BAND, ref_band=REF_BAND) -> dict:
    """Is the stored Bend_ang the observational L3 or the climatology-optimized profile? (rule: module docstring)"""
    h = ds["Impact_height"].values.astype(float)
    a = ds["Bend_ang"].values.astype(float)
    stdv_attr = float(ds.attrs.get("stdv", np.nan))
    out = {"fileStamp": ds.attrs.get("fileStamp", "?"), "stdv_attr_rad": stdv_attr,
           "smean_attr_rad": float(ds.attrs.get("smean", np.nan))}
    for tag, (lo, hi) in (("hi", band), ("ref", ref_band)):
        m = (h >= lo) & (h <= hi) & np.isfinite(a)
        hm, am = h[m], a[m]
        # Initial guess from the positive samples; then least squares on ALL samples.
        pos = am > 0
        p0 = np.polyfit(hm[pos], np.log(am[pos]), 1) if pos.sum() > 2 else (-1 / 7.0, np.log(1e-6))
        # Where noise dominates (often above 65 km) the fit degenerates (|H| -> huge, i.e. a constant) and
        # SciPy warns that the covariance is undefined. The residual RMS is still the quantity we need.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(_expo, hm, am, p0=(p0[1], -1.0 / p0[0]), maxfev=20000)
        res = am - _expo(hm, *popt)
        out.update({
            f"{tag}_band_km": (lo, hi), f"{tag}_n": int(m.sum()),
            f"{tag}_nonpositive": int((am <= 0).sum()),
            f"{tag}_alpha_median_rad": float(np.median(am)),
            f"{tag}_fit_H_km": float(popt[1]),
            f"{tag}_resid_rms_rad": float(res.std()),
            f"{tag}_resid_rms_over_stdv_attr": float(res.std() / stdv_attr),
            f"{tag}_resid_rms_over_model_median": float(res.std() / np.median(_expo(hm, *popt))),
            f"{tag}_resid_lag1_autocorr": float(np.corrcoef(res[:-1], res[1:])[0, 1]),
        })
    if out["hi_nonpositive"] > 0 or out["hi_resid_rms_over_stdv_attr"] >= 0.3:
        verdict = "observational"
    elif out["hi_resid_rms_over_model_median"] < 1e-2:
        verdict = "optimized-like"
    else:
        verdict = "indeterminate"
    out["verdict"] = verdict
    return out


def main(rawdir: str) -> None:
    rawdir = Path(rawdir)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)
    files = sorted(rawdir.glob("atmPrf_*_nc"))
    rows = []
    for p in files:
        with open_profile(p) as ds:
            c = check_profile(ds)
            c.update({k: v for k, v in optimization_diagnostic(ds).items() if k != "fileStamp"})
            c["bad"] = str(ds.attrs["bad"]).strip()
            rows.append(c)
    allc = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    allc.to_csv("results/inspection_checks.csv", index=False)

    print(f"=== All {len(allc)} profiles (results/inspection_checks.csv) ===")
    for col in ("Impact_height_order", "MSL_alt_order", "verdict"):
        print(f"{col}: {allc[col].value_counts().to_dict()}")
    print("Impact_height step (km): median of medians", allc["Impact_height_step_km_median"].median(),
          "| min", allc["Impact_height_step_km_min"].min(), "| max", allc["Impact_height_step_km_max"].max())
    for col in ("dup_Impact_height", "dup_MSL_alt", "NaN_Impact_height", "NaN_MSL_alt", "Ref_nonpositive",
                "Ref_gt_500", "Bend_ang_gt_0.1rad", "Ref_gaps_inside_range"):
        print(f"{col}: total {int(allc[col].sum())} (profiles affected: {int((allc[col] > 0).sum())})")
    print("profiles with Bend_ang <= 0:", int((allc["Bend_ang_nonpositive"] > 0).sum()),
          "| lowest impact height with Bend_ang <= 0 (km):", allc["Bend_ang_nonpositive_min_h_km"].min())
    print("max |(Impact_height - MSL_alt) - (n-1) r| over all profiles (m):", round(allc["gap_minus_(n-1)r_max_abs_m"].max(), 3))
    print("hi-band resid RMS / stdv attr: median", round(allc["hi_resid_rms_over_stdv_attr"].median(), 3),
          "range", round(allc["hi_resid_rms_over_stdv_attr"].min(), 3), "-", round(allc["hi_resid_rms_over_stdv_attr"].max(), 3))
    print("verdict by QC flag:", allc.groupby("bad")["verdict"].value_counts().to_dict())

    sel = load_inventory()
    lines = ["# Inspection of the 5 selected profiles (generated by src/inspect_data.py)\n"]
    print("\n=== Selected profiles ===")
    for f in sel["file"]:
        with open_profile(rawdir / f) as ds:
            vt = variable_table(ds)
            c = check_profile(ds)
            od = optimization_diagnostic(ds)
        lines += [f"## {c['fileStamp']}\n", "```", vt.to_string(index=False), "```\n", "```"]
        lines += [f"{k}: {v}" for k, v in c.items()] + [""] + [f"{k}: {v}" for k, v in od.items()] + ["```\n"]
        print(f"\n--- {c['fileStamp']}  dims={c['dims']}")
        print(vt[["variable", "dtype", "units", "n_valid", "n_outside_valid_range", "min", "max",
                  "impact_h_min_km", "impact_h_max_km"]].to_string(index=False))
        print({k: c[k] for k in ("Impact_height_order", "MSL_alt_order", "Impact_height_step_km_median",
                                 "Bend_ang_nonpositive", "overlap_Bend_Ref_impact_h_km", "lat_drift_deg",
                                 "lon_drift_deg", "gap_minus_(n-1)r_max_abs_m", "gap_at_bottom_km")})
        print({k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in od.items()
               if k.startswith(("hi_", "ref_", "stdv", "verdict"))})
    Path("results/inspection_selected.md").write_text("\n".join(lines))
    print("\nwrote results/inspection_checks.csv, results/inspection_selected.md")


if __name__ == "__main__":
    main(sys.argv[1])
