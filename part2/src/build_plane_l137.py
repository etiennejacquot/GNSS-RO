"""Part 2: the 2D field N(s, z) on ERA5 model levels and its metrics, side by side with the
37-pressure-level field of (kept as the resolution-sensitivity case).

Method identical to; only the
level source changes: L137 full levels with pairing (iii), all 137 levels, background above level 1, stored grid
0-82 km. Sensitivities: pairing (i) and truncation at level 14.
The 37PL values are read from the stored results (never rewritten here).

Inputs: data/raw/era5_model_levels (GRIB), data/raw/era5_plev (t2m, d2m; 37PL results), part1 G11 files.
Outputs: data/processed/plane_G11_L137.nc (not committed) and results/plane_l137_*.csv listed in main.
Usage (from part2/): ../.venv/bin/python -I src/build_plane_l137.py > results/plane_l137_build_stdout.txt
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import atmosphere2d as A  # noqa: E402
import era5_model_levels as ML  # noqa: E402
import era5_compare as M  # noqa: E402
import build_plane as B  # noqa: E402
import plane as P  # noqa: E402
from part1.src.forward_model import forward_alpha  # noqa: E402

RES, PROC = B.RES, B.PROC
Z_GRID_TOP_ML_KM = 82.0      # level 1 (0.01 hPa) is at ~80 km
Z_ML = np.round(np.arange(0.0, Z_GRID_TOP_ML_KM + 0.5 * A.DZ_KM, A.DZ_KM), 10)
SRC_PL, SRC_ML = "37PL", "L137"


def side_by_side(name, df_ml):
    pl = pd.read_csv(RES / f"plane_{name}.csv")
    return pd.concat([pl.assign(source=SRC_PL), df_ml.assign(source=SRC_ML)], ignore_index=True)


def build(F, ds_ml, g, t_s):
    return A.build_plane(ds_ml, F, g, t_s, z=Z_ML)


def checked_alpha(model, ha, R):
    """forward_alpha with a guard: Part 1's forward_alpha has no check that the tangent point lies above
    the profile grid, and TabulatedN's below-grid continuation could otherwise return a bending angle for a ray whose
    tangent point is underground. Raises instead."""
    for h in np.atleast_1d(ha):
        z0 = A.tangent_height(model, h, R)
        if z0 < model.z_bot:
            raise ValueError(f"tangent point {z0:.3f} km below the profile grid at impact height {h} km")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # quad round-off warnings at 1e-12 (measured accuracy: plane_l137_quadrature)
        return forward_alpha(model, ha, R=R)


def sensitivity(base, other, label):
    """N(other)/N(base) - 1 per band over the plane, and bending at s = 0 (background-table impact heights)."""
    z = base.z.values
    r = 100.0 * (other.N.values / base.N.values - 1.0)
    rows = []
    for lo, hi in B.BANDS + [(45, 60), (60, 80)]:
        m = (z >= lo) & (z < hi)
        x = r[:, m]
        rows.append({"case": label, "band_km": f"{lo}-{hi}", "mean_dN_pct": np.nanmean(x),
                     "max_abs_dN_pct": np.nanmax(np.abs(x))})
    j0 = int(np.argmin(np.abs(base.s.values)))
    R = base.attrs["R_ref_km"]
    a0 = checked_alpha(A.column_model(base, j0), B.HA_BG, R)
    a1 = checked_alpha(A.column_model(other, j0), B.HA_BG, R)
    bend = pd.DataFrame({"case": label, "impact_height_km": B.HA_BG, "alpha_base_rad": a0,
                         "rel_alpha_pct": 100.0 * (a1 / a0 - 1.0)})
    return pd.DataFrame(rows), bend


def surface_layer_superrefraction(pl, G):
    """Super-refractive cells by height above the LOCAL surface: 0-0.05 km and 0.05-1 km, for the whole plane, |s| <= sigma
    and the s = 0 column. dN/dz is the centred difference of A.gradients: where the cell below the first
    field cell is terrain (NaN) the first cell's gradient is NaN, so the surface layer of land columns is under-counted
    (n_land_columns reports how many columns have z_surface > 0.02 km)."""
    s, z, R = pl.s.values, pl.z.values, pl.attrs["R_ref_km"]
    g = G["dN_dz"]
    crit = A.critical_gradient(pl.N.values, z[None, :], R)
    agl = z[None, :] - pl.z_surface.values[:, None]
    sig = A.path_sigma(R)
    rows = []
    for region, ms in (("plane", np.abs(s) <= A.S_MAX_KM), ("|s|<=sigma", np.abs(s) <= sig), ("s=0", s == 0.0)):
        for lo, hi in ((0.0, 0.05), (0.05, 1.0)):
            m = ms[:, None] & (agl >= lo) & (agl < hi) & np.isfinite(g)
            bad = m & (g < crit)
            rows.append({"region": region, "height_above_surface_km": f"{lo}-{hi}", "n_cells": int(m.sum()),
                         "n_below_critical": int(bad.sum()), "frac_below_critical": float(bad.sum() / m.sum()),
                         "min_dNdz": float(g[m].min()), "n_columns_with_any": int(bad.any(axis=1).sum()),
                         "n_columns": int(ms.sum()), "n_land_columns": int((ms & (pl.z_surface.values > 0.02)).sum())})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    g = P.load_geometry(B.STAMP)
    ds_ml, F, ds_plev, inv = ML.load_all("iii")
    _, meta = M.load_obs()
    t_s = float(M.gps_to_era5_seconds(meta["t_mid_gps"], ds_ml))
    pl = build(F, ds_ml, g, t_s)
    print(f"L137 plane: {pl.s.size} columns x {pl.z.size} heights (0-{Z_GRID_TOP_ML_KM} km); t_s = {t_s:.1f} s after "
          f"{ds_ml.valid_time.values[0]}; {pl.attrs['level_source']}; ERA5 top {float(pl.z_top_era5.min()):.2f}-"
          f"{float(pl.z_top_era5.max()):.2f} km")
    enc = {v: {"zlib": True, "complevel": 4} for v in pl.data_vars}
    pl.to_netcdf(PROC / "plane_G11_L137.nc", encoding=enc)

    fv = side_by_side("field_validation", B.field_validation(pl))
    fv.to_csv(RES / "plane_l137_field_validation.csv", index=False, float_format="%.6g")
    print("\nField validation (T11 quantities):\n" + fv.set_index("source").T.to_string())

    G = A.gradients(pl)
    prof, band = B.gradient_tables(pl, G)
    side_by_side("gradient_profile", prof).to_csv(RES / "plane_l137_gradient_profile.csv", index=False, float_format="%.6g")
    band = side_by_side("gradient_by_band", band)
    band.to_csv(RES / "plane_l137_gradient_by_band.csv", index=False, float_format="%.6g")
    cols = ["band_km", "source", "grad_rel_rms_sigma_pct_per_100km", "grad_rel_max_abs_sigma_pct_per_100km",
            "isoN_slope_rms_sigma_m_per_km", "range_400_pct_max", "sym_minus_s0_pct_mean", "anti_rms_pct_mean"]
    print("\nGradient metrics by band:\n" + band[cols].sort_values(["band_km", "source"], kind="stable")
          .round(4).to_string(index=False))

    dec = side_by_side("decomposition_by_band", B.decomposition_table(pl, G))
    dec.to_csv(RES / "plane_l137_decomposition_by_band.csv", index=False, float_format="%.6g")
    cols = ["derivative", "band_km", "source", "rms_total", "rms_dry_p_plus_Tdry", "rms_wet_Twet_plus_e",
            "frac_var_wet", "closure_rms_rel"]
    print("\nDecomposition (|s| <= 400 km):\n" + dec[cols].sort_values(["derivative", "band_km", "source"],
                                                                      kind="stable").round(4).to_string(index=False))

    sr = side_by_side("superrefraction_plane", B.superrefraction_table(pl, G))
    sr.to_csv(RES / "plane_l137_superrefraction_plane.csv", index=False, float_format="%.6g")
    cols = ["band_km", "source", "n_cells", "n_below_critical", "frac_below_critical", "min_dNdz", "s_at_min_km",
            "z_at_min_km", "frac_below_100", "s_range_below_critical_km", "z_range_below_critical_km"]
    print("\nSuper-refraction on the plane (dN/dz < -1e6 n / r):\n"
          + sr[cols].sort_values(["band_km", "source"], kind="stable").to_string(index=False))

    sl = surface_layer_superrefraction(pl, G)
    sl.to_csv(RES / "plane_l137_superrefraction_surface_layer.csv", index=False, float_format="%.6g")
    print("\nSuper-refraction, 0-0.05 km vs 0.05-1 km above the local surface (L137):\n"
          + sl.to_string(index=False))

    j0 = int(np.argmin(np.abs(pl.s.values)))
    checked_alpha(A.column_model(pl, j0), B.HA_BG[:1], pl.attrs["R_ref_km"])   # guard before the table functions
    bg = B.background_table(pl)
    bg37 = pd.read_csv(RES / "plane_background.csv")
    bg["alpha_37PL_rad"] = bg37.alpha_base_rad.values
    bg["rel_alpha_L137_vs_37PL_pct"] = 100.0 * (bg.alpha_base_rad / bg.alpha_37PL_rad - 1.0)
    bg.to_csv(RES / "plane_l137_background.csv", index=False, float_format="%.6g")
    print(f"\nBackground and bending, s = 0 column (L137; T_top = {bg.attrs['T_top_s0']:.2f} K at "
          f"{float(pl.z_top_era5[np.argmin(np.abs(pl.s.values))]):.2f} km):\n" + bg.to_string(index=False))

    qc = B.quadrature_crosscheck(pl)
    qc.to_csv(RES / "plane_l137_quadrature_crosscheck.csv", index=False, float_format="%.10g")
    print("\nQuadrature cross-check, s = 0 column:\n" + qc.to_string(index=False))

    cov = B.coverage_table(pl, g)
    cov.to_csv(RES / "plane_l137_coverage.csv", index=False, float_format="%.6g")
    k = cov.s_at_era5_top_km.idxmax()
    print(f"Coverage: max |s| at the ERA5 top ({cov.z_end_km[0]:.2f} km) = {cov.s_at_era5_top_km[k]:.1f} km "
          f"(impact height {cov.impact_height_km[k]:.1f} km); limit {cov.limit_km[0]:.0f} km")

    sens, bend = [], []
    for label, pairing, kmin in (("pairing (i) arithmetic mean", "i", 1), ("truncated at level 14", "iii", 14)):
        F2 = ML.derived_fields_ml(ds_ml, inv["ab"], ds_plev, pairing, kmin)
        a, b = sensitivity(pl, build(F2, ds_ml, g, t_s), label)
        sens.append(a)
        bend.append(b)
    sens, bend = pd.concat(sens, ignore_index=True), pd.concat(bend, ignore_index=True)
    sens.to_csv(RES / "plane_l137_sensitivity_N.csv", index=False, float_format="%.6g")
    bend.to_csv(RES / "plane_l137_sensitivity_bending.csv", index=False, float_format="%.6g")
    print("\nSensitivities, N relative to the L137 baseline over the plane:\n" + sens.round(5).to_string(index=False))
    print("\nSensitivities, bending at s = 0:\n"
          + bend.pivot(index="impact_height_km", columns="case", values="rel_alpha_pct").round(5).to_string())


if __name__ == "__main__":
    main()
