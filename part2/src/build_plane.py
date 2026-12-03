"""Part 2: build and validate the 2D atmosphere for the pre-registered event G11.

Inputs (never modified): part1/data/raw atmPrf + bfrPrf of G11; data/raw/era5_plev/*.nc.
Outputs:
  data/processed/plane_G11.nc 2D field (bicubic baseline; not committed, regenerated here)
  results/plane_geometry.json plane, radial coordinate, BUFR orientation check, box distances
  results/plane_track_drift.csv tangent-point drift relative to the fixed plane (limitation of 2D)
  results/plane_ellipsoid_departure.csv ellipsoid surface vs the osculating sphere along the plane
  results/plane_gradient_profile.csv gradient metrics per height (0.5 km)
  results/plane_gradient_by_band.csv gradient metrics per band
  results/plane_decomposition_by_band.csv p, T (dry/wet), e contributions to dN/ds and dN/dz
  results/plane_superrefraction_plane.csv cells with dN/dz below the critical gradient, by band
  results/plane_background.csv model-top convergence and background sensitivities (bending, s = 0 column)
  results/plane_coverage.csv spherical ray paths: |s| at the ERA5 top vs the box
  results/plane_quadrature_crosscheck.csv accuracy of forward_alpha on the real s = 0 column
  results/plane_synthetic_t5.csv T5 measured values (synthetic 3D atmosphere)
  results/plane_field_validation.csv T11 values on the plane
Usage (from part2/): ../.venv/bin/python -I src/build_plane.py > results/plane_build_stdout.txt
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import atmosphere2d as A  # noqa: E402
import collocate as C  # noqa: E402
import era5_download as dl  # noqa: E402
import era5_compare as M  # noqa: E402
import plane as P  # noqa: E402
import synthetic2d as S  # noqa: E402
from part1.src.forward_model import forward_alpha  # noqa: E402

RES = Path("results")
PROC = Path("data/processed")
ERA5_DIR = Path("data/raw/era5_plev")
STAMP = M.STAMP
BANDS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 45)]
Z_PROFILE = np.round(np.arange(0.5, 45.01, 0.5), 10)
S_NEAR = 400.0          # km, "near" region for decomposition and ranges
HA_BG = np.array([3.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0])


def r6(x):
    return float(np.round(x, 6))


# ------------------------------------------------------------------------------------- geometry
def geometry_outputs(g):
    b = P.read_bufr_geometry(STAMP)
    chk = P.straight_line_check(g, b)
    box = P.in_box_distance(g, dl.AREA)
    t = g["track"]
    own = [min(P.in_box_distance(g, dl.AREA, t["lat"][i], t["lon"][i], t["azim"][i]).values())
           for i in np.where(t["z"] <= 48.0)[0][::10]]
    info = {"stamp": STAMP, "lat0": g["lat0"], "lon0": g["lon0"], "azim_deg": g["azim"], "rfict_km": g["rfict"],
            "rgeoid_km": g["rgeoid"], "R_ref_km": g["R_ref"], "curv_km": g["curv"].tolist(),
            "curv_check_m": r6(P.curv_check_m(g)), "occpt_offset_s": g["occpt_offset"],
            "bufr_bearing_deg": b["bearing"], "bufr_bearing_minus_azim_deg": r6(b["bearing"] - g["azim"]),
            "bufr_time_increment_s": b["time_increment_s"], "bufr_rcurv_minus_rfict_m": r6((b["rcurv_km"] - g["rfict"]) * 1e3),
            "bufr_geoid_minus_rgeoid_m": r6((b["geoid_km"] - g["rgeoid"]) * 1e3),
            **{f"straightline_{k}": r6(v) for k, v in chk.items()},
            "box_distance_along_azim_km": box["forward"], "box_distance_against_azim_km": box["backward"],
            "box_distance_min_own_plane_track_z_le_48_km": float(min(own))}
    (RES / "plane_geometry.json").write_text(json.dumps(info, indent=1) + "\n")
    print("Geometry:", json.dumps(info, indent=1))

    d = P.track_in_plane_coordinates(g)
    o = np.argsort(d["z"])
    zz = np.arange(0.0, 60.01, 1.0)
    drift = pd.DataFrame({"z_km": zz, **{k: np.interp(zz, d["z"][o], d[k][o]) for k in ("s_along", "cross", "dazim")}})
    drift = drift.rename(columns={"s_along": "s_along_km", "cross": "cross_plane_km", "dazim": "Azim_minus_azim_deg"})
    drift.round(4).to_csv(RES / "plane_track_drift.csv", index=False)
    print("\nTangent-point drift relative to the fixed plane (every 5 km):")
    print(drift.iloc[::5].round(2).to_string(index=False))

    s = np.array([0, 100, 200, 400, 600, 800, 900, 1000, 1250], float)
    ell = pd.DataFrame({"s_abs_km": s, "dep_along_azim_m": P.ellipsoid_departure_m(g, s),
                        "dep_against_azim_m": P.ellipsoid_departure_m(g, -s)})
    ell.round(3).to_csv(RES / "plane_ellipsoid_departure.csv", index=False)
    print("\nEllipsoid surface radius from curv minus rfict (m) along the plane:")
    print(ell.round(2).to_string(index=False))


# ------------------------------------------------------------------------------------- metrics
def zi(pl, z):
    return np.round(np.asarray(z) / A.DZ_KM).astype(int)


def gradient_tables(pl, G):
    s, z = pl.s.values, pl.z.values
    N = pl.N.values
    R = pl.attrs["R_ref_km"]
    sig = A.path_sigma(R)
    j0 = int(np.argmin(np.abs(s)))
    g_rel = 1e4 * G["dN_ds"] / N                        # % per 100 km
    slope = -1e3 * G["dN_ds"] / G["dN_dz"]             # m per km (slope of constant-N surfaces)
    near_sig, near400 = np.abs(s) <= sig, np.abs(s) <= S_NEAR
    w = np.exp(-0.5 * (s / sig) ** 2) * (np.abs(s) <= 3 * sig)
    rows = []
    for zk, k in zip(Z_PROFILE, zi(pl, Z_PROFILE)):
        col = N[:, k]
        N0 = col[j0]
        Nsym, Nanti = 0.5 * (col + col[::-1]), 0.5 * (col - col[::-1])   # s grid symmetric about 0
        ok = np.isfinite(col) & np.isfinite(col[::-1]) & (w > 0)
        rel = 100.0 * (col / N0 - 1.0)
        rows.append({"z_km": zk, "N_s0": N0, "grad_rel_s0_pct_per_100km": g_rel[j0, k],
                     "grad_rel_rms_sigma_pct_per_100km": np.sqrt(np.nanmean(g_rel[near_sig, k] ** 2)),
                     "isoN_slope_s0_m_per_km": slope[j0, k],
                     "isoN_slope_rms_sigma_m_per_km": np.sqrt(np.nanmean(slope[near_sig, k] ** 2)),
                     "range_400_pct": np.nanmax(rel[near400]) - np.nanmin(rel[near400]),
                     "std_400_pct": np.nanstd(rel[near400]),
                     "range_plane_pct": np.nanmax(rel) - np.nanmin(rel),
                     "sym_path_weighted_minus_s0_pct": 100.0 * np.sum(w[ok] * (Nsym[ok] - N0)) / np.sum(w[ok]) / N0,
                     "anti_path_weighted_rms_pct": 100.0 * np.sqrt(np.sum(w[ok] * Nanti[ok] ** 2) / np.sum(w[ok])) / N0,
                     "dNdz_s0_N_per_km": G["dN_dz"][j0, k], "dNdz_min_plane_N_per_km": np.nanmin(G["dN_dz"][:, k]),
                     "critical_dNdz_s0": A.critical_gradient(N0, zk, R)})
    prof = pd.DataFrame(rows)
    brow = []
    for lo, hi in BANDS:
        m = (z >= lo) & (z < hi)
        brow.append({"band_km": f"{lo}-{hi}",
                     "grad_rel_rms_sigma_pct_per_100km": np.sqrt(np.nanmean(g_rel[np.ix_(near_sig, m)] ** 2)),
                     "grad_rel_max_abs_sigma_pct_per_100km": np.nanmax(np.abs(g_rel[np.ix_(near_sig, m)])),
                     "grad_rel_rms_400_pct_per_100km": np.sqrt(np.nanmean(g_rel[np.ix_(near400, m)] ** 2)),
                     "isoN_slope_rms_sigma_m_per_km": np.sqrt(np.nanmean(slope[np.ix_(near_sig, m)] ** 2)),
                     "isoN_slope_median_abs_sigma_m_per_km": np.nanmedian(np.abs(slope[np.ix_(near_sig, m)])),
                     "range_400_pct_max": prof[(prof.z_km >= lo) & (prof.z_km < hi)].range_400_pct.max(),
                     "sym_minus_s0_pct_mean": prof[(prof.z_km >= lo) & (prof.z_km < hi)].sym_path_weighted_minus_s0_pct.mean(),
                     "sym_minus_s0_pct_maxabs": prof[(prof.z_km >= lo) & (prof.z_km < hi)].sym_path_weighted_minus_s0_pct.abs().max(),
                     "anti_rms_pct_mean": prof[(prof.z_km >= lo) & (prof.z_km < hi)].anti_path_weighted_rms_pct.mean()})
    return prof, pd.DataFrame(brow)


def decomposition_table(pl, G):
    s, z = pl.s.values, pl.z.values
    p, T, e, N = pl.p.values, pl.T.values, pl.e.values, pl.N.values
    near = np.abs(s) <= S_NEAR
    rows = []
    for direction in ("s", "z"):
        t = A.decompose(p, T, e, G[f"dp_d{direction}"], G[f"dT_d{direction}"], G[f"de_d{direction}"])
        t.update(A.split_T_term(p, T, e, G[f"dT_d{direction}"]))
        tot = G[f"dN_d{direction}"]
        scale = 100.0 if direction == "s" else 1.0      # N-units per 100 km (horizontal) / per km (vertical)
        for lo, hi in BANDS:
            m = np.ix_(near, (z >= lo) & (z < hi))
            ok = np.isfinite(tot[m])
            vals = {k: v[m][ok] * scale for k, v in t.items()}
            dry, wet = vals["p"] + vals["T_dry"], vals["T_wet"] + vals["e"]
            tt = tot[m][ok] * scale
            rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
            rows.append({"derivative": f"dN/d{direction}", "units": "N/100km" if direction == "s" else "N/km",
                         "band_km": f"{lo}-{hi}", "rms_total": rms(tt), "rms_p": rms(vals["p"]), "rms_T": rms(vals["T"]),
                         "rms_T_dry": rms(vals["T_dry"]), "rms_T_wet": rms(vals["T_wet"]), "rms_e": rms(vals["e"]),
                         "rms_dry_p_plus_Tdry": rms(dry), "rms_wet_Twet_plus_e": rms(wet),
                         "corr_p_T": float(np.corrcoef(vals["p"], vals["T"])[0, 1]),
                         "frac_var_dry": float(np.var(dry) / np.var(tt)), "frac_var_wet": float(np.var(wet) / np.var(tt)),
                         "closure_rms_rel": rms(tt - vals["p"] - vals["T"] - vals["e"]) / rms(tt)})
    return pd.DataFrame(rows)


def superrefraction_table(pl, G):
    z, R = pl.z.values, pl.attrs["R_ref_km"]
    crit = A.critical_gradient(pl.N.values, z[None, :], R)
    g = G["dN_dz"]
    rows = []
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 45)]:
        m = (z >= lo) & (z < hi)
        gg, cc = g[:, m], crit[:, m]
        ok = np.isfinite(gg)
        k = np.nanargmin(np.where(ok, gg, np.inf))
        jj, kk = np.unravel_index(k, gg.shape)
        rows.append({"band_km": f"{lo}-{hi}", "n_cells": int(ok.sum()), "n_below_critical": int((gg[ok] < cc[ok]).sum()),
                     "frac_below_critical": float((gg[ok] < cc[ok]).mean()), "min_dNdz": float(gg[jj, kk]),
                     "s_at_min_km": float(pl.s.values[jj]), "z_at_min_km": float(z[m][kk]),
                     "frac_below_100": float((gg[ok] < -100.0).mean())})
    # within the ray footprint |s| <= sigma, 0-5 km, and the s = 0 column on the 20 m grid
    s = pl.s.values
    sig = A.path_sigma(R)
    m = (np.abs(s)[:, None] <= sig) & (z[None, :] < 5.0) & np.isfinite(g)
    bad = m & (g < crit)
    S_, Z_ = np.broadcast_to(s[:, None], g.shape), np.broadcast_to(z[None, :], g.shape)
    rows.append({"band_km": "0-5, |s|<=sigma", "n_cells": int(m.sum()), "n_below_critical": int(bad.sum()),
                 "frac_below_critical": float(bad.sum() / m.sum()), "min_dNdz": float(g[m].min()),
                 "s_at_min_km": float(S_[m][np.argmin(g[m])]), "z_at_min_km": float(Z_[m][np.argmin(g[m])]),
                 "frac_below_100": float((g[m] < -100.0).mean()),
                 "s_range_below_critical_km": f"{S_[bad].min():.0f}..{S_[bad].max():.0f}" if bad.any() else "",
                 "z_range_below_critical_km": f"{Z_[bad].min():.2f}..{Z_[bad].max():.2f}" if bad.any() else ""})
    j0 = int(np.argmin(np.abs(s)))
    k = np.isfinite(g[j0]) & (z < 5.0)
    kk = int(np.argmin(np.where(k, g[j0], np.inf)))
    rows.append({"band_km": "0-5, s=0 column", "n_cells": int(k.sum()), "n_below_critical": int((g[j0][k] < crit[j0][k]).sum()),
                 "frac_below_critical": float((g[j0][k] < crit[j0][k]).mean()), "min_dNdz": float(g[j0, kk]),
                 "s_at_min_km": 0.0, "z_at_min_km": float(z[kk]), "frac_below_100": float((g[j0][k] < -100).mean()),
                 "s_range_below_critical_km": "", "z_range_below_critical_km": f"critical there {crit[j0, kk]:.2f}"})
    return pd.DataFrame(rows)


def background_table(pl):
    R = pl.attrs["R_ref_km"]
    j0 = int(np.argmin(np.abs(pl.s.values)))
    shift_mean = float(pl.T_top.mean() - pl.T_top[j0])
    cases = {"base_top120": dict(), "top140": dict(z_cut=140.0), "top100": dict(z_cut=100.0),
             "T_top_plus20K": dict(T_top_shift=20.0), "T_top_minus20K": dict(T_top_shift=-20.0),
             "T_top_plane_mean": dict(T_top_shift=shift_mean)}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        al = {k: forward_alpha(A.column_model(pl, j0, **v), HA_BG, R=R) for k, v in cases.items()}
    df = pd.DataFrame({"impact_height_km": HA_BG, "alpha_base_rad": al["base_top120"]})
    for k in cases:
        if k != "base_top120":
            df[f"rel_{k}_pct"] = 100.0 * (al[k] / al["base_top120"] - 1.0)
    df.attrs["T_top_s0"] = float(pl.T_top[j0])
    df.attrs["T_top_plane_mean_shift_K"] = shift_mean
    df.attrs["n_quad_warnings"] = len(w)
    return df


def quadrature_crosscheck(pl):
    """Accuracy of Part 1's forward_alpha on a real column (its quad reports round-off at the requested 1e-12): the
    same integrand integrated independently on 60 sub-intervals (epsrel 1e-10, limit 1000 each)."""
    from scipy.integrate import quad
    R = pl.attrs["R_ref_km"]
    model = A.column_model(pl, int(np.argmin(np.abs(pl.s.values))))
    ha = np.array([3.0, 5.0, 10.0, 17.0, 30.0, 45.0])

    def alpha_split(h):
        z0 = A.tangent_height(model, h, R)
        l0 = float(model.lnn(z0))
        a = (R + z0) * np.exp(l0)

        def f(u):
            zz = z0 + u * u
            l = float(model.lnn(zz))
            d = u * u * np.exp(l) + (R + z0) * np.exp(l0) * np.expm1(l - l0)
            return 0.0 if d <= 0 else -2 * a * float(model.dlnn_dz(zz)) * 2 * u / np.sqrt(d * ((R + zz) * np.exp(l) + a))
        e = np.sqrt(np.r_[0.0, np.geomspace(1e-4, 60 * model.H, 60)])
        return sum(quad(f, x0, x1, epsabs=0.0, epsrel=1e-10, limit=1000)[0] for x0, x1 in zip(e[:-1], e[1:]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # both integrations warn; their agreement is what is measured here
        a1 = forward_alpha(model, ha, R=R)
        a2 = np.array([alpha_split(h) for h in ha])
    return pd.DataFrame({"impact_height_km": ha, "alpha_forward_alpha": a1, "alpha_split_quad": a2,
                         "rel_diff": a1 / a2 - 1.0})


def coverage_table(pl, g):
    R = pl.attrs["R_ref_km"]
    j0 = int(np.argmin(np.abs(pl.s.values)))
    model = A.column_model(pl, j0)
    z_end = float(pl.z_top_era5.max())
    ha = np.arange(2.6, z_end - 0.05, 0.5)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sa = np.array([R * A.ray_polar_angle(model, h, z_end, R) for h in ha])
    print(f"coverage: {len(w)} quadrature warnings over {ha.size} rays")
    straight = np.sqrt((R + z_end) ** 2 - (R + ha) ** 2)
    box = P.in_box_distance(g, dl.AREA)
    return pd.DataFrame({"impact_height_km": ha, "s_at_era5_top_km": sa, "straight_line_km": straight,
                         "z_end_km": z_end, "box_min_km": min(box.values()), "limit_km": min(box.values()) - 55.0})


def synthetic_t5():
    ds = S.dataset()
    F = C.derived_fields(ds)
    s = np.arange(-1000.0, 1000.1, 25.0)
    z = np.round(np.arange(0.05, 45.0, 0.05), 10)
    pl = A.build_plane(ds, F, S.geometry(), 0.0, s=s, z=z)
    LA, Z = np.meshgrid(pl.lat.values, z, indexing="ij")
    LO = np.meshgrid(pl.lon.values, z, indexing="ij")[0]
    Nx = S.N_exact(LA, LO, Z)
    r = 100.0 * (pl.N.values / Nx - 1.0)
    gb = np.gradient(np.log(pl.N.values), s, axis=0)
    gx = np.gradient(np.log(Nx), s, axis=0)
    rows = []
    for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 30), (30, 45)]:
        m = (z >= lo) & (z < hi)
        rows.append({"band_km": f"{lo}-{hi}", "mean_N_err_pct": r[:, m].mean(), "mean_abs_N_err_pct": np.abs(r[:, m]).mean(),
                     "max_abs_N_err_pct": np.abs(r[:, m]).max(),
                     "grad_rms_err_over_rms_exact": np.sqrt(np.mean((gb[:, m] - gx[:, m]) ** 2)) / np.sqrt(np.mean(gx[:, m] ** 2)),
                     "rms_exact_grad_pct_per_100km": 1e4 * np.sqrt(np.mean(gx[:, m] ** 2))})
    return pd.DataFrame(rows)


def field_validation(pl):
    m = np.isfinite(pl.N.values)
    rh = A.relative_humidity_pct(pl.T.values, pl.q.values, pl.p.values)
    return pd.DataFrame([{"T_min_K": pl.T.values[m].min(), "T_max_K": pl.T.values[m].max(),
                          "q_min": pl.q.values[m].min(), "RH_max_pct": np.nanmax(rh[m]), "N_min": pl.N.values[m].min(),
                          "N_max": pl.N.values[m].max(), "nan_fraction": 1 - m.mean(),
                          "z_surface_max_km": float(pl.z_surface.max()),
                          "z_top_era5_min_km": float(pl.z_top_era5.min()), "z_top_era5_max_km": float(pl.z_top_era5.max())}])


# ----------------------------------------------------------------------------------------- main
def main():
    pd.set_option("display.width", 220)
    RES.mkdir(exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    g = P.load_geometry(STAMP)
    geometry_outputs(g)

    ds = C.load_era5(ERA5_DIR)
    F = C.derived_fields(ds)
    obs, meta = M.load_obs()
    t_s = float(M.gps_to_era5_seconds(meta["t_mid_gps"], ds))
    pl = A.build_plane(ds, F, g, t_s)
    print(f"\nPlane: {pl.s.size} columns (ds = {A.DS_KM} km, |s| <= {A.S_MAX_KM} km) x {pl.z.size} heights "
          f"(dz = {A.DZ_KM} km, 0-{A.Z_GRID_TOP_KM} km); time {t_s:.1f} s after {ds.valid_time.values[0]}; "
          f"horizontal {pl.attrs['hmethod']}")
    enc = {v: {"zlib": True, "complevel": 4} for v in pl.data_vars}
    pl.to_netcdf(PROC / "plane_G11.nc", encoding=enc)

    fv = field_validation(pl)
    fv.to_csv(RES / "plane_field_validation.csv", index=False)
    print("\nField validation on the plane (T11):\n" + fv.T.to_string(header=False))

    G = A.gradients(pl)
    prof, band = gradient_tables(pl, G)
    prof.to_csv(RES / "plane_gradient_profile.csv", index=False, float_format="%.6g")
    band.to_csv(RES / "plane_gradient_by_band.csv", index=False, float_format="%.6g")
    print(f"\nPath footprint sigma = sqrt(R_ref H) = {A.path_sigma(pl.attrs['R_ref_km']):.1f} km (H = {A.H_PATH_KM} km)")
    print("Gradient metrics by band:\n" + band.round(4).to_string(index=False))
    print("Gradient profile (every 2.5 km):\n" + prof.iloc[4::5].round(4).to_string(index=False))

    dec = decomposition_table(pl, G)
    dec.to_csv(RES / "plane_decomposition_by_band.csv", index=False, float_format="%.6g")
    print("\nDecomposition (|s| <= 400 km):\n" + dec.round(4).to_string(index=False))

    sr = superrefraction_table(pl, G)
    sr.to_csv(RES / "plane_superrefraction_plane.csv", index=False, float_format="%.6g")
    print("\nSuper-refraction on the plane (dN/dz < -1e6 n / r):\n" + sr.to_string(index=False))

    bg = background_table(pl)
    bg.to_csv(RES / "plane_background.csv", index=False, float_format="%.6g")
    print(f"\nBackground (s = 0 column, T_top = {bg.attrs['T_top_s0']:.2f} K; plane-mean shift "
          f"{bg.attrs['T_top_plane_mean_shift_K']:+.2f} K; quadrature warnings: {bg.attrs['n_quad_warnings']}):\n"
          + bg.to_string(index=False))

    qc = quadrature_crosscheck(pl)
    qc.to_csv(RES / "plane_quadrature_crosscheck.csv", index=False, float_format="%.10g")
    print("\nQuadrature cross-check, s = 0 column (forward_alpha vs independent split integration):\n"
          + qc.to_string(index=False))

    cov = coverage_table(pl, g)
    cov.to_csv(RES / "plane_coverage.csv", index=False, float_format="%.6g")
    k = cov.s_at_era5_top_km.idxmax()
    print(f"\nCoverage: max |s| at the ERA5 top ({cov.z_end_km[0]:.2f} km) = {cov.s_at_era5_top_km[k]:.1f} km "
          f"(impact height {cov.impact_height_km[k]:.1f} km); box {cov.box_min_km[0]:.0f} km; limit "
          f"{cov.limit_km[0]:.0f} km; straight line at that height {cov.straight_line_km[k]:.1f} km")

    t5 = synthetic_t5()
    t5.to_csv(RES / "plane_synthetic_t5.csv", index=False, float_format="%.6g")
    print("\nT5 synthetic 3D atmosphere (bicubic, hypsometric):\n" + t5.to_string(index=False))


if __name__ == "__main__":
    main()
