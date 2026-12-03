"""Part 2: ERA5 vs COSMIC-2 (CDAAC Ref) and vs our Part 1 retrieval, for the pre-registered event G11.

Inputs (never modified):
  ../part1/data/raw/cosmic2_nrt_2024_001/atmPrf_<G11>.nc (Ref, MSL_alt, Lat, Lon, Azim, Temp, Pres)
  ../part1/results/cdaac_comparison_<G11>.csv, case 'a' (our Part 1 N, on CDAAC's MSL_alt rows;
                                                                    reproduced by tests/test_part1_reuse.py)
  data/raw/era5_plev/*.nc (src/era5_download.py, MANIFEST.json)
Outputs: results/compare_*.csv and results/era5_compare_stdout.txt (redirect stdout).

Baseline collocation: tangent track (per-sample Lat/Lon), bilinear
horizontal, linear in time to the event mid-time, hypsometric vertical scheme, ROPP latitude-dependent
geopotential -> geometric height, SW53 coefficients. The original baseline (log-linear, constant g0) is at e715f7e
and is kept here as variants S2_loglin and S5_constant_g0.
Differences: dN = N_obs - N_ERA5 (N-units); rel = 100 dN / N_ERA5 (%).

Usage (from part2/): ../.venv/bin/python -I src/era5_compare.py > results/era5_compare_stdout.txt
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collocate as C  # noqa: E402
import era5_refractivity as er  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STAMP = "C2E1.2024.001.00.01.G11"
OBS_FILE = glob.glob(str(ROOT / "part1/data/raw/cosmic2_nrt_2024_001" / f"atmPrf_{STAMP}_*"))[0]
PART1_CSV = ROOT / "part1/results" / f"cdaac_comparison_{STAMP}.csv"
ERA5_DIR = Path("data/raw/era5_plev")
BANDS = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 45)]
Z_MAX = 45.0                     # km; ERA5 1 hPa level is at 47.7-48.4 km in this domain
GPS_EPOCH = np.datetime64("1980-01-06T00:00:00")
GPS_MINUS_UTC_S = 18.0
H_SCALE = 7.0                    # km, nominal refractivity scale height (S7 weighting only)
MAP_HEIGHTS = (2.0, 5.0, 10.0)   # km
PLANE_S = np.arange(-400.0, 400.1, 10.0)   # km along the occultation plane
PLANE_Z = np.arange(1.0, 45.1, 1.0)        # km


# -------------------------------------------------------------------------------------------- inputs
def load_obs():
    d = xr.open_dataset(OBS_FILE)
    t0, t1 = float(d.attrs["start_time"]), float(d.attrs["stop_time"])
    n_all = d.sizes["MSL_alt"]
    ok = np.isfinite(d.Ref.values) & np.isfinite(d.MSL_alt.values)
    idx_all = np.arange(n_all)
    obs = pd.DataFrame({"row": idx_all[ok], "z": d.MSL_alt.values[ok].astype(float),
                        "lat": d.Lat.values[ok].astype(float), "lon": d.Lon.values[ok].astype(float),
                        "azim": d.Azim.values[ok].astype(float), "N_cdaac": d.Ref.values[ok].astype(float),
                        "T_dry_C": d.Temp.values[ok].astype(float), "P_dry_hPa": d.Pres.values[ok].astype(float)})
    if not np.isfinite(obs[["lat", "lon", "azim"]].values).all():
        raise ValueError("non-finite tangent-point coordinates")
    # Rising occultation (irs = -1, Part 1 inventory): the tangent point moves upward with time. Rows are stored
    # top -> bottom. Per-sample time ramp (S3 only): linear in row index from stop (row 0) to start (last row).
    if str(d.attrs.get("irs")) not in ("-1", "-1.0"):
        raise ValueError("expected a rising occultation (irs = -1)")
    t_row = t1 - (t1 - t0) * idx_all / (n_all - 1)
    meta = {"t0_gps": t0, "t1_gps": t1, "t_mid_gps": 0.5 * (t0 + t1), "lat": float(d.attrs["lat"]),
            "lon": float(d.attrs["lon"]), "t_row_gps": t_row[ok]}
    return obs, meta


def load_part1(obs):
    p1 = pd.read_csv(PART1_CSV)
    p1 = p1[p1.case == "a"].sort_values("z_km", ascending=False).reset_index(drop=True)  # file order: top -> bottom
    if len(p1) != len(obs) or not np.allclose(p1.z_km.values, obs.z.values, rtol=0, atol=1e-6):
        raise ValueError("Part 1 CSV rows do not match the Ref-valid rows of the file")
    if not np.allclose(p1.N_cdaac.values, obs.N_cdaac.values, rtol=1e-6):
        raise ValueError("Part 1 CSV N_cdaac does not match the file's Ref")
    return p1.N_ours.values


def gps_to_era5_seconds(t_gps, ds):
    t_utc = GPS_EPOCH + np.asarray(np.round((np.asarray(t_gps) - GPS_MINUS_UTC_S) * 1e6), dtype="int64").astype(
        "timedelta64[us]")
    return (t_utc - ds.valid_time.values[0]).astype("timedelta64[us]").astype(float) / 1e6


# ------------------------------------------------------------------------------------------ variants
def variants(obs, meta, ds):
    t_mid = gps_to_era5_seconds(meta["t_mid_gps"], ds) * np.ones(len(obs))
    t_ramp = gps_to_era5_seconds(meta["t_row_gps"], ds)
    track = (obs.lat.values, obs.lon.values)
    fixed = (np.full(len(obs), meta["lat"]), np.full(len(obs), meta["lon"]))
    base = dict(h="bilinear", t="linear", v="hyps", z="ropp", c="SW53", time=t_mid, pos=track)
    V = {"base": ({}, "baseline", True)}
    V["S1_nearest"] = ({"h": "nearest"}, "S1 horizontal", True)
    V["S1_bicubic"] = ({"h": "bicubic"}, "S1 horizontal", True)
    # S2 log-linear and spline are documented as biased and are no longer in the envelope.
    V["S2_loglin"] = ({"v": "loglin"}, "S2 vertical", False)   # original baseline scheme
    V["S2_spline"] = ({"v": "spline"}, "S2 vertical", False)
    V["S2_linN"] = ({"v": "lin"}, "S2 vertical (error demo)", False)
    V["S3_nearest_hour"] = ({"t": "nearest"}, "S3 time", True)
    V["S3_cubic"] = ({"t": "cubic"}, "S3 time", True)
    V["S3_ramp"] = ({"time": t_ramp}, "S3 time", True)
    V["S3_minus1h"] = ({"time": t_mid - 3600.0}, "S3 time (bound)", False)
    V["S3_plus1h"] = ({"time": t_mid + 3600.0}, "S3 time (bound)", False)
    V["S4_fixed_point"] = ({"pos": fixed}, "S4 location", True)
    V["S5_no_conversion"] = ({"z": "none"}, "S5 height (error demo)", False)
    V["S5_constant_g0"] = ({"z": "spherical"}, "S5 height (convention)", False)   # original baseline
    V["S6_RU02"] = ({"c": "RU02"}, "S6 coefficients (convention)", False)
    return base, V


def run_variants(obs, meta, ds):
    base, V = variants(obs, meta, ds)
    cache, out, info = {}, {}, []
    for name, (chg, group, in_env) in V.items():
        cfg = {**base, **chg}
        if cfg["c"] not in cache:
            cache[cfg["c"]] = C.derived_fields(ds, coeffs=cfg["c"])
        lat, lon = cfg["pos"]
        out[name] = C.collocate(ds, cache[cfg["c"]], lat, lon, obs.z.values, cfg["time"], cfg["h"], cfg["t"],
                                cfg["v"], cfg["z"])
        info.append({"variant": name, "group": group, "in_envelope": in_env})
    return out, pd.DataFrame(info), cache["SW53"]


# -------------------------------------------------------------------------------------------- metrics
def band_metrics(z, N_obs, N_era, label):
    rows = []
    for lo, hi in BANDS:
        m = (z >= lo) & (z < hi if hi < Z_MAX else z <= hi) & np.isfinite(N_obs) & np.isfinite(N_era)
        dN = N_obs[m] - N_era[m]
        rel = 100.0 * dN / N_era[m]
        rows.append({"obs": label, "band_km": f"{lo}-{hi}", "n": int(m.sum()), "mean_dN": dN.mean(),
                     "mean_rel_pct": rel.mean(), "std_rel_pct": rel.std(ddof=1),
                     "rms_rel_pct": np.sqrt((rel ** 2).mean()), "max_abs_rel_pct": np.abs(rel).max()})
    return rows


def sensitivity_table(z, N, info):
    rows = []
    b = N["base"]
    for name in N:
        if name == "base":
            continue
        r = 100.0 * (N[name] / b - 1.0)
        for lo, hi in BANDS:
            m = (z >= lo) & (z < hi if hi < Z_MAX else z <= hi) & np.isfinite(r)
            rows.append({"variant": name, "group": info.set_index("variant").loc[name, "group"],
                         "band_km": f"{lo}-{hi}", "n": int(m.sum()),
                         "mean_rel_pct": r[m].mean(), "max_abs_rel_pct": np.abs(r[m]).max()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- column, maps, plane (S7)
def column_at_reference(ds, F, meta, t_s):
    la, lo = ds.latitude.values, ds.longitude.values
    tg = (ds.valid_time.values - ds.valid_time.values[0]).astype("timedelta64[s]").astype(float)
    pt = (np.array([meta["lat"]]), np.array([meta["lon"]]))
    g = {k: C.in_time(C.horizontal(F[k], la, lo, *pt), tg, np.array([t_s]))[:, 0] for k in ("h", "T", "q", "e", "N")}
    ps = C.in_time(C.horizontal(F["ps"], la, lo, *pt), tg, np.array([t_s]))[0]
    z = C.to_geometric(g["h"], meta["lat"], "ropp")
    return pd.DataFrame({"p_hPa": F["p"], "z_km": z, "T_K": g["T"], "q_kgkg": g["q"], "e_hPa": g["e"],
                         "N": g["N"], "above_ground": F["p"] < ps})


def maps(ds, F, t_s):
    la, lo = ds.latitude.values, ds.longitude.values
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    rows = []
    for zh in MAP_HEIGHTS:
        n = LA.size
        N = C.collocate(ds, F, LA.ravel(), LO.ravel(), np.full(n, zh), np.full(n, t_s))
        rows.append(pd.DataFrame({"z_km": zh, "lat": LA.ravel(), "lon": LO.ravel(), "N": N,
                                  "lsm": ds.lsm.values[0].ravel()}))
    return pd.concat(rows, ignore_index=True)


def plane(ds, F, obs, t_s):
    """ERA5 N(s, z) along the occultation plane through the tangent point at each height (S7)."""
    o = obs.sort_values("z")
    rows = []
    for zh in PLANE_Z:
        lat0, lon0, az0 = (np.interp(zh, o.z.values, o[c].values) for c in ("lat", "lon", "azim"))
        la, lo = C.destination(lat0, lon0, az0, PLANE_S)
        N = C.collocate(ds, F, la, lo, np.full(PLANE_S.size, zh), np.full(PLANE_S.size, t_s))
        rows.append(pd.DataFrame({"z_km": zh, "s_km": PLANE_S, "lat": la, "lon": lo, "N": N}))
    return pd.concat(rows, ignore_index=True)


def plane_metrics(P):
    sig = np.sqrt(er.R_E_KM * H_SCALE)
    rows = []
    for zh, g in P.groupby("z_km"):
        N0 = g.N.values[np.argmin(np.abs(g.s_km.values))]
        rel = 100.0 * (g.N.values / N0 - 1.0)
        w = np.exp(-0.5 * (g.s_km.values / sig) ** 2)
        rows.append({"z_km": zh, "N_tangent": N0, "std_rel_pct": rel.std(), "range_rel_pct": np.ptp(rel),
                     "path_weighted_minus_tangent_pct": np.sum(w * rel) / np.sum(w)})
    return pd.DataFrame(rows), sig


# ------------------------------------------------------------------------------------------------ main
def main():
    pd.set_option("display.width", 200)
    obs, meta = load_obs()
    N_ours = load_part1(obs)
    ds = C.load_era5(ERA5_DIR)
    print(f"event {STAMP}; ERA5 hours {ds.valid_time.values[0]} .. {ds.valid_time.values[-1]}; "
          f"expver {sorted(set(ds.expver.values.tolist()))}")
    t_mid = gps_to_era5_seconds(meta["t_mid_gps"], ds)
    o45 = obs[obs.z <= Z_MAX]
    print(f"event mid-time = ERA5 t0 + {t_mid:.1f} s (UTC = GPS - 18 s); Ref-valid rows: {len(obs)}; "
          f"track at z <= {Z_MAX} km: lat {o45.lat.min():.2f}..{o45.lat.max():.2f}, "
          f"lon {o45.lon.min():.2f}..{o45.lon.max():.2f}")

    N, info, F = run_variants(obs, meta, ds)
    prof = obs.copy()
    prof["N_ours"] = N_ours
    for k, v in N.items():
        prof[f"N_era5_{k}"] = v
    # Collocation envelope: defensible alternatives only, baseline included: S1 nearest/bicubic, S3 nearest
    # hour/cubic/ramp, S4 fixed point. Not in it: biased methods (S2 log-linear, spline, linear N; S5 no conversion),
    # the +-1 h persistence bounds, and conventions (S5, S6).
    # Secondary "env_d04": the superseded envelope, which also contained S2 log-linear and spline.
    def envelope(names):
        E = np.vstack([N[k] for k in names])
        fin = np.isfinite(E).all(0)
        return (np.where(fin, np.min(np.where(fin, E, 0), 0), np.nan),
                np.where(fin, np.max(np.where(fin, E, 0), 0), np.nan))
    names_d07 = list(info[info.in_envelope].variant)
    prof["N_era5_env_min"], prof["N_era5_env_max"] = envelope(names_d07)
    prof["N_era5_env_d04_min"], prof["N_era5_env_d04_max"] = envelope(names_d07 + ["S2_loglin", "S2_spline"])
    prof.to_csv("results/compare_profiles_G11.csv", index=False, float_format="%.6g")
    info.to_csv("results/compare_variants.csv", index=False)

    keep = obs.z.values <= Z_MAX
    print(f"\nbaseline ERA5 defined at {np.isfinite(N['base'][keep]).sum()} of {keep.sum()} rows with z <= {Z_MAX} km; "
          f"lowest compared z = {obs.z.values[keep & np.isfinite(N['base'])].min():.3f} km")

    M = pd.DataFrame(band_metrics(obs.z.values, obs.N_cdaac.values, N["base"], "CDAAC")
                     + band_metrics(obs.z.values, N_ours, N["base"], "Part1"))
    # collocation envelope half-width (in % of baseline) per band: (primary) and (secondary, superseded)
    for col, lo_c, hi_c in (("envelope_halfwidth_mean_pct", "N_era5_env_min", "N_era5_env_max"),
                            ("envelope_d04_halfwidth_mean_pct", "N_era5_env_d04_min", "N_era5_env_d04_max")):
        hw = 50.0 * (prof[hi_c] - prof[lo_c]) / N["base"]
        M[col] = [np.nanmean(hw[(obs.z >= lo) & (obs.z < hi if hi < Z_MAX else obs.z <= hi)])
                  for _ in ("CDAAC", "Part1") for lo, hi in BANDS]
    M.to_csv("results/compare_metrics_by_band.csv", index=False, float_format="%.5g")
    print("\n===== N_obs - N_ERA5 by band (baseline collocation) =====")
    print(M.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    S = sensitivity_table(obs.z.values, N, info)
    S.to_csv("results/compare_sensitivity_by_band.csv", index=False, float_format="%.5g")
    print("\n===== sensitivity: 100 (N_variant / N_baseline - 1), max |.| per band (%) =====")
    piv = S.pivot(index="variant", columns="band_km", values="max_abs_rel_pct")[[f"{a}-{b}" for a, b in BANDS]]
    print(piv.loc[[v for v in info.variant if v != "base"]].to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n----- mean (signed) per band (%) -----")
    piv = S.pivot(index="variant", columns="band_km", values="mean_rel_pct")[[f"{a}-{b}" for a, b in BANDS]]
    print(piv.loc[[v for v in info.variant if v != "base"]].to_string(float_format=lambda v: f"{v:+.4f}"))

    col = column_at_reference(ds, F, meta, t_mid)
    col.to_csv("results/compare_era5_column_reference.csv", index=False, float_format="%.6g")
    maps(ds, F, t_mid).to_csv("results/compare_maps_N.csv", index=False, float_format="%.6g")
    P = plane(ds, F, obs, t_mid)
    P.to_csv("results/compare_plane_N.csv", index=False, float_format="%.6g")
    PM, sig = plane_metrics(P)
    PM.to_csv("results/compare_plane_metrics.csv", index=False, float_format="%.5g")
    print(f"\n===== S7: ERA5 along the occultation plane (s = -400..400 km), Gaussian path weight sigma = "
          f"sqrt(R H) = {sig:.0f} km (H = {H_SCALE} km) =====")
    print(PM[PM.z_km.isin([1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 45])].to_string(index=False,
                                                                               float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
