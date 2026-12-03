"""Independent check, n = 1: COSMIC-2 G11 (C2E1.2024.001.00.01) against the Willis Island radiosonde (IGRA2).

A feasibility check of ONE pair, not a validation. Compared with the sonde on a common 1-20 km grid (geometric height
above the geoid): CDAAC Ref, the Part 1 Abel retrieval (case a of validate.py), ERA5 at the sonde, and ERA5 on the RO track.

Sonde physics (all in hPa, K):
  e   = e_s(T_d), T_d = T - DPDP          (IGRA2 RH is missing for this sounding; DPDP is present at every T level)
  N   = 77.6 p/T + 3.73e5 e/T^2           (SW53, the Part 2 baseline, part2/src/era5_refractivity.py)
  T_v = T / (1 - (1 - eps) e/p)           (same as Part 2's T(1 + (1/eps - 1) q), written with e)
  dh  = -(R_d / g0) T_v d ln p            (hypsometric equation; h = geopotential height)
  z   = ROPP Eq 4.19 at the station latitude: geometric height above the geoid.
Between reported levels T and T_d are linear in ln p (assumption: the level-selection convention of the TEMP code,
UNVERIFIED). Integrated on a dense ln p grid, anchored at the station elevation (9.0 m, IGRA2 station list).

Smoothing (primary, source read 2026-11-29): CDAAC low-pass filters the wave-optics bending angle with windows of
100 m, 225 m and 500 m, merged at impact heights 7 and 10 km with 1 km transitions (Sokolovskiy 2021, step 20.3).
Here the window is used as the FWHM of a Gaussian applied to ln N of the sonde, in geometric height (assumptions:
filter shape, impact height ~ geometric height for the window). Smoothing ln N, not N, avoids the (sigma/H)^2/2
high bias of averaging an exponential.

Imports (no copies): part1/src first, then part2/src appended (Part 2 era5_refractivity, collocate).
Run from part1/:  ../.venv/bin/python -I src/sonde_check.py
"""
from __future__ import annotations

import glob
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.append(str(ROOT / "part2" / "src"))          # appended: Part 1 names win; no name is shared
from validate import interp_to_height  # noqa: E402
import collocate as C  # noqa: E402
import era5_refractivity as er  # noqa: E402

STAMP = "C2E1.2024.001.00.01.G11"
STATION = "ASM00094299"
STATION_LAT, STATION_LON, STATION_ELEV_M = -16.2833, 149.9650, 9.0   # igra2-station-list.txt line 93
IGRA_ZIP = ROOT / "part1/data/raw/igra2" / f"{STATION}-data.txt.zip"
NOMINAL = (2024, 1, 1, 0)                                            # sounding chosen: nearest to the RO time
OBS_GLOB = str(ROOT / "part1/data/raw/cosmic2_nrt_2024_001" / f"atmPrf_{STAMP}_*")
PART1_CSV = ROOT / "part1/results" / f"cdaac_comparison_{STAMP}.csv"
TRACK_CSV = ROOT / "part2/results/compare_profiles_G11.csv"               # tangent-point track + ERA5 on it (part2/src/era5_compare.py)
ERA5_DIR = ROOT / "part2/data/raw/era5_plev"
OUT = ROOT / "part1/results"

GPS_EPOCH = np.datetime64("1980-01-06T00:00:00")
GPS_MINUS_UTC_S = 18.0
MAX_DT_H = 3.0
Z_GRID = np.round(np.arange(1.0, 20.0 + 1e-9, 0.05), 3)              # km
Z_FINE = np.arange(0.0, 25.0 + 1e-9, 0.01)                           # km, smoothing grid (edges away from 1-20)
BANDS = [(1, 5), (5, 10), (10, 15), (15, 20)]
ASCENT_MS = 5.0          # m/s, ASSUMED balloon ascent rate (ETIME is missing); sensitivity 4 and 6 m/s
CDAAC_WINDOWS = ((0.0, 0.100), (7.0, 0.225), (10.0, 0.500))          # (from height km, window km), step 20.3
TRANSITION_KM = 1.0
MISSING = (-9999, -8888)


# ------------------------------------------------------------------------------------------------ IGRA2
def parse_header(line: str) -> dict:
    """IGRA v2.2 header record (doc/igra2-data-format.txt, fixed columns, 1-based inclusive)."""
    if line[0] != "#":
        raise ValueError("not a header record")
    return {"id": line[1:12], "year": int(line[13:17]), "month": int(line[18:20]), "day": int(line[21:23]),
            "hour": int(line[24:26]), "reltime": int(line[27:31]), "numlev": int(line[32:36]),
            "p_src": line[37:45].strip(), "np_src": line[46:54].strip(),
            "lat": int(line[55:62]) / 1e4, "lon": int(line[63:71]) / 1e4}


def _num(s: str):
    s = s.strip()
    if not s:
        return None
    v = int(s)
    return None if v in MISSING else v


def parse_level(line: str) -> dict:
    """IGRA v2.2 data record -> physical units (Pa->hPa, 0.1 degC->K, 0.1 m/s->m/s). Missing -> NaN."""
    def f(a, b, scale=1.0, offset=0.0):
        v = _num(line[a - 1:b])
        return np.nan if v is None else v * scale + offset
    return {"lvltyp1": int(line[0]), "lvltyp2": int(line[1]),
            "etime_raw": _num(line[3:8]),
            "p_hpa": f(10, 15, 0.01), "pflag": line[15],
            "gph_m": f(17, 21), "zflag": line[21],
            "T_K": f(23, 27, 0.1, 273.15), "tflag": line[27],
            "rh_pct": f(29, 33, 0.1), "dpdp_K": f(35, 39, 0.1),
            "wdir_deg": f(41, 45), "wspd_ms": f(47, 51, 0.1)}


def read_sounding(zip_path, nominal) -> tuple[dict, pd.DataFrame, list]:
    """Stream the zipped station file (never extracted). Returns header, levels and all headers within +-1 day."""
    y, m, d, h = nominal
    near, hdr, rows, on = [], None, [], False
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if len(names) != 1 or "/" in names[0] or ".." in names[0]:
            raise ValueError(f"unexpected zip content {names}")
        with z.open(names[0]) as fh:
            for raw in io.TextIOWrapper(fh, "ascii"):
                if raw.startswith("#"):
                    H = parse_header(raw)
                    key = (H["year"], H["month"], H["day"])
                    if key > (2024, 1, 1):
                        break
                    if key in ((2023, 12, 31), (2024, 1, 1)):
                        near.append(H)
                    on = (key == (y, m, d) and H["hour"] == h)
                    if on:
                        hdr = H
                elif on:
                    rows.append(parse_level(raw.rstrip("\n")))
    if hdr is None:
        raise ValueError("sounding not found")
    if len(rows) != hdr["numlev"]:
        raise ValueError(f"NUMLEV {hdr['numlev']} != {len(rows)} records")
    return hdr, pd.DataFrame(rows), near


def release_time(hdr) -> np.datetime64:
    """Release time UTC. RELTIME is HHMM UTC and the date is the nominal date (format doc). A release before the
    nominal hour across midnight (e.g. nominal 00 UTC, RELTIME 2315) is put on the previous day: the release is
    taken as the HHMM within (-12 h, +12 h] of the nominal time (INFERENCE, not stated in the format doc)."""
    if hdr["reltime"] // 100 > 23 or hdr["reltime"] % 100 > 59:
        raise ValueError("release time missing or hour-only")
    nom = np.datetime64(f"{hdr['year']:04d}-{hdr['month']:02d}-{hdr['day']:02d}T{hdr['hour']:02d}:00")
    day = nom.astype("datetime64[D]")
    rel = day + np.timedelta64(hdr["reltime"] // 100, "h") + np.timedelta64(hdr["reltime"] % 100, "m")
    dt = (rel - nom).astype("timedelta64[m]").astype(int)
    if dt > 12 * 60:
        rel -= np.timedelta64(1, "D")
    elif dt <= -12 * 60:
        rel += np.timedelta64(1, "D")
    return rel


# ------------------------------------------------------------------------------------------ sonde physics
def virtual_temperature_e(T, e, p):
    """T_v = T / (1 - (1 - eps) e/p); identical to Part 2's T (1 + (1/eps - 1) q) with q = eps e/(p - (1-eps) e)."""
    return T / (1.0 - (1.0 - er.EPS) * e / p)


def hypsometric_heights(lnp, Tv, h0_m):
    """Geopotential height [m] on a decreasing-p grid: h_i = h0 + (R_d/g0) * cumtrapz(T_v, -ln p)."""
    lnp, Tv = np.asarray(lnp, float), np.asarray(Tv, float)
    if np.any(np.diff(lnp) >= 0):
        raise ValueError("ln p must decrease upward")
    dh = er.R_D / er.G0 * 0.5 * (Tv[1:] + Tv[:-1]) * (lnp[:-1] - lnp[1:])
    return h0_m + np.concatenate([[0.0], np.cumsum(dh)])


def sonde_profile(lev: pd.DataFrame, lat=STATION_LAT, h0_m=STATION_ELEV_M, n_dense=40000):
    """Thermodynamic levels -> dense ln p column with T, T_d, e, N, h [m], z [km]. Also returns the level table."""
    th = lev[np.isfinite(lev.p_hpa) & np.isfinite(lev.T_K)].copy()
    th = th.sort_values("p_hpa", ascending=False).reset_index(drop=True)
    if th.lvltyp2.iloc[0] != 1:
        raise ValueError("first thermodynamic level is not the surface")
    if th.p_hpa.duplicated().any():
        raise ValueError("duplicate pressure levels")
    th["humidity_src"] = np.where(np.isfinite(th.dpdp_K), "DPDP", np.where(np.isfinite(th.rh_pct), "RH", "none"))
    th["Td_K"] = th.T_K - th.dpdp_K
    e_dp = er.saturation_vapour_pressure(th.Td_K.values)
    e_rh = th.rh_pct.values / 100.0 * er.saturation_vapour_pressure(th.T_K.values)
    th["e_hpa"] = np.where(th.humidity_src == "DPDP", e_dp, np.where(th.humidity_src == "RH", e_rh, np.nan))
    ok = th.humidity_src != "none"
    lnp_l = np.log(th.p_hpa.values)
    lnp = np.linspace(lnp_l[0], lnp_l[-1], n_dense)
    # interpolation in decreasing ln p: np.interp needs increasing x
    T = np.interp(-lnp, -lnp_l, th.T_K.values)
    lne = np.interp(-lnp, -lnp_l[ok], np.log(th.e_hpa.values[ok]))      # ln e linear in ln p (T_d ~ linear)
    hum_valid = (-lnp >= -lnp_l[ok][0]) & (-lnp <= -lnp_l[ok][-1])
    e = np.where(hum_valid, np.exp(lne), 0.0)                           # dry-only where humidity is missing
    p = np.exp(lnp)
    Tv = virtual_temperature_e(T, e, p)
    h = hypsometric_heights(lnp, Tv, h0_m)
    N = er.refractivity(p, T, e, "SW53")
    z = er.geometric_height_ropp(h / 1000.0, lat)
    th["h_m"] = np.interp(-lnp_l, -lnp, h)
    th["z_km"] = er.geometric_height_ropp(th.h_m.values / 1000.0, lat)
    th["N"] = er.refractivity(th.p_hpa.values, th.T_K.values, np.nan_to_num(th.e_hpa.values), "SW53")
    th["N_wet"] = 3.73e5 * np.nan_to_num(th.e_hpa.values) / th.T_K.values ** 2
    dense = pd.DataFrame({"p_hpa": p, "T_K": T, "e_hpa": e, "hum_valid": hum_valid, "h_m": h, "z_km": z, "N": N})
    return th, dense


def gph_residuals(lev: pd.DataFrame, dense: pd.DataFrame) -> pd.DataFrame:
    """Computed minus reported geopotential height at levels that report GPH (standard levels)."""
    r = lev[np.isfinite(lev.p_hpa) & np.isfinite(lev.gph_m)].copy()
    lnp = np.log(dense.p_hpa.values)
    r["h_calc_m"] = np.interp(-np.log(r.p_hpa.values), -lnp, dense.h_m.values)
    r["resid_m"] = r.h_calc_m - r.gph_m
    return r[["p_hpa", "gph_m", "h_calc_m", "resid_m"]].reset_index(drop=True)


def fwhm_profile(z_km, windows=CDAAC_WINDOWS, transition=TRANSITION_KM, scale=1.0):
    """CDAAC window vs height: constant pieces, linear transitions of `transition` km centred on the merge heights."""
    z = np.asarray(z_km, float)
    w = np.full(z.shape, windows[0][1])
    for (zb, wb), (_, wa) in zip(windows[1:], windows[:-1]):
        t = np.clip((z - (zb - transition / 2)) / transition, 0.0, 1.0)
        w = np.where(z >= zb - transition / 2, wa + t * (wb - wa), w)
    return scale * w


def smooth_lnN(z, N, fwhm_km):
    """Gaussian smoothing of ln N on a uniform grid; fwhm_km scalar or per-point. Returns N. Edge rows -> NaN where
    the kernel (+-3 sigma) leaves the grid."""
    z, lnN = np.asarray(z, float), np.log(np.asarray(N, float))
    fw = np.broadcast_to(np.asarray(fwhm_km, float), z.shape)
    out = np.full(z.shape, np.nan)
    dz = z[1] - z[0]
    if not np.allclose(np.diff(z), dz):
        raise ValueError("uniform grid required")
    for i in range(z.size):
        if fw[i] <= 0:
            out[i] = lnN[i]
            continue
        s = fw[i] / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        k = int(np.ceil(3 * s / dz))
        if i - k < 0 or i + k >= z.size:
            continue
        w = np.exp(-0.5 * ((z[i - k:i + k + 1] - z[i]) / s) ** 2)
        out[i] = np.sum(w * lnN[i - k:i + k + 1]) / np.sum(w)
    return np.exp(out)


def drift_estimate(lev: pd.DataFrame, th: pd.DataFrame, dense: pd.DataFrame, ascent_ms, lat0, lon0):
    """Balloon position vs geopotential height from reported winds, ASSUMING a constant ascent rate (ETIME missing).
    Wind levels: pressure levels (h from the hypsometric column) and height-only levels (reported GPH)."""
    w = lev[np.isfinite(lev.wdir_deg) & np.isfinite(lev.wspd_ms)].copy()
    lnp = np.log(dense.p_hpa.values)
    hp = np.interp(-np.log(w.p_hpa.values), -lnp, dense.h_m.values)
    w["h_m"] = np.where(np.isfinite(w.p_hpa), hp, w.gph_m)
    w.loc[w.lvltyp2 == 1, "h_m"] = STATION_ELEV_M
    w = w[np.isfinite(w.h_m)].sort_values("h_m").drop_duplicates("h_m")
    u = -w.wspd_ms.values * np.sin(np.radians(w.wdir_deg.values))     # meteorological 'from' direction
    v = -w.wspd_ms.values * np.cos(np.radians(w.wdir_deg.values))
    hh = np.arange(STATION_ELEV_M, w.h_m.max(), 10.0)
    ui, vi = np.interp(hh, w.h_m, u), np.interp(hh, w.h_m, v)
    dt = 10.0 / ascent_ms
    x = np.concatenate([[0.0], np.cumsum(0.5 * (ui[1:] + ui[:-1]) * dt)]) / 1000.0   # km east
    y = np.concatenate([[0.0], np.cumsum(0.5 * (vi[1:] + vi[:-1]) * dt)]) / 1000.0   # km north
    lat = lat0 + np.degrees(y / er.R_E_KM)
    lon = lon0 + np.degrees(x / (er.R_E_KM * np.cos(np.radians(lat0))))
    return pd.DataFrame({"h_m": hh, "t_s": (hh - STATION_ELEV_M) / ascent_ms, "x_km": x, "y_km": y,
                         "lat": lat, "lon": lon})


def gc_km(lat1, lon1, lat2, lon2, R=er.R_E_KM):
    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def band_metrics(z, cols: dict, ref, bands=BANDS, mask=None) -> pd.DataFrame:
    """eps = (N_x - N_ref)/N_ref [%]: mean, RMS, n per band (one pair; descriptive only)."""
    rows = []
    for name, Nx in cols.items():
        for lo, hi in bands:
            sel = (z >= lo) & (z < hi if hi < bands[-1][1] else z <= hi) & np.isfinite(Nx) & np.isfinite(ref)
            if mask is not None:
                sel &= mask
            e = 100.0 * (Nx[sel] - ref[sel]) / ref[sel]
            rows.append({"profile": name, "band_km": f"{lo}-{hi}", "n": int(sel.sum()),
                         "mean_eps_pct": float(np.mean(e)) if sel.any() else np.nan,
                         "rms_eps_pct": float(np.sqrt(np.mean(e ** 2))) if sel.any() else np.nan,
                         "min_eps_pct": float(np.min(e)) if sel.any() else np.nan,
                         "max_eps_pct": float(np.max(e)) if sel.any() else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ RO side
def merge_heights_geometric(windows=CDAAC_WINDOWS):
    """CDAAC merge heights are impact heights (step 20.3). Map them to geometric height (MSL_alt) of this event with
    the (impact_height_km, z_km) pairs of the Part 1 case-a file."""
    p1 = pd.read_csv(PART1_CSV)
    p1 = p1[p1.case == "a"].sort_values("impact_height_km")
    return tuple((float(np.interp(hb, p1.impact_height_km, p1.z_km)) if hb > 0 else 0.0, w) for hb, w in windows)


def load_ro():
    d = xr.open_dataset(glob.glob(OBS_GLOB)[0])
    ok = np.isfinite(d.Ref.values) & np.isfinite(d.MSL_alt.values)
    z = d.MSL_alt.values[ok].astype(float)
    obs = pd.DataFrame({"z": z, "N_cdaac": d.Ref.values[ok].astype(float),
                        "lat": d.Lat.values[ok].astype(float), "lon": d.Lon.values[ok].astype(float)})
    t_mid_gps = 0.5 * (float(d.attrs["start_time"]) + float(d.attrs["stop_time"]))
    t_mid = GPS_EPOCH + np.timedelta64(int(round((t_mid_gps - GPS_MINUS_UTC_S) * 1e6)), "us")
    p1 = pd.read_csv(PART1_CSV)
    p1 = p1[p1.case == "a"].sort_values("z_km", ascending=False).reset_index(drop=True)
    if len(p1) != len(obs) or not np.allclose(p1.z_km.values, obs.z.values, rtol=0, atol=1e-6):
        raise ValueError("Part 1 CSV rows do not match the Ref-valid rows of the file")
    if not np.allclose(p1.N_cdaac.values, obs.N_cdaac.values, rtol=1e-6):
        raise ValueError("Part 1 CSV N_cdaac does not match the file's Ref")
    obs["N_abel"] = p1.N_ours.values
    tr = pd.read_csv(TRACK_CSV)
    if not np.allclose(tr.z.values, obs.z.values, rtol=0, atol=1e-4):
        raise ValueError("Part 2 track CSV rows do not match")
    obs["N_era5_track"] = tr.N_era5_base.values
    return obs.iloc[::-1].reset_index(drop=True), t_mid      # ascending height


def on_grid(z_src, N_src, z_dst):
    o = np.argsort(z_src)
    return interp_to_height(np.asarray(z_src)[o], np.asarray(N_src)[o], z_dst)[0]


# ----------------------------------------------------------------------------------------------------- run
def run() -> dict:
    hdr, lev, near = read_sounding(IGRA_ZIP, NOMINAL)
    if hdr["id"] != STATION or abs(hdr["lat"] - STATION_LAT) > 1e-4 or abs(hdr["lon"] - STATION_LON) > 1e-4:
        raise ValueError("header station/position mismatch")
    rel = release_time(hdr)
    obs, t_ro = load_ro()
    dt_min = float((t_ro - rel).astype("timedelta64[ms]").astype(float) / 60000.0)
    if abs(dt_min) > MAX_DT_H * 60:
        raise SystemExit(f"STOP: no sounding within {MAX_DT_H} h (offset {dt_min:.1f} min)")

    th, dense = sonde_profile(lev)
    gres = gph_residuals(lev, dense)

    # sonde on the fine grid, then smoothing variants, then the common grid
    zf = Z_FINE
    if dense.z_km.iloc[-1] < zf[-1]:
        raise ValueError("sounding top below the smoothing grid")
    Nf = np.exp(np.interp(zf, dense.z_km.values, np.log(dense.N.values)))
    humf = np.interp(zf, dense.z_km.values, dense.hum_valid.values.astype(float)) > 0.999
    win_z = merge_heights_geometric()
    fw_primary = fwhm_profile(zf, windows=win_z)
    variants = {"raw": 0.0, "cdaac_windows": fw_primary, "cdaac_windows_x2": fwhm_profile(zf, windows=win_z, scale=2.0),
                "fwhm_0.5km": 0.5, "fwhm_1.0km": 1.0, "fwhm_1.5km": 1.5}
    S = {k: np.interp(Z_GRID, zf, smooth_lnN(zf, Nf, v) if np.any(np.asarray(v) > 0) else Nf)
         for k, v in variants.items()}
    hum_grid = np.interp(Z_GRID, zf, humf.astype(float)) > 0.999

    # RO side on the grid
    G = pd.DataFrame({"z_km": Z_GRID})
    G["N_cdaac"] = on_grid(obs.z, obs.N_cdaac, Z_GRID)
    G["N_abel"] = on_grid(obs.z, obs.N_abel, Z_GRID)
    G["N_era5_track"] = on_grid(obs.z, obs.N_era5_track, Z_GRID)
    G["track_lat"] = np.interp(Z_GRID, obs.z, obs.lat)
    G["track_lon"] = np.interp(Z_GRID, obs.z, obs.lon)

    # balloon drift (assumed ascent rate) and ERA5 at the sonde
    h_grid_m = 1000.0 * er.geopotential_from_geometric_ropp(Z_GRID, STATION_LAT)
    drifts = {w: drift_estimate(lev, th, dense, w, STATION_LAT, STATION_LON) for w in (4.0, ASCENT_MS, 6.0)}
    D = drifts[ASCENT_MS]
    G["sonde_lat"] = np.interp(h_grid_m, D.h_m, D.lat)
    G["sonde_lon"] = np.interp(h_grid_m, D.h_m, D.lon)
    G["sonde_t_utc"] = rel + (np.interp(h_grid_m, D.h_m, D.t_s) * 1e3).astype("int64").astype("timedelta64[ms]")
    ds = C.load_era5(ERA5_DIR)
    F = C.derived_fields(ds, coeffs="SW53")
    t0 = ds.valid_time.values[0]
    t_s = (G.sonde_t_utc.values - t0).astype("timedelta64[ms]").astype(float) / 1e3
    G["N_era5_sonde_fixed"] = C.collocate(ds, F, np.full(Z_GRID.size, STATION_LAT), np.full(Z_GRID.size, STATION_LON),
                                          Z_GRID, t_s)
    G["N_era5_sonde_drift"] = C.collocate(ds, F, G.sonde_lat.values, G.sonde_lon.values, Z_GRID, t_s)
    t_ro_s = float((t_ro - t0).astype("timedelta64[ms]").astype(float) / 1e3)
    G["N_era5_sonde_drift_tRO"] = C.collocate(ds, F, G.sonde_lat.values, G.sonde_lon.values, Z_GRID,
                                              np.full(Z_GRID.size, t_ro_s))
    for k, v in S.items():
        G[f"N_sonde_{k}"] = v
    G["sonde_humidity_valid"] = hum_grid
    G["dist_station_track_km"] = gc_km(STATION_LAT, STATION_LON, G.track_lat, G.track_lon)
    G["dist_drifted_sonde_track_km"] = gc_km(G.sonde_lat, G.sonde_lon, G.track_lat, G.track_lon)

    ref = G.N_sonde_cdaac_windows.values
    cols = {"CDAAC_Ref": G.N_cdaac.values, "Part1_Abel": G.N_abel.values,
            "ERA5_at_sonde": G.N_era5_sonde_drift.values, "ERA5_on_RO_track": G.N_era5_track.values}
    M = band_metrics(Z_GRID, cols, ref, mask=hum_grid)
    M.insert(0, "sonde_smoothing", "cdaac_windows")
    sens = []
    for k in S:
        m = band_metrics(Z_GRID, {"CDAAC_Ref": G.N_cdaac.values, "Part1_Abel": G.N_abel.values,
                                  "ERA5_at_sonde": G.N_era5_sonde_drift.values}, S[k], mask=hum_grid)
        m.insert(0, "sonde_smoothing", k)
        sens.append(m)
    extra = band_metrics(Z_GRID, {"ERA5_sonde_fixed_minus_drift": G.N_era5_sonde_fixed.values,
                                  "ERA5_track_minus_ERA5_sonde": G.N_era5_track.values,
                                  "ERA5_sonde_at_tRO_minus_sonde_times": G.N_era5_sonde_drift_tRO.values},
                         G.N_era5_sonde_drift.values)
    extra.insert(0, "sonde_smoothing", "n/a (ERA5 vs ERA5)")
    # Diagnostic (NOT a result): remove ERA5's estimate of the track-vs-sonde spatial difference from RO - sonde.
    # Assumes ERA5 represents the horizontal structure between the two locations; equals CDAAC vs ERA5-on-track
    # rescaled to the sonde. Also the correlation of the two difference profiles per band.
    adj = G.N_cdaac.values - (G.N_era5_track.values - G.N_era5_sonde_drift.values)
    diag = band_metrics(Z_GRID, {"CDAAC_minus_ERA5_spatial_difference": adj}, ref, mask=hum_grid)
    diag.insert(0, "sonde_smoothing", "cdaac_windows")
    e_ro = (G.N_cdaac.values - ref) / ref
    e_sp = (G.N_era5_track.values - G.N_era5_sonde_drift.values) / ref
    corr = {}
    for lo, hi in BANDS:
        s_ = (Z_GRID >= lo) & ((Z_GRID < hi) if hi < BANDS[-1][1] else (Z_GRID <= hi)) & np.isfinite(e_ro) & np.isfinite(e_sp) & hum_grid
        corr[f"{lo}-{hi}"] = float(np.corrcoef(e_ro[s_], e_sp[s_])[0, 1])
    Mall = pd.concat([M.assign(table="primary")] + [s.assign(table="smoothing_sensitivity") for s in sens]
                     + [extra.assign(table="ERA5_representativeness"), diag.assign(table="diagnostic_adjusted")],
                     ignore_index=True)

    def at_h(df, col, zkm):   # zkm: geometric height above the geoid; drift tables are on geopotential height
        return float(np.interp(1000.0 * er.geopotential_from_geometric_ropp(zkm, STATION_LAT), df.h_m, df[col]))
    drift_tab = {f"{w:g}_ms": {f"{hk:g}km": {"east_km": at_h(d_, "x_km", hk), "north_km": at_h(d_, "y_km", hk),
                                            "total_km": float(np.hypot(at_h(d_, "x_km", hk), at_h(d_, "y_km", hk))),
                                            "minutes_after_release": at_h(d_, "t_s", hk) / 60.0}
                                for hk in (1, 5, 10, 15, 20)} for w, d_ in drifts.items()}
    wet = {f"{lo}-{hi}": float(th.loc[(th.z_km >= lo) & (th.z_km < hi), "N_wet"].max()) for lo, hi in BANDS}
    hum_top = th[th.humidity_src != "none"].iloc[-1]
    sel = lambda zk: G.iloc[int(np.argmin(np.abs(Z_GRID - zk)))]  # noqa: E731
    summary = {
        "label": "Independent check, n = 1 (feasibility; one pair, not a validation)",
        "ro_event": STAMP, "ro_t_mid_utc": str(t_ro),
        "station": {"id": STATION, "name": "WILLIS ISLAND", "lat": STATION_LAT, "lon": STATION_LON,
                    "elev_m": STATION_ELEV_M, "source": "igra2-station-list.txt line 93"},
        "soundings_2023-12-31_to_2024-01-01": [{k: h_[k] for k in ("year", "month", "day", "hour", "reltime",
                                                                  "numlev", "p_src")} for h_ in near],
        "sounding": {**hdr, "release_utc": str(rel),
                     "release_rule": "RELTIME within (-12 h, +12 h] of the nominal hour (inference)"},
        "time_offset_ro_minus_release_min": dt_min,
        "time_offset_ro_minus_sonde_at_height_min_assumed_ascent": {
            f"{hk:g}km": dt_min - drift_tab[f"{ASCENT_MS:g}_ms"][f"{hk:g}km"]["minutes_after_release"]
            for hk in (1, 5, 10, 15, 20)},
        "distance_station_to_ro_track_km": {f"{zk:g}km": float(sel(zk).dist_station_track_km) for zk in (1, 5, 10, 15, 20)},
        "distance_drifted_sonde_to_ro_track_km": {f"{zk:g}km": float(sel(zk).dist_drifted_sonde_track_km)
                                                 for zk in (1, 5, 10, 15, 20)},
        "height_keys": "all '<x>km' keys are geometric height above the geoid",
        "drift_estimate": {"status": "ESTIMATE: ETIME missing in IGRA2 for this sounding; constant ascent rate assumed",
                           "ascent_rates_ms": [4.0, ASCENT_MS, 6.0], "by_rate": drift_tab},
        "levels": {"n_records": int(len(lev)), "n_thermo": int(len(th)),
                   "n_humidity_DPDP": int((th.humidity_src == "DPDP").sum()),
                   "n_humidity_RH": int((th.humidity_src == "RH").sum()),
                   "n_etime_valid": int(lev.etime_raw.notna().sum()),
                   "humidity_top_hpa": float(hum_top.p_hpa), "humidity_top_z_km": float(hum_top.z_km),
                   "top_hpa": float(th.p_hpa.iloc[-1]), "top_z_km": float(th.z_km.iloc[-1])},
        "max_wet_term_N_by_band": wet,
        "gph_check_computed_minus_reported_m": {f"{r.p_hpa:g}hPa": float(r.resid_m) for r in gres.itertuples()},
        "smoothing": {"primary": "Gaussian on ln N, FWHM = CDAAC wave-optics bending-angle window: 0.100 km below "
                                 "7 km, 0.225 km 7-10 km, 0.500 km above 10 km, 1 km linear transitions",
                      "source": "Sokolovskiy (2021) CDAAC 'Standard RO Inversions 2013-2020', step 20.3 (read "
                                "2026-11-29); window-as-FWHM and window-in-geometric-height are assumptions",
                      "merge_heights_geometric_km": [w[0] for w in win_z[1:]],
                      "sensitivity": list(variants)},
        "comparison": {"grid_km": [float(Z_GRID[0]), float(Z_GRID[-1]), 0.05],
                       "height": "geometric height above the geoid (RO MSL_alt; sonde ROPP Eq 4.19 at 16.28 S)",
                       "coefficients": "SW53 (77.6, 3.73e5), as Part 2",
                       "eps": "(N_x - N_sonde)/N_sonde in %, sonde smoothed (primary) and humidity-valid levels",
                       "metrics_primary": M.to_dict(orient="records"),
                       "corr_RO_minus_sonde_vs_ERA5_track_minus_ERA5_sonde": corr,
                       "diagnostic_adjusted": diag.to_dict(orient="records")},
        "independence": {
            "sonde_vs_RO_retrieval": "independent instruments; CDAAC Ref uses NCAR climatology (not this sonde) as "
                                     "first guess above ~35 km (Sokolovskiy 2021, step 26)",
            "sonde_vs_ERA5": "NOT independent: ECMWF CKB 'ERA5: data documentation' Table 15 lists Land/Mobile TEMP "
                             "radiosonde temperature, wind, humidity profiles as assimilated (read via a fetch "
                             "summary, not verbatim; whether this particular sounding was used is UNVERIFIED)",
            "RO_vs_ERA5": "ERA5 assimilates GPS-RO bending angles (Table 14); COSMIC-2 in ERA5 UNVERIFIED (Part 2)"},
        "files": ["results/sonde_levels.csv", "results/sonde_profiles.csv", "results/sonde_metrics_by_band.csv",
                  "results/sonde_gph_check.csv"],
    }
    return {"summary": summary, "levels": th, "grid": G, "metrics": Mall, "gph": gres}


def report(R) -> None:
    s = R["summary"]
    print(f"RO {s['ro_event']}  t_mid {s['ro_t_mid_utc']} UTC")
    print("IGRA2 soundings 2023-12-31..2024-01-01:", [(h["day"], h["hour"], h["reltime"]) for h in
                                                      s["soundings_2023-12-31_to_2024-01-01"]])
    print(f"selected: nominal {NOMINAL}, RELTIME {s['sounding']['reltime']:04d} -> release {s['sounding']['release_utc']}"
          f" UTC; RO - release = {s['time_offset_ro_minus_release_min']:.1f} min")
    print("RO - sonde-at-height (5 m/s assumed) [min]:",
          {k: round(v, 1) for k, v in s["time_offset_ro_minus_sonde_at_height_min_assumed_ascent"].items()})
    print("distance station -> RO tangent track [km]:",
          {k: round(v, 1) for k, v in s["distance_station_to_ro_track_km"].items()})
    print("distance drifted sonde -> RO track [km]:",
          {k: round(v, 1) for k, v in s["distance_drifted_sonde_to_ro_track_km"].items()})
    print("drift (5 m/s) total [km]:", {k: round(v["total_km"], 1) for k, v in s["drift_estimate"]["by_rate"]["5_ms"].items()})
    print("drift (4 / 6 m/s) at 20 km [km]:", round(s["drift_estimate"]["by_rate"]["4_ms"]["20km"]["total_km"], 1),
          round(s["drift_estimate"]["by_rate"]["6_ms"]["20km"]["total_km"], 1))
    print("levels:", s["levels"])
    print("max wet term by band [N]:", {k: round(v, 3) for k, v in s["max_wet_term_N_by_band"].items()})
    print("GPH computed - reported [m]:", {k: round(v, 1) for k, v in s["gph_check_computed_minus_reported_m"].items()})
    pd.set_option("display.width", 160)
    M = R["metrics"]
    print("corr(RO - sonde, ERA5 track - ERA5 sonde) by band:",
          {k: round(v, 3) for k, v in s["comparison"]["corr_RO_minus_sonde_vs_ERA5_track_minus_ERA5_sonde"].items()})
    for t in ("primary", "smoothing_sensitivity", "ERA5_representativeness", "diagnostic_adjusted"):
        print(f"\n--- {t} (eps %, one pair) ---")
        print(M[M.table == t].drop(columns="table").to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> None:
    R = run()
    R["levels"].to_csv(OUT / "sonde_levels.csv", index=False, float_format="%.6g")
    G = R["grid"].copy()
    G["sonde_t_utc"] = G.sonde_t_utc.astype(str)
    G.to_csv(OUT / "sonde_profiles.csv", index=False, float_format="%.7g")
    R["metrics"].to_csv(OUT / "sonde_metrics_by_band.csv", index=False, float_format="%.5g")
    R["gph"].to_csv(OUT / "sonde_gph_check.csv", index=False, float_format="%.6g")
    with open(OUT / "sonde_summary.json", "w") as f:
        json.dump(R["summary"], f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    report(R)


if __name__ == "__main__":
    main()
