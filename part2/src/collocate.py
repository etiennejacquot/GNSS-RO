"""Collocation of ERA5 with a COSMIC-2 profile along the tangent-point trajectory.

Order of operations, per COSMIC-2 sample i at (lat_i, lon_i, z_i = MSL_alt, t_i):
 1. On every pressure level k and ERA5 hour: geopotential height h_k = Phi/g0, T_k, q_k (and N_k).
 2. Horizontal interpolation of h_k, T_k, q_k, ln N_k to (lat_i, lon_i) [method: nearest/bilinear/bicubic]
 3. Time interpolation to t_i [method: nearest/linear/cubic]
 4. Height of the sample in ERA5's own coordinate: h_i = h(z_i, lat_i) [zmethod: ropp/
                                                                              spherical (constant g0)/none]
 5. Vertical evaluation at h_i, using levels above ground (p_k < surface pressure) plus a surface node
    (sp, t2m, q from d2m) [vmethod: hyps/
                                                                              loglin/lin/spline]
No extrapolation: below the lowest valid node or above the 1 hPa level the result is NaN.

Hypsometric scheme: within the layer [h_k, h_k+1], virtual temperature T_v is linear in h, and the
hydrostatic equation d ln p / dh = -g0 / (R_d T_v) integrates to
    ln p(h) = ln p_k - (g0 / (R_d G)) ln(T_v(h)/T_v,k), G = dT_v/dh,
which is normalised to reach ln p_k+1 exactly at h_k+1: frac = ln(T_v(h)/T_v,k) / ln(T_v,k+1/T_v,k)
(-> linear in h when T_v is constant). T is linear in h, q log-linear in h (linear if a node has q <= 0);
then e(q, p) and N(p, T, e). This follows the hydrostatic balance with which ERA5's Phi is built, instead of
assuming ln N is linear in height (exact only for an isothermal layer).
Temperature structure between levels (e.g. a sharp tropopause) is not in the data: no level scheme recovers it.

Heights: COSMIC-2 MSL_alt is the geometric height above the geoid (JGM-2 geoid, CDAAC description step 28);
ERA5 heights are relative to the geoid (EGM96 over land; ERA5 data documentation). The geoid models differ by
metres, i.e. < 0.02 % in N; not corrected.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import CubicSpline, RectBivariateSpline

import era5_refractivity as er

H_METHODS = ("nearest", "bilinear", "bicubic")
T_METHODS = ("nearest", "linear", "cubic")
V_METHODS = ("hyps", "loglin", "lin", "spline")
Z_METHODS = ("ropp", "spherical", "none")


# ------------------------------------------------------------------------------------------------ loading
def load_era5(raw_dir) -> xr.Dataset:
    """Concatenate the downloaded files in time; latitude ascending; checks units and expver."""
    raw_dir = Path(raw_dir)
    pl = xr.concat([xr.open_dataset(p) for p in sorted(raw_dir.glob("era5_pl_*.nc"))], dim="valid_time")
    sl = xr.concat([xr.open_dataset(p) for p in sorted(raw_dir.glob("era5_sl_*.nc"))], dim="valid_time")
    for ds, need in ((pl, {"t": "K", "q": "kg kg**-1", "z": "m**2 s**-2"}),
                     (sl, {"sp": "Pa", "z": "m**2 s**-2", "t2m": "K", "d2m": "K"})):
        for v, u in need.items():
            if ds[v].attrs.get("units") != u:
                raise ValueError(f"{v}: units {ds[v].attrs.get('units')!r}, expected {u!r}")
    if pl.pressure_level.attrs.get("units") != "hPa":
        raise ValueError("pressure_level must be in hPa")
    sl = sl.rename({"z": "zs"})
    ds = xr.merge([pl, sl], compat="override", join="exact").sortby("latitude").sortby("valid_time")
    if np.any(np.diff(ds.valid_time.values).astype("timedelta64[s]").astype(float) != 3600.0):
        raise ValueError("ERA5 times must be consecutive hours")
    return ds


def derived_fields(ds: xr.Dataset, coeffs="SW53") -> dict:
    """Arrays [time, level, lat, lon] of h (geopotential height, km), T, q, ln N; surface arrays [time, lat, lon]."""
    p = ds.pressure_level.values.astype(float)[None, :, None, None] * np.ones(ds.t.shape)
    T = ds.t.values.astype(float)
    q = ds.q.values.astype(float)
    e = er.vapour_pressure(q, p)
    N = er.refractivity(p, T, e, coeffs)
    ps = ds.sp.values.astype(float) / 100.0  # Pa -> hPa
    T2 = ds.t2m.values.astype(float)
    es = er.saturation_vapour_pressure(ds.d2m.values.astype(float))  # ERA5 docs: saturation over water for Td
    qs = er.specific_humidity(es, ps)
    Ns = er.refractivity(ps, T2, es, coeffs)
    return {"h": er.geopotential_height_km(ds.z.values.astype(float)), "T": T, "q": q, "lnN": np.log(N), "N": N,
            "e": e, "p": ds.pressure_level.values.astype(float), "ps": ps,
            # Surface node at the surface (h = Phi_s/g0), where sp is valid. t2m/d2m are 2 m values, used as surface
            # values: lapse over 2 m < 0.02 K (~0.01 % in N). Placing sp at +2 m (e715f7e) biased the node by
            # ~ +0.024 %.
            "hs": er.geopotential_height_km(ds.zs.values.astype(float)),
            "Ts": T2, "qs": qs, "lnNs": np.log(Ns), "coeffs": coeffs}


def to_geometric(h, lat, zmethod):
    """Geopotential height [km] -> geometric height above the geoid [km] at latitude lat (broadcastable)."""
    if zmethod == "ropp":
        return er.geometric_height_ropp(h, lat)
    if zmethod == "spherical":
        return er.geometric_height(h)
    if zmethod == "none":
        return np.array(h, dtype=float, copy=True)
    raise ValueError(zmethod)


def to_geopotential(z, lat, zmethod):
    """Inverse of ``to_geometric``."""
    if zmethod == "ropp":
        return er.geopotential_from_geometric_ropp(z, lat)
    if zmethod == "spherical":
        return er.geopotential_from_geometric(z)
    if zmethod == "none":
        return np.array(z, dtype=float, copy=True)
    raise ValueError(zmethod)


# ------------------------------------------------------------------------------------------ horizontal
def horizontal(field, lat_grid, lon_grid, lat, lon, method="bilinear"):
    """Interpolate field[..., lat, lon] to points (lat[i], lon[i]); returns [..., i]."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if lat.min() < lat_grid[0] or lat.max() > lat_grid[-1] or lon.min() < lon_grid[0] or lon.max() > lon_grid[-1]:
        raise ValueError("point outside the ERA5 domain")
    lead = field.shape[:-2]
    f2 = field.reshape((-1,) + field.shape[-2:])
    if method == "nearest":
        il = np.abs(lat[:, None] - lat_grid[None, :]).argmin(1)
        jl = np.abs(lon[:, None] - lon_grid[None, :]).argmin(1)
        out = f2[:, il, jl]
    elif method == "bilinear":
        out = _bilinear(f2, lat_grid, lon_grid, lat, lon)
    elif method == "bicubic":
        # Interpolating bicubic spline (direct solve). Not RegularGridInterpolator(method="cubic"): in SciPy 1.18
        # it solves iteratively with a loose default tolerance and misses a linear field by up to 4e-3
        # (tests/test_era5.py::test_bilinear_and_bicubic_exact_for_linear_field).
        out = np.stack([RectBivariateSpline(lat_grid, lon_grid, f2[m], kx=3, ky=3, s=0).ev(lat, lon)
                        for m in range(f2.shape[0])])
    else:
        raise ValueError(method)
    return out.reshape(lead + (lat.size,))


def _bilinear(f2, lat_grid, lon_grid, lat, lon):
    i = np.clip(np.searchsorted(lat_grid, lat) - 1, 0, lat_grid.size - 2)
    j = np.clip(np.searchsorted(lon_grid, lon) - 1, 0, lon_grid.size - 2)
    wy = (lat - lat_grid[i]) / (lat_grid[i + 1] - lat_grid[i])
    wx = (lon - lon_grid[j]) / (lon_grid[j + 1] - lon_grid[j])
    return ((1 - wy) * (1 - wx) * f2[:, i, j] + (1 - wy) * wx * f2[:, i, j + 1]
            + wy * (1 - wx) * f2[:, i + 1, j] + wy * wx * f2[:, i + 1, j + 1])


# ------------------------------------------------------------------------------------------------ time
def time_weights(t_grid, t, method="linear"):
    """Matrix W[i, k] such that value(t_i) = sum_k W[i, k] value(t_grid[k]). All methods are linear in the data."""
    t_grid, t = np.asarray(t_grid, float), np.asarray(t, float)
    if t.min() < t_grid[0] or t.max() > t_grid[-1]:
        raise ValueError("time outside the ERA5 hours")
    nt = t_grid.size
    W = np.zeros((t.size, nt))
    if method == "nearest":
        W[np.arange(t.size), np.abs(t[:, None] - t_grid[None, :]).argmin(1)] = 1.0
    elif method == "linear":
        k = np.clip(np.searchsorted(t_grid, t) - 1, 0, nt - 2)
        w = (t - t_grid[k]) / (t_grid[k + 1] - t_grid[k])
        W[np.arange(t.size), k] = 1.0 - w
        W[np.arange(t.size), k + 1] += w
    elif method == "cubic":  # natural-free 'not-a-knot' cubic spline through all ERA5 hours
        W = CubicSpline(t_grid, np.eye(nt), axis=0)(t)
    else:
        raise ValueError(method)
    return W


def in_time(values, t_grid, t, method="linear"):
    """values[time, (level,) i] at per-point times t[i] (s, same origin as t_grid) -> [(level,) i]."""
    W = time_weights(t_grid, t, method)
    if values.ndim == 2:
        return np.einsum("it,ti->i", W, values)
    return np.einsum("it,tli->li", W, values)


# -------------------------------------------------------------------------------------------- vertical
def vertical(z_lev, lnN_lev, valid, z_s, lnN_s, z_out, method="loglin"):
    """Per point i: interpolate the column (valid levels + surface node) to z_out[i]. Arrays [level, i]."""
    out = np.full(z_out.shape, np.nan)
    for i in range(z_out.size):
        m = valid[:, i]
        zc = np.concatenate(([z_s[i]], z_lev[m, i]))
        lc = np.concatenate(([lnN_s[i]], lnN_lev[m, i]))
        if z_lev[m, i].size and z_s[i] >= z_lev[m, i].min():
            zc, lc = zc[1:], lc[1:]  # surface node only if it lies below the lowest valid level
        o = np.argsort(zc)
        zc, lc = zc[o], lc[o]
        if np.any(np.diff(zc) <= 0):
            raise ValueError("non-monotonic ERA5 column heights")
        if not (zc[0] <= z_out[i] <= zc[-1]):
            continue
        if method == "loglin":
            out[i] = np.exp(np.interp(z_out[i], zc, lc))
        elif method == "lin":
            out[i] = np.interp(z_out[i], zc, np.exp(lc))
        elif method == "spline":
            out[i] = np.exp(CubicSpline(zc, lc)(z_out[i]))
        else:
            raise ValueError(method)
    return out


def hyps_layer(h, h0, h1, lnp0, lnp1, T0, T1, q0, q1, coeffs="SW53"):
    """N at h inside one layer [h0, h1] by the hypsometric scheme (module docstring). Scalars or arrays."""
    p, T, q = hyps_layer_state(h, h0, h1, lnp0, lnp1, T0, T1, q0, q1)
    return er.refractivity(p, T, er.vapour_pressure(q, p), coeffs)


def hyps_layer_state(h, h0, h1, lnp0, lnp1, T0, T1, q0, q1):
    """(p [hPa], T [K], q [kg/kg]) at h inside one layer [h0, h1] by the hypsometric scheme. ``hyps_layer`` = N of this state."""
    w = (h - h0) / (h1 - h0)
    Tv0, Tv1 = er.virtual_temperature(T0, q0), er.virtual_temperature(T1, q1)
    r = Tv1 / Tv0
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(np.abs(r - 1.0) < 1e-12, w, np.log1p(w * (r - 1.0)) / np.log(r))
    p = np.exp(lnp0 + (lnp1 - lnp0) * frac)
    T = T0 + w * (T1 - T0)
    pos = (q0 > 0) & (q1 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(pos, np.exp(np.log(np.where(pos, q0, 1.0)) * (1 - w) + np.log(np.where(pos, q1, 1.0)) * w),
                     q0 + w * (q1 - q0))
    return p, T, q


def vertical_hyps(h_lev, T_lev, q_lev, p_lev, valid, h_s, p_s, T_s, q_s, h_out, coeffs="SW53"):
    """Per point i: hypsometric evaluation of N at geopotential height h_out[i]. Level arrays [level, i]."""
    out = np.full(h_out.shape, np.nan)
    for i in range(h_out.size):
        m = valid[:, i]
        hc, Tc, qc, pc = h_lev[m, i], T_lev[m, i], q_lev[m, i], p_lev[m]
        if not hc.size or h_s[i] < hc.min():  # surface node only if it lies below the lowest valid level
            hc, Tc, qc, pc = (np.concatenate(([x], y)) for x, y in ((h_s[i], hc), (T_s[i], Tc), (q_s[i], qc),
                                                                     (p_s[i], pc)))
        o = np.argsort(hc)
        hc, Tc, qc, lp = hc[o], Tc[o], qc[o], np.log(pc[o])
        if np.any(np.diff(hc) <= 0) or np.any(np.diff(lp) >= 0):
            raise ValueError("ERA5 column not monotonic in height / pressure")
        x = h_out[i]
        if not (hc[0] <= x <= hc[-1]):
            continue
        j = min(np.searchsorted(hc, x, side="right") - 1, hc.size - 2)
        out[i] = hyps_layer(x, hc[j], hc[j + 1], lp[j], lp[j + 1], Tc[j], Tc[j + 1], qc[j], qc[j + 1], coeffs)
    return out


# --------------------------------------------------------------------------------------------- driver
def collocate(ds, F, lat, lon, z, t, hmethod="bilinear", tmethod="linear", vmethod="hyps", zmethod="ropp"):
    """ERA5 N at COSMIC-2 samples (lat, lon, z [km, geometric above geoid], t [s since ds.valid_time[0]])."""
    lat, lon, z = (np.asarray(v, float) for v in (lat, lon, z))
    tg = (ds.valid_time.values - ds.valid_time.values[0]).astype("timedelta64[s]").astype(float)
    la, lo = ds.latitude.values, ds.longitude.values

    def at(name):
        return in_time(horizontal(F[name], la, lo, lat, lon, hmethod), tg, t, tmethod)

    hl, ps, hs = at("h"), at("ps"), at("hs")                                  # [level, i], [i], [i]
    valid = F["p"][:, None] < ps[None, :]
    if vmethod == "hyps":
        return vertical_hyps(hl, at("T"), at("q"), F["p"], valid, hs, ps, at("Ts"), at("qs"),
                             to_geopotential(z, lat, zmethod), F["coeffs"])
    zl = to_geometric(hl, lat[None, :], zmethod)
    zs = to_geometric(hs, lat, zmethod)
    return vertical(zl, at("lnN"), valid, zs, at("lnNs"), z, vmethod)


def destination(lat, lon, azim_deg, s_km, R=er.R_E_KM):
    """Point at great-circle distance s along initial azimuth (deg from north) from (lat, lon)."""
    p1, l1, a, d = np.radians(lat), np.radians(lon), np.radians(azim_deg), np.asarray(s_km, float) / R
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(a))
    l2 = l1 + np.arctan2(np.sin(a) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), (np.degrees(l2) + 540.0) % 360.0 - 180.0
