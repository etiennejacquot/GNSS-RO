"""Part 2: an ERA5-like synthetic dataset with an exactly known 3D atmosphere (test T5).

The atmosphere (geopotential height h in km):
  T_v(h; lat, lon) = T_v,base(h) + dT(lat, lon), with T_v,base piecewise linear and dT linear in lat, lon (uniform in
  height, so pressure-level heights shift horizontally and pressure gradients develop aloft);
  q(h; lat, lon) = (0.016 exp(-h/2.2) + 3e-6) (1 + 0.5 G), G a Gaussian moist anomaly (sigma 300 km) centred off the
  plane's reference point; T = T_v / (1 + (1/eps - 1) q);
  surface at h = 0 with p_s(lat, lon) linear (+/- ~5 hPa over the domain).
Hydrostatics d ln p/dh = -g0/(R_d T_v) is integrated in closed form per linear segment of T_v, so ln p(h) is exact
to round-off. Pressure-level heights are found by Newton iteration on that closed form. Heights: geometric z <-> h by
the ROPP conversion, as in the real pipeline. No real data are used.
"""
from __future__ import annotations

import numpy as np
import xarray as xr

import era5_download as dl
import era5_refractivity as er

LAT = np.arange(-30.0, -4.99, 0.25)
LON = np.arange(135.0, 162.01, 0.25)
REF = (-17.4089, 148.3850)
MOIST_CENTRE = (-18.5, 150.0)
BREAKS = np.array([0.0, 17.0, 32.0, 1e3])       # km, T_v segments
GAMMA = np.array([-6.5, 1.5, 2.8])              # K/km
TV0 = 300.0
KAPPA = er.G0 * 1000.0 / er.R_D                 # (K/km) factor: d ln p/dh = -KAPPA / T_v


def _tv_nodes():
    t = [TV0]
    for k in range(2):
        t.append(t[-1] + GAMMA[k] * (BREAKS[k + 1] - BREAKS[k]))
    return np.array(t)


TV_NODES = _tv_nodes()                          # T_v,base at 0, 17, 32 km: 300, 189.5, 212 K


def dT(lat, lon):
    return 3.0 * (np.asarray(lon) - REF[1]) / 10.0 + 2.0 * (np.asarray(lat) - REF[0]) / 10.0


def p_surface(lat, lon):
    return 1013.25 + 4.0 * (np.asarray(lon) - REF[1]) / 10.0 - 3.0 * (np.asarray(lat) - REF[0]) / 10.0


def _dist_km(lat, lon, c):
    p1, p2 = np.radians(lat), np.radians(c[0])
    dl_ = np.radians(np.asarray(lon) - c[1])
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl_ / 2) ** 2
    return 2 * er.R_E_KM * np.arcsin(np.sqrt(a))


def q_of(h, lat, lon):
    G = np.exp(-0.5 * (_dist_km(lat, lon, MOIST_CENTRE) / 300.0) ** 2)
    return (0.016 * np.exp(-np.asarray(h) / 2.2) + 3e-6) * (1.0 + 0.5 * G)


def tv_of(h, lat, lon):
    h = np.asarray(h, float)
    k = np.clip(np.searchsorted(BREAKS, h, side="right") - 1, 0, 2)
    return TV_NODES[k] + GAMMA[k] * (h - BREAKS[k]) + dT(lat, lon)


def lnp_of(h, lat, lon):
    """Exact ln p [hPa] at geopotential height h: sum over linear T_v segments of int dh / T_v."""
    h = np.asarray(h, float)
    off = dT(lat, lon)
    I = np.zeros(np.broadcast(h, off).shape)
    for k in range(3):
        lo, hi = BREAKS[k], BREAKS[k + 1]
        top = np.clip(h, lo, hi)
        a = TV_NODES[k] + off
        I = I + np.where(h > lo, np.log((a + GAMMA[k] * (top - lo)) / a) / GAMMA[k], 0.0)
    return np.log(p_surface(lat, lon)) - KAPPA * I


def state(h, lat, lon):
    """(p hPa, T K, q kg/kg) of the exact atmosphere."""
    q = q_of(h, lat, lon)
    return np.exp(lnp_of(h, lat, lon)), tv_of(h, lat, lon) / (1.0 + (1.0 / er.EPS - 1.0) * q), q


def N_exact(lat, lon, z):
    """Exact N at geometric height z [km] above the geoid."""
    h = er.geopotential_from_geometric_ropp(z, lat)
    p, T, q = state(h, lat, lon)
    return er.refractivity(p, T, er.vapour_pressure(q, p))


def level_heights(lev, lat, lon):
    """Geopotential height [km] of pressure levels lev [hPa] (Newton on the closed-form ln p)."""
    lp = np.log(np.asarray(lev, float))[:, None, None]
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    h = 7.0 * (np.log(p_surface(LA, LO))[None] - lp)
    for _ in range(40):
        f = lnp_of(h, LA[None], LO[None]) - lp
        h = h + f * tv_of(h, LA[None], LO[None]) / KAPPA
    if np.abs(lnp_of(h, LA[None], LO[None]) - lp).max() > 1e-12:
        raise RuntimeError("level heights did not converge")
    return h


def inverse_tetens(e_hpa):
    L = np.log(np.asarray(e_hpa) / 6.1121)
    return (17.502 * 273.16 - 32.19 * L) / (17.502 - L)


def dataset() -> xr.Dataset:
    """ERA5-like Dataset (same variable names and units as ``collocate.load_era5``), two identical hours."""
    lev = np.array([float(x) for x in dl.LEVELS])                         # 1 ... 1000 hPa (request order)
    LA, LO = np.meshgrid(LAT, LON, indexing="ij")
    h = level_heights(lev, LAT, LON)                                       # [lev, lat, lon]
    p, T, q = state(h, LA[None], LO[None])
    ps = p_surface(LA, LO)
    _, T0, q0 = state(np.zeros_like(LA), LA, LO)
    Td = inverse_tetens(er.vapour_pressure(q0, ps))
    time = np.array(["2024-01-01T00", "2024-01-01T01"], dtype="datetime64[ns]")
    two = lambda a: np.stack([a, a]).astype("f8")  # noqa: E731
    dims4 = ("valid_time", "pressure_level", "latitude", "longitude")
    dims3 = ("valid_time", "latitude", "longitude")
    return xr.Dataset(
        {"t": (dims4, two(T), {"units": "K"}), "q": (dims4, two(q), {"units": "kg kg**-1"}),
         "z": (dims4, two(h * 1000.0 * er.G0), {"units": "m**2 s**-2"}),
         "zs": (dims3, two(np.zeros_like(LA))), "sp": (dims3, two(ps * 100.0), {"units": "Pa"}),
         "t2m": (dims3, two(T0), {"units": "K"}), "d2m": (dims3, two(Td), {"units": "K"})},
        coords={"valid_time": time, "pressure_level": ("pressure_level", lev, {"units": "hPa"}),
                "latitude": LAT, "longitude": LON})


def geometry() -> dict:
    """Plane geometry like G11's (reference point, azimuth, R_ref) without reading any file."""
    return {"stamp": "synthetic", "lat0": REF[0], "lon0": REF[1], "azim": 126.666, "R_ref": 6366.2196,
            "rfict": 6366.1587, "rgeoid": 0.0609, "curv": np.zeros(3)}
