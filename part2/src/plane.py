"""Part 2: geometry of the 2D occultation plane for one COSMIC-2 event.

Plane: the great circle through the CDAAC reference point (atmPrf global attrs `lat`, `lon`) with initial
azimuth `azim` ("Azimuth of occultation plane wrt North"). s is arc length along the plane at the geoid radius,
s > 0 in the direction `azim`, which points from the LEO toward the GNSS satellite (data: the straight LEO->GNSS line
from the BUFR positions has the same azimuth; tests T2). The atmosphere is frozen at the event mid-time.

Radial coordinate: Part 1's convention, r = R_ref + z, R_ref = rfict + rgeoid, about the centre of
curvature `curv` (Earth-fixed, km; verified |P_ell(ref) - curv| = rfict to < 1 m). theta = s / R_ref is the polar
angle at the centre of curvature. z = geometric height above the geoid. The ellipsoid and geoid departures from this
sphere are excluded by design (assumption; their size is computed by ``ellipsoid_departure_m``).

Limitations (2D idealisation): the real tangent point drifts ~100 km across this plane and `Azim` changes by 0.57 deg
between 0 and 60 km (``track_in_plane_coordinates``); neither is represented. No orbit is invented: the BUFR LEO/GNSS
positions are used only to check the plane orientation.

Ellipsoid constants a, f: GRAS SAF Report 02 Eq 1.8. Units: km, degrees.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import xarray as xr

import collocate as C
import era5_refractivity as er

ROOT = Path(__file__).resolve().parents[2]
RAW_ATM = ROOT / "part1/data/raw/cosmic2_nrt_2024_001"
RAW_BUFR = ROOT / "part1/data/raw/cosmic2_nrt_2024_001_bfrPrf"
A_KM = er.ROPP_A_KM
F_ELL = er.ROPP_F
E2 = F_ELL * (2.0 - F_ELL)


# ------------------------------------------------------------------------------------------ inputs
def atmprf_path(stamp: str) -> Path:
    return Path(glob.glob(str(RAW_ATM / f"atmPrf_{stamp}_*"))[0])


def bufr_path(stamp: str) -> Path:
    return Path(glob.glob(str(RAW_BUFR / f"bfrPrf_{stamp}_*"))[0])


def load_geometry(stamp: str) -> dict:
    """Plane definition and tangent track from the atmPrf file (read-only)."""
    d = xr.open_dataset(atmprf_path(stamp))
    a = d.attrs
    z = d.MSL_alt.values.astype(float)
    ok = np.isfinite(z) & np.isfinite(d.Lat.values) & np.isfinite(d.Lon.values) & np.isfinite(d.Azim.values)
    return {"stamp": stamp, "lat0": float(a["lat"]), "lon0": float(a["lon"]), "azim": float(a["azim"]),
            "rfict": float(a["rfict"]), "rgeoid": float(a["rgeoid"]), "R_ref": float(a["rfict"]) + float(a["rgeoid"]),
            "curv": np.asarray(a["curv"], float), "occpt_offset": float(a["occpt_offset"]),
            "track": {"z": z[ok], "lat": d.Lat.values[ok].astype(float), "lon": d.Lon.values[ok].astype(float),
                      "azim": d.Azim.values[ok].astype(float)}}


def read_bufr_geometry(stamp: str) -> dict:
    """LEO (#1#) and GNSS (#2#) positions [km], bearing and reference point from the bfrPrf BUFR (ecCodes)."""
    import eccodes as ec
    keys = ("DistanceFromEarthCentreInDirectionOf0DegreesLongitude", "DistanceFromEarthCentreInDirection90DegreesEast",
            "DistanceFromEarthCentreInDirectionOfNorthPole")
    with open(bufr_path(stamp), "rb") as fh:
        h = ec.codes_bufr_new_from_file(fh)
        try:
            ec.codes_set(h, "unpack", 1)
            pos = [np.array([ec.codes_get(h, f"#{n}#{k}") for k in keys], float) / 1e3 for n in (1, 2)]
            out = {"leo": pos[0], "gnss": pos[1], "bearing": float(ec.codes_get(h, "#1#bearingOrAzimuth")),
                   "time_increment_s": float(ec.codes_get(h, "#1#timeIncrement")),
                   "lat": float(ec.codes_get(h, "#1#latitude")), "lon": float(ec.codes_get(h, "#1#longitude")),
                   "rcurv_km": float(ec.codes_get(h, "#1#earthLocalRadiusOfCurvature")) / 1e3,
                   "geoid_km": float(ec.codes_get(h, "#1#geoidUndulation")) / 1e3}
        finally:
            ec.codes_release(h)
    return out


# ------------------------------------------------------------------------------- ellipsoid geodesy
def ecef(lat, lon, h=0.0):
    """Geodetic (deg, deg, km above the ellipsoid) -> Earth-fixed Cartesian [km], last axis xyz."""
    la, lo, h = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float)), np.asarray(h, float)
    Nn = A_KM / np.sqrt(1.0 - E2 * np.sin(la) ** 2)
    return np.stack([(Nn + h) * np.cos(la) * np.cos(lo), (Nn + h) * np.cos(la) * np.sin(lo),
                     (Nn * (1.0 - E2) + h) * np.sin(la)], axis=-1)


def geodetic(X):
    """Earth-fixed Cartesian [km] -> (lat, lon, h_ellipsoid) by fixed-point iteration (converges to < 1e-12 deg)."""
    X = np.asarray(X, float)
    lon = np.degrees(np.arctan2(X[..., 1], X[..., 0]))
    pxy = np.hypot(X[..., 0], X[..., 1])
    lat = np.arctan2(X[..., 2], pxy * (1.0 - E2))
    for _ in range(20):
        Nn = A_KM / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
        h = pxy / np.cos(lat) - Nn
        lat = np.arctan2(X[..., 2], pxy * (1.0 - E2 * Nn / (Nn + h)))
    Nn = A_KM / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    return np.degrees(lat), lon, pxy / np.cos(lat) - Nn


def local_azimuth(lat, lon, u):
    """Azimuth (deg from north) of the horizontal projection of direction u at (lat, lon)."""
    la, lo = np.radians(lat), np.radians(lon)
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    return float(np.degrees(np.arctan2(u @ east, u @ north)) % 360.0)


# ----------------------------------------------------------------------------------- the plane
def column_positions(geom: dict, s_km):
    """(lat, lon) of plane columns at arc length s [km]."""
    return C.destination(geom["lat0"], geom["lon0"], geom["azim"], np.asarray(s_km, float), R=geom["R_ref"])


def r_from_z(z_km, geom):
    return geom["R_ref"] + np.asarray(z_km, float)


def z_from_r(r_km, geom):
    return np.asarray(r_km, float) - geom["R_ref"]


def great_circle(lat1, lon1, lat2, lon2):
    """(central angle [rad], initial bearing [deg]) between two points on a sphere (independent of destination)."""
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(np.asarray(lon2, float) - lon1)
    ang = 2.0 * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))
    brg = np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)))
    return ang, brg % 360.0


def unit_sphere(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def plane_normal(geom):
    p0 = unit_sphere(geom["lat0"], geom["lon0"])
    la1, lo1 = column_positions(geom, np.array([100.0]))
    n = np.cross(p0, unit_sphere(la1[0], lo1[0]))
    return n / np.linalg.norm(n)


def track_in_plane_coordinates(geom: dict) -> dict:
    """Tangent-point drift relative to the fixed plane: along-plane s, cross-plane distance [km] at R_ref."""
    t = geom["track"]
    p0, n = unit_sphere(geom["lat0"], geom["lon0"]), plane_normal(geom)
    x = unit_sphere(t["lat"], t["lon"])
    cross = geom["R_ref"] * np.arcsin(np.clip(x @ n, -1, 1))
    along = geom["R_ref"] * np.arctan2(np.cross(p0, x) @ n, x @ p0)
    return {"z": t["z"], "s_along": along, "cross": cross, "dazim": t["azim"] - geom["azim"]}


def in_box_distance(geom, area, lat0=None, lon0=None, azim=None, smax=3000.0, ds=1.0):
    """Distance [km] along the plane (both directions) from a point to the first exit from the ERA5 box [N,W,S,E]."""
    N, W, S, E = area
    lat0 = geom["lat0"] if lat0 is None else lat0
    lon0 = geom["lon0"] if lon0 is None else lon0
    azim = geom["azim"] if azim is None else azim
    s = np.arange(0.0, smax, ds)
    out = []
    for sign in (1.0, -1.0):
        la, lo = C.destination(lat0, lon0, azim, sign * s, R=geom["R_ref"])
        outside = ~((la <= N) & (la >= S) & (lo >= W) & (lo <= E))
        out.append(float(s[np.argmax(outside)]) if outside.any() else np.inf)
    return {"forward": out[0], "backward": out[1]}


def ellipsoid_departure_m(geom, s_km):
    """Radius of the ellipsoid surface (h_ell = 0) under each plane column, measured from `curv`, minus rfict [m]:
    the departure of the real Earth shape from the osculating sphere."""
    la, lo = column_positions(geom, s_km)
    return (np.linalg.norm(ecef(la, lo, 0.0) - geom["curv"], axis=-1) - geom["rfict"]) * 1e3


def straight_line_check(geom, bufr) -> dict:
    """Closest approach of the straight LEO->GNSS line to the centre of curvature (BUFR positions assumed
    Earth-fixed): its geodetic position, height and the local azimuth of LEO->GNSS there."""
    L, G = bufr["leo"], bufr["gnss"]
    u = (G - L) / np.linalg.norm(G - L)
    X = L + np.dot(geom["curv"] - L, u) * u
    lat, lon, h = geodetic(X)
    t = geom["track"]
    ang, _ = great_circle(float(lat), float(lon), t["lat"], t["lon"])
    return {"perigee_lat": float(lat), "perigee_lon": float(lon), "perigee_h_ell_km": float(h),
            "azimuth_leo_to_gnss": local_azimuth(float(lat), float(lon), u),
            "perigee_to_track_min_km": float(geom["R_ref"] * ang.min()),
            "leo_radius_km": float(np.linalg.norm(L)), "gnss_radius_km": float(np.linalg.norm(G))}


def curv_check_m(geom) -> float:
    """|P_ell(lat0, lon0, 0) - curv| - rfict [m]: is `curv` the centre of curvature below the reference point?"""
    return float((np.linalg.norm(ecef(geom["lat0"], geom["lon0"], 0.0) - geom["curv"]) - geom["rfict"]) * 1e3)
