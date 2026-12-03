"""Part 3: case rule, splits, and the per-case computation of targets and features.

Physics in one paragraph. Part 2 showed that the spherical Abel inversion of bending angles traced through a 2D
ERA5 plane retrieves N with a relative error eps(z) = N_Abel/N_R0 - 1 of a few tenths of a percent, largest below
5 km, driven by the part of the horizontal structure that is symmetric about the tangent point. Part 3 asks whether
that error can be predicted (and removed) from (A) the observation alone, or (B) the observation plus a background
description of the horizontal structure along the plane. This module builds many such planes by a fixed geometric
rule, traces them with Part 2's ray tracer, and computes eps and the candidate inputs. In this simulation the
background IS the truth's source (the same ERA5 field), so (B) is an upper bound.

Reuse: Part 2's tracer and pipeline are imported (never copied): raytrace2d, atmosphere2d, plane,
era5_model_levels, symmetry_experiment. Part 1's Abel inversion is reached through part1.src.abel_inversion.
Heights: z = geometric height above the geoid; impact height a - R; r = R_ref + z. Units: km, rad.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

PART3 = Path(__file__).resolve().parents[1]
ROOT = PART3.parent
PART2 = ROOT / "part2"
for _p in (str(PART2 / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import atmosphere2d as A  # noqa: E402
import era5_model_levels as ML  # noqa: E402
import era5_refractivity as er  # noqa: E402
import symmetry_experiment as SE  # noqa: E402
import plane as P  # noqa: E402
import raytrace2d as RT  # noqa: E402
from part1.src.abel_inversion import invert_profile  # noqa: E402

RES = PART3 / "results"
PROC = PART3 / "data" / "processed"
CHUNKS = PROC / "p3_chunks"

# ------------------------------------------------------------------------------------------- constants
AREA = (-8.75, 138.25, -26.0, 158.75)            # [N, W, S, E] deg, the / ERA5 box
CENTRE = (0.5 * (AREA[0] + AREA[2]), 0.5 * (AREA[1] + AREA[3]))   # (-17.375, 148.5)
INSET_DEG = 0.5                                  # ~55 km bicubic stencil, on every side
AREA_INSET = (AREA[0] - INSET_DEG, AREA[1] + INSET_DEG, AREA[2] + INSET_DEG, AREA[3] - INSET_DEG)
LATTICE_DEG = 2.5
AZIMUTHS = tuple(float(a) for a in range(0, 180, 30))
L_COVERAGE_KM = 880.0                            # plane must stay in the inset box for |s| <= this, both directions
S_HALF_CAP_KM = 1250.0                           # as atmosphere2d.S_MAX_KM
BUFFER_KM = 422.0                                # 2 sigma, sigma = sqrt(R 7 km) = 211 km
Z_GRID_TOP_ML_KM = 82.0                          # 
Z_ML = np.round(np.arange(0.0, Z_GRID_TOP_ML_KM + 0.5 * A.DZ_KM, A.DZ_KM), 10)
Z_OUT = SE.Z_OUT                                 # 1-45 km every 50 m
BANDS = SE.BANDS
INDEX = {"at": "a_t", "am": "a_mean"}            # column suffix -> raytrace2d index
SMOOTH_KM = 100.0                                # along-s Gaussian smoothing of the "smo" background
COVERAGE_ZT_MAX_KM = 2.0                         # 
CONTROL_HOUR = 1                                 # floor control at the second hour (00 UTC) of each day

DAYS = {
    "train": {"ml_dir": PART2 / "data/raw/era5_model_levels", "hours": ("20231231T23", "20240101T00"),
              "plev_dir": PART2 / "data/raw/era5_plev", "sl_dir": None},
    "test": {"ml_dir": PART2 / "data/raw/era5_model_levels_2024-07-01", "hours": ("20240630T23", "20240701T00"),
             "plev_dir": None, "sl_dir": PART2 / "data/raw/era5_model_levels_2024-07-01"},
}

# ------------------------------------------------------------------------------------------- column roles
B_NAMES = ("gsym", "b1s", "b2s2", "dlnNds", "d2lnNds2")
B_VARIANTS = ("own", "oth", "smo")
FEATURES_A = (["xa_z", "xa_lat0", "xa_cos2az", "xa_sin2az"]
              + [f"xa_{q}_{k}" for k in INDEX for q in ("lnN", "dlnNdz", "lnalpha", "dlnalpha_da")])
FEATURES_B = [f"xb_{n}_{v}" for v in B_VARIANTS for n in B_NAMES]
TARGETS = ["y_eps_at", "y_eps_am"]
META = ["case_id", "geometry_id", "day", "hour", "block", "meta_include"]
REFS = ["ref_N_R0", "ref_sigma_km", "ref_eps0_at", "ref_eps0_am"]
PROFILE_COLUMNS = META + TARGETS + FEATURES_A + FEATURES_B + REFS


# ============================================================================================ geometry rule
def euler_radius_km(lat_deg, azim_deg):
    """Ellipsoid (ROPP a, f) radius of curvature along azimuth A: 1/R = cos^2 A / M + sin^2 A / N."""
    a, f = er.ROPP_A_KM, er.ROPP_F
    e2 = f * (2.0 - f)
    s2 = np.sin(np.radians(lat_deg)) ** 2
    M = a * (1.0 - e2) / (1.0 - e2 * s2) ** 1.5
    Nn = a / np.sqrt(1.0 - e2 * s2)
    A_ = np.radians(azim_deg)
    return 1.0 / (np.cos(A_) ** 2 / M + np.sin(A_) ** 2 / Nn)


def geometry(lat0, lon0, azim, gid="P00"):
    """The dict atmosphere2d.build_plane / plane.column_positions expect."""
    return {"stamp": gid, "lat0": float(lat0), "lon0": float(lon0), "azim": float(azim),
            "R_ref": float(euler_radius_km(lat0, azim))}


def block_of(i, j):
    if i == 0 and j == 0:
        return "C"
    if abs(i) >= abs(j):
        return "N" if i > 0 else "S"
    return "E" if j > 0 else "W"


def case_geometries() -> pd.DataFrame:
    """ lattice CENTRE + 2.5 deg (i, j), azimuths 0..150 deg; kept if the great circle stays inside the inset
    box for |s| <= 880 km in both directions. Sorted by (lat, lon, azim); ids P01, P02, ..."""
    rows = []
    N, W, S, E = AREA_INSET
    for i in range(-5, 6):
        for j in range(-6, 7):
            lat, lon = CENTRE[0] + LATTICE_DEG * i, CENTRE[1] + LATTICE_DEG * j
            if not (S <= lat <= N and W <= lon <= E):
                continue
            for az in AZIMUTHS:
                g = geometry(lat, lon, az)
                d = P.in_box_distance(g, AREA_INSET, smax=1400.0, ds=1.0)
                if min(d.values()) >= L_COVERAGE_KM:
                    s_half = min(S_HALF_CAP_KM, 5.0 * np.floor(min(d.values()) / 5.0))
                    rows.append({"lat0": lat, "lon0": lon, "azim_deg": az, "i": i, "j": j, "block": block_of(i, j),
                                 "R_ref_km": g["R_ref"], "d_inset_fwd_km": d["forward"],
                                 "d_inset_bwd_km": d["backward"], "s_half_km": s_half})
    df = pd.DataFrame(rows).sort_values(["lat0", "lon0", "azim_deg"], kind="stable").reset_index(drop=True)
    df.insert(0, "geometry_id", [f"P{k + 1:02d}" for k in range(len(df))])
    return df


def gc_km(lat1, lon1, lat2, lon2):
    return er.R_E_KM * P.great_circle(lat1, lon1, lat2, lon2)[0]


def independent_points(geo: pd.DataFrame, min_km=BUFFER_KM):
    """Greedy set of reference points (sorted by lat, lon) pairwise >= min_km apart."""
    pts = sorted(set(zip(geo.lat0, geo.lon0)))
    keep = []
    for p in pts:
        if all(gc_km(*p, *q) >= min_km for q in keep):
            keep.append(p)
    return keep


def folds(geo: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-block-out with a 422 km buffer: role of every geometry in every fold."""
    rows = []
    for b in ("C", "N", "S", "E", "W"):
        val = geo[geo.block == b]
        for _, g in geo.iterrows():
            if g.block == b:
                role = "val"
            else:
                dmin = min(gc_km(g.lat0, g.lon0, v.lat0, v.lon0) for _, v in val.iterrows())
                role = "train" if dmin >= BUFFER_KM else "buffer"
            rows.append({"fold": b, "geometry_id": g.geometry_id, "role": role})
    return pd.DataFrame(rows)


# ============================================================================================ fields
def load_day(day):
    d = DAYS[day]
    man = ML.verify_manifest(d["ml_dir"]) + (ML.verify_manifest(d["plev_dir"]) if d["plev_dir"] is not None else [])
    if not all(m["manifest_ok"] for m in man):
        raise ValueError(f"{day}: raw files do not match MANIFEST.json")
    ds_ml, F, ds_sl, inv = ML.load_all("iii", ml_dir=d["ml_dir"], plev_dir=d["plev_dir"], hours=d["hours"],
                                       sl_dir=d["sl_dir"])
    la, lo = ds_ml.latitude.values, ds_ml.longitude.values
    if not (np.isclose(la.max(), AREA[0]) and np.isclose(lo.min(), AREA[1]) and np.isclose(la.min(), AREA[2])
            and np.isclose(lo.max(), AREA[3])):
        raise ValueError("ERA5 grid does not span AREA")
    return ds_ml, F, man


def build(ds_ml, F, g_row, hour):
    """The L137 plane for one geometry at one exact hour (t_s = 0 or 3600 s; linear time weights are then 1/0)."""
    g = geometry(g_row.lat0, g_row.lon0, g_row.azim_deg, g_row.geometry_id)
    s = np.arange(-g_row.s_half_km, g_row.s_half_km + 0.5 * A.DS_KM, A.DS_KM)
    return A.build_plane(ds_ml, F, g, 3600.0 * hour, s=s, z=Z_ML)


def plane_sha256(pl):
    return hashlib.sha256(np.ascontiguousarray(pl.N.values, dtype=np.float64).tobytes()).hexdigest()


def coverage(pl, g_row):
    """Per-plane -T9 check with its own s = 0 column: s at the 1 hPa height of the lowest valid ray (spherical path)
    must not exceed the inset-box distance in either direction."""
    R = float(pl.attrs["R_ref_km"])
    j0 = SE.centre_index(pl.s.values)
    c = pl.isel(s=j0)
    ok = np.isfinite(c.p.values)
    z1 = float(np.interp(0.0, -np.log(c.p.values[ok]), c.z.values[ok]))     # ln(1 hPa) = 0, ln p decreasing
    model = A.column_model(pl, j0)
    # lowest ray with a tangent point: in a super-refracting surface layer x = n r is not monotone and the ray of
    # the lowest level has no unique tangent point -> step up 0.1 km, at most to 2 km
    z0, s1 = float(c.z.values[ok][0]) + A.DZ_KM, np.nan
    while z0 <= COVERAGE_ZT_MAX_KM + 1e-9:
        h_a = (1.0 + 1e-6 * float(model.N(z0))) * (R + z0) - R
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s1 = float(R * A.ray_polar_angle(model, h_a, z1, R))
            break
        except ValueError:
            z0 = round(z0 + 0.1, 10)
    return {"z_1hPa_km": z1, "z_t_coverage_km": z0, "s_1hPa_km": s1,
            "coverage_ok": bool(np.isfinite(s1) and s1 <= min(g_row.d_inset_fwd_km, g_row.d_inset_bwd_km))}


def fields(pl):
    """(full field lambda = 1, spherical control lambda = 0), exactly as Part 2."""
    f = SE.experiment_fields(pl, ["lam=1.0", "lam=0.0"])
    return f["lam=1.0"], f["lam=0.0"]


def smoothed_field(pl, sigma_km=SMOOTH_KM):
    """The lambda = 1 field with ln N smoothed along s (Gaussian, normalised over valid nodes; NaN mask kept)."""
    s, z, N = RT.plane_columns(pl)
    j0 = SE.centre_index(s)
    L = np.log(N)
    m = np.isfinite(L)
    sig = sigma_km / A.DS_KM
    num = gaussian_filter1d(np.where(m, L, 0.0), sig, axis=0, mode="nearest")
    den = gaussian_filter1d(m.astype(float), sig, axis=0, mode="nearest")
    Ls = np.where(m, num / np.where(den > 0, den, 1.0), np.nan)
    zs = pl.z_surface.values
    return SE.make_field(s, z, np.exp(Ls), float(pl.attrs["R_ref_km"]), np.maximum(zs, zs[j0]))


# ============================================================================================ per case
NEAR_CRITICAL_MARGIN_KM = 0.26                   # margin, 
Z_MIN_RETRIEVAL_KM = 1.0


def retrieval_start(res):
    """ z_t >= max(1 km, highest flagged ray + 0.26 km)."""
    zf = res["z_t"][res["flags"] != 0]
    if not zf.size:
        return Z_MIN_RETRIEVAL_KM
    # rounded like the ray grid, so the ray exactly 0.26 km above is kept
    return max(Z_MIN_RETRIEVAL_KM, float(np.round(float(zf.max()) + NEAR_CRITICAL_MARGIN_KM, 10)))


def retrieve(res, index, start=None):
    """Part 1 Abel on the contiguous usable rays above the start height: impact height,
    alpha, z, N (z increasing). start: override of the start height."""
    h, al = RT.abel_input(res, index, z_min=retrieval_start(res) if start is None else start, gate=False)
    out = invert_profile(h, al, res["R"])
    z, N = out["z"], out["N"]
    if np.any(np.diff(z) <= 0):
        raise ValueError("retrieved geometric heights not increasing")
    k = np.flatnonzero(z <= Z_OUT[-1])
    if not k.size:
        raise ValueError("retrieval: no retrieved heights <= 45 km")
    k = np.arange(min(k[-1] + 2, z.size))       # retrieved heights to just above 45 km
    return h[k], al[k], z[k], N[k]


def _on_grid(z, v):
    return np.interp(Z_OUT, z, v, left=np.nan, right=np.nan)


def target_and_A(F, res):
    """eps vs R0 and the observation-only features for both indices, on Z_OUT."""
    out = {}
    for k, idx in INDEX.items():
        h, al, z, N = retrieve(res, idx)
        R0 = SE.field_N(F, np.zeros_like(z), z)
        out[f"y_eps_{k}"] = SE.eps_on_grid(z, N, R0)
        lnN = np.log(N)
        with np.errstate(divide="ignore", invalid="ignore"):
            lna = np.where(al > 0, np.log(al), np.nan)
        out[f"xa_lnN_{k}"] = _on_grid(z, lnN)
        out[f"xa_dlnNdz_{k}"] = _on_grid(z, np.gradient(lnN, z))
        out[f"xa_lnalpha_{k}"] = _on_grid(z, lna)
        out[f"xa_dlnalpha_da_{k}"] = _on_grid(z, np.gradient(lna, h))
        out[f"n_retrieved_{k}"] = int(z.size)
        out["z_t_start_km"] = retrieval_start(res)
        out[f"z_retrieved_min_{k}"] = float(z[0])
    return out


def b_features(Fb, z=Z_OUT, H_km=None):
    """Horizontal-structure features of a background field, dimensionless, at heights z. Nodes below the
    local surface get zero weight; local derivatives are NaN if any of s = -5, 0, +5 km is below the surface.
    H_km: None = sigma from the background column's local scale height; a number = nominal H."""
    s = Fb.s_nodes
    S, Zm = np.meshgrid(s, z, indexing="ij")
    Nall = SE.field_N(Fb, S.ravel(), Zm.ravel()).reshape(S.shape)
    valid = Zm >= Fb.surface(s)[:, None]
    N0 = SE.field_N(Fb, np.zeros_like(z), z)
    H = SE.local_scale_height(Fb, z) if H_km is None else np.full(np.shape(z), float(H_km))
    sigma = np.sqrt(Fb.R * H)
    w = SE.footprint_weights(S, sigma[None, :]) * valid
    gsym = (w * np.where(valid, Nall, 0.0)).sum(0) / w.sum(0) / N0 - 1.0
    d = np.where(valid, np.log(Nall) - np.log(N0)[None, :], 0.0)
    # joint weighted least squares of d = b1 s + b2 s^2
    S2, S3, S4 = ((w * S ** k).sum(0) for k in (2, 3, 4))
    D1, D2 = (w * S * d).sum(0), (w * S ** 2 * d).sum(0)
    det = S2 * S4 - S3 ** 2
    b1 = (S4 * D1 - S3 * D2) / det
    b2 = (S2 * D2 - S3 * D1) / det
    ds = A.DS_KM
    lp, lm = np.log(SE.field_N(Fb, np.full_like(z, ds), z)), np.log(SE.field_N(Fb, np.full_like(z, -ds), z))
    loc_ok = (z >= Fb.surface(np.array([-ds]))[0]) & (z >= Fb.surface(np.array([0.0]))[0]) & \
             (z >= Fb.surface(np.array([ds]))[0])
    d1 = np.where(loc_ok, (lp - lm) / (2 * ds), np.nan)
    d2 = np.where(loc_ok, (lp + lm - 2 * np.log(N0)) / ds ** 2, np.nan)
    return {"gsym": gsym, "b1s": b1 * sigma, "b2s2": b2 * sigma ** 2, "dlnNds": d1, "d2lnNds2": d2,
            "sigma_km": sigma, "N0": N0}


def floor_gate(eps0):
    """ floor gate on the control eps0 (dict suffix -> array on Z_OUT), via .gate_floor (indices a_t, a_mean)."""
    if tuple(SE.INDEX) != tuple(INDEX.values()):
        raise AssertionError(".INDEX changed")
    return SE.gate_floor("p3", {"eps": {(INDEX[k], "R0"): v for k, v in eps0.items()}})


def rays_frame(case_id, run, res):
    return pd.DataFrame({"case_id": case_id, "run": run, "z_t_km": res["z_t"], "a_t_km": res["a_t"],
                         "a_T_km": res["a_T"], "a_R_km": res["a_R"], "alpha_rad": res["alpha"],
                         "flags": res["flags"]})


# ============================================================================================ files
def csv_gz_bytes(df, float_format="%.9g"):
    """Deterministic gzip CSV (mtime 0) -> bytes."""
    raw = df.to_csv(index=False, float_format=float_format).encode()
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=6) as f:
        f.write(raw)
    return buf.getvalue()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
