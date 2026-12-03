"""Part 2 tests: the 2D atmosphere. Criteria T1-T11 were fixed in the project notes before any
 code ran;

Synthetic tests need no data; real-data tests skip if the raw files are absent. Functions are called through their
modules (A.f, P.f, C.f) so tests/mutation_check.py can patch them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PART = Path(__file__).resolve().parents[1]
ROOT = PART.parent
sys.path.insert(0, str(PART / "src"))
import atmosphere2d as A  # noqa: E402
import collocate as C  # noqa: E402
import era5_refractivity as er  # noqa: E402
import plane as P  # noqa: E402
import synthetic2d as S  # noqa: E402

ERA5_DIR = PART / "data/raw/era5_plev"
G11 = "C2E1.2024.001.00.01.G11"
need_era5 = pytest.mark.skipif(not (ERA5_DIR / "MANIFEST.json").exists(), reason="ERA5 raw data absent")
need_p1 = pytest.mark.skipif(not (ROOT / "part1/data/raw/cosmic2_nrt_2024_001").exists(), reason="Part 1 raw absent")
need_bufr = pytest.mark.skipif(not (ROOT / "part1/data/raw/cosmic2_nrt_2024_001_bfrPrf").exists(),
                               reason="BUFR raw absent")
BANDS = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 45)]


@pytest.fixture(scope="module")
def real():
    """G11 plane built once (bicubic baseline) with the ERA5 fields."""
    import era5_compare as M
    ds = C.load_era5(ERA5_DIR)
    F = C.derived_fields(ds)
    obs, meta = M.load_obs()
    t_s = float(M.gps_to_era5_seconds(meta["t_mid_gps"], ds))
    g = P.load_geometry(G11)
    return {"ds": ds, "F": F, "t_s": t_s, "geom": g, "plane": A.build_plane(ds, F, g, t_s)}


# ----------------------------------------------------------------------------------- T1 geometry
def test_T1_plane_geometry():
    g = S.geometry()
    s = np.array([-1250.0, -500.0, -5.0, 0.0, 5.0, 700.0, 1250.0])
    la, lo = P.column_positions(g, s)
    ang, brg = P.great_circle(g["lat0"], g["lon0"], la, lo)
    assert np.allclose(ang * g["R_ref"], np.abs(s), rtol=0, atol=1e-6)
    assert np.allclose(brg[s > 0], g["azim"], rtol=0, atol=1e-6)                  # s > 0 along azim (toward GNSS)
    assert np.allclose(brg[s < 0], (g["azim"] + 180.0) % 360.0, rtol=0, atol=1e-6)
    # coplanar with the plane spanned by the reference point and the local direction azim (independent normal)
    la0, lo0, az = np.radians(g["lat0"]), np.radians(g["lon0"]), np.radians(g["azim"])
    p0 = P.unit_sphere(g["lat0"], g["lon0"])
    north = np.array([-np.sin(la0) * np.cos(lo0), -np.sin(la0) * np.sin(lo0), np.cos(la0)])
    east = np.array([-np.sin(lo0), np.cos(lo0), 0.0])
    n = np.cross(p0, np.cos(az) * north + np.sin(az) * east)
    assert np.abs(P.unit_sphere(la, lo) @ n).max() < 1e-12


def test_ecef_geodetic_round_trip():
    lat, lon, h = np.array([-17.4, 45.0, 89.0]), np.array([148.4, -10.0, 3.0]), np.array([0.0, 50.0, 1000.0])
    la, lo, hh = P.geodetic(P.ecef(lat, lon, h))
    assert np.allclose(la, lat, atol=1e-10) and np.allclose(lo, lon, atol=1e-10) and np.allclose(hh, h, atol=1e-8)


# ----------------------------------------------------------------------------------- T2 orientation (data)
@need_p1
@need_bufr
def test_T2_orientation_from_data():
    g = P.load_geometry(G11)
    b = P.read_bufr_geometry(G11)
    assert abs(((b["bearing"] - g["azim"]) % 360.0) - 180.0) < 0.01
    chk = P.straight_line_check(g, b)
    assert abs(chk["azimuth_leo_to_gnss"] - g["azim"]) < 1.0                     # Earth-fixed frame, s > 0 -> GNSS
    assert chk["perigee_to_track_min_km"] < 150.0
    assert abs(P.curv_check_m(g)) < 2.0                                           # curv = centre of curvature
    assert b["time_increment_s"] == pytest.approx(g["occpt_offset"], abs=1e-3)


# ----------------------------------------------------------------------------------- T3 radial coordinate
@need_p1
def test_T3_radial_coordinate():
    import xarray as xr
    from part1.src.abel_inversion import reference_radius
    g = P.load_geometry(G11)
    d = xr.open_dataset(P.atmprf_path(G11))
    assert g["R_ref"] == reference_radius(d.attrs, "rfict+rgeoid")
    z = np.array([0.0, 1.234, 47.9, 120.0])
    assert np.allclose(P.z_from_r(P.r_from_z(z, g), g), z, rtol=0, atol=1e-12 * g["R_ref"])


# ----------------------------------------------------------------------------------- T4 regression
@need_era5
@need_p1
def test_T4_field_equals_plev_collocation(real):
    """Bilinear plane = collocate.collocate at the same (lat, lon, z, t): same physics, independent code path."""
    s = np.arange(-1250.0, 1250.1, 250.0)
    z = np.arange(0.5, 45.01, 0.5)
    pl = A.build_plane(real["ds"], real["F"], real["geom"], real["t_s"], s=s, z=z, hmethod="bilinear")
    for j in range(s.size):
        la, lo = np.full(z.size, pl.lat.values[j]), np.full(z.size, pl.lon.values[j])
        ref = C.collocate(real["ds"], real["F"], la, lo, z, np.full(z.size, real["t_s"]))
        m = np.isfinite(ref)
        assert m.sum() > 80
        assert np.allclose(pl.N.values[j][m], ref[m], rtol=1e-12, atol=0)


@need_era5
@need_p1
def test_T4_vectorised_column_equals_vertical_hyps(real):
    F, ds = real["F"], real["ds"]
    lat, lon = np.array([-17.4, -12.0, -22.3]), np.array([148.4, 142.6, 155.1])
    H = A.horizontal_columns(ds, F, lat, lon, real["t_s"], "bilinear")
    hout = np.linspace(0.0, 47.0, 400)
    for j in range(lat.size):
        p, T, q, _ = A.column_state(H["h"][:, j], H["T"][:, j], H["q"][:, j], F["p"], H["valid"][:, j], H["hs"][j],
                                    H["ps"][j], H["Ts"][j], H["qs"][j], hout, background=False)
        N = er.refractivity(p, T, er.vapour_pressure(q, p))
        rep = lambda a: np.repeat(a[:, j:j + 1], hout.size, axis=1)  # noqa: E731
        ref = C.vertical_hyps(rep(H["h"]), rep(H["T"]), rep(H["q"]), F["p"], rep(H["valid"]),
                              np.full(hout.size, H["hs"][j]), np.full(hout.size, H["ps"][j]),
                              np.full(hout.size, H["Ts"][j]), np.full(hout.size, H["qs"][j]), hout)
        assert np.array_equal(np.isnan(N), np.isnan(ref))
        m = np.isfinite(ref)
        assert np.allclose(N[m], ref[m], rtol=1e-13, atol=0)


# ----------------------------------------------------------------------------------- T5 synthetic 3D atmosphere
def _band_masks(z):
    return {b: (z >= b[0]) & (z < b[1]) for b in BANDS}


@pytest.fixture(scope="module")
def synth():
    ds = S.dataset()
    F = C.derived_fields(ds)
    g = S.geometry()
    s = np.arange(-1000.0, 1000.1, 25.0)
    z = np.round(np.arange(0.05, 45.0, 0.05), 10)
    pl = A.build_plane(ds, F, g, 0.0, s=s, z=z)
    LA, Z = np.meshgrid(pl.lat.values, z, indexing="ij")
    LO = np.meshgrid(pl.lon.values, z, indexing="ij")[0]
    return pl, S.N_exact(LA, LO, Z)


def test_T5_synthetic_N(synth):
    """Per band, relative N error: mean |error| < 0.05 % outside 10-20 km (pre-registered text; the first version
    tested |mean|, corrected after review); 10-20 km: |mean| < 0.25 %, max < 2.0 %."""
    pl, Nx = synth
    r = 100.0 * (pl.N.values / Nx - 1.0)
    assert np.isfinite(r).all()
    for b, m in _band_masks(pl.z.values).items():
        rb = r[:, m]
        if b == (10, 20):
            assert abs(rb.mean()) < 0.25 and np.abs(rb).max() < 2.0, (b, rb.mean(), np.abs(rb).max())
        else:
            assert np.abs(rb).mean() < 0.05, (b, np.abs(rb).mean())


def test_T5_synthetic_horizontal_gradient(synth):
    """RMS error of d ln N/ds < 5 % of the exact RMS outside 10-20 km, < 25 % in 10-20 km (same differences)."""
    pl, Nx = synth
    s = pl.s.values
    g_b = np.gradient(np.log(pl.N.values), s, axis=0)
    g_x = np.gradient(np.log(Nx), s, axis=0)
    for b, m in _band_masks(pl.z.values).items():
        err = np.sqrt(np.mean((g_b[:, m] - g_x[:, m]) ** 2)) / np.sqrt(np.mean(g_x[:, m] ** 2))
        assert err < (0.25 if b == (10, 20) else 0.05), (b, err)


# ----------------------------------------------------------------------------------- T6 interpolation convergence
def _analytic_lnN(s, z):
    H = 7.0 + 0.5 * np.sin(2 * np.pi * s / 1500.0)
    return np.log(300.0) - z / H + 0.05 * np.exp(-((s - 100.0) / 150.0) ** 2 - ((z - 3.0) / 1.5) ** 2)


def _interp_error(ds_, dz_, kind, pts):
    s = np.arange(-600.0, 600.0 + 0.5 * ds_, ds_)
    z = np.arange(0.0, 20.0 + 0.5 * dz_, dz_)
    S_, Z_ = np.meshgrid(s, z, indexing="ij")
    f = A.lnN_interpolator(s, z, _analytic_lnN(S_, Z_), kind)
    return np.abs(np.expm1(f(*pts) - _analytic_lnN(*pts))).max()


def test_T6_interpolation_convergence():
    rng = np.random.default_rng(0)
    pts = (rng.uniform(-500, 500, 3000), rng.uniform(1.0, 19.0, 3000))
    e = {k: [_interp_error(d, d / 100.0, k, pts) for d in (20.0, 10.0)] for k in ("cubic", "linear")}
    order = {k: np.log2(v[0] / v[1]) for k, v in e.items()}
    assert order["cubic"] >= 3.5, order
    assert 1.8 <= order["linear"] <= 2.2, order
    assert _interp_error(5.0, 0.02, "cubic", pts) < 1e-5                         # production grid


# ----------------------------------------------------------------------------------- T7 decomposition closure
def test_T7_decomposition_closure_analytic():
    k1, k2p, k3 = er.COEFFS["SW53"]
    s = np.linspace(-500, 500, 101)
    p = lambda x: 500.0 * (1 + 0.01 * np.sin(x / 200.0))           # noqa: E731
    T = lambda x: 260.0 + 2.0 * np.cos(x / 300.0)                  # noqa: E731
    e = lambda x: 3.0 * (1 + 0.2 * np.sin(x / 150.0 + 1.0))        # noqa: E731
    h = 1e-20
    N = lambda x: k1 * p(x) / T(x) + k2p * e(x) / T(x) + k3 * e(x) / T(x) ** 2  # noqa: E731
    dN = N(s + 1j * h).imag / h                                    # complex step: exact to round-off
    d = lambda f: f(s + 1j * h).imag / h                           # noqa: E731
    terms = A.decompose(p(s), T(s), e(s), d(p), d(T), d(e))
    assert np.abs(sum(terms.values()) - dN).max() < 1e-6 * np.abs(dN).max()


@need_era5
@need_p1
def test_T7_decomposition_closure_real(real):
    pl = real["plane"]
    G = A.gradients(pl)
    t = A.decompose(pl.p.values, pl.T.values, pl.e.values, G["dp_ds"], G["dT_ds"], G["de_ds"])
    res = G["dN_ds"] - sum(t.values())
    for b, m in _band_masks(pl.z.values).items():
        ok = np.isfinite(res[:, m])
        rms_g = np.sqrt(np.mean(G["dN_ds"][:, m][ok] ** 2))
        assert np.sqrt(np.mean(res[:, m][ok] ** 2)) < 0.01 * rms_g, b


# ----------------------------------------------------------------------------------- T8 background
@need_era5
@need_p1
def test_T8_background_continuity_and_scale_height(real):
    pl = real["plane"]
    F, ds = real["F"], real["ds"]
    H = A.horizontal_columns(ds, F, pl.lat.values[::50], pl.lon.values[::50], real["t_s"], "bicubic")
    for j in range(pl.lat.values[::50].size):
        args = (H["h"][:, j], H["T"][:, j], H["q"][:, j], F["p"], H["valid"][:, j], H["hs"][j], H["ps"][j],
                H["Ts"][j], H["qs"][j])
        _, _, _, top = A.column_state(*args, np.array([10.0]))
        d = 1e-10
        p, T, q, _ = A.column_state(*args, np.array([top[0] - d, top[0] + d]))
        N = er.refractivity(p, T, er.vapour_pressure(q, p))
        assert abs(N[1] / N[0] - 1.0) < 1e-10 and abs(p[1] / p[0] - 1.0) < 1e-10
        pb, Tb, qb = A.background_state(np.array([top[0] + 1.0, top[0] + 3.0]), *top)
        slope = np.diff(np.log(pb))[0] / 2.0
        assert slope == pytest.approx(-er.G0 * 1000.0 / (er.R_D * er.virtual_temperature(top[2], top[3])), rel=1e-12)


@need_era5
@need_p1
def test_T8_model_top_convergence(real):
    from part1.src.forward_model import forward_alpha
    pl = real["plane"]
    j0 = int(np.argmin(np.abs(pl.s.values)))
    ha = np.array([3.0, 5.0, 10.0, 20.0, 30.0, 40.0, 45.0])
    a1 = forward_alpha(A.column_model(pl, j0, z_cut=A.Z_MODEL_TOP_KM), ha, R=pl.attrs["R_ref_km"])
    a2 = forward_alpha(A.column_model(pl, j0, z_cut=A.Z_MODEL_TOP_KM + 20.0), ha, R=pl.attrs["R_ref_km"])
    assert np.abs(a1 / a2 - 1.0).max() < 1e-3


# ----------------------------------------------------------------------------------- T9 coverage
@need_era5
@need_p1
def test_T9_ray_coverage(real):
    import era5_download as dl
    pl, g = real["plane"], real["geom"]
    j0 = int(np.argmin(np.abs(pl.s.values)))
    model = A.column_model(pl, j0)
    R = pl.attrs["R_ref_km"]
    z_end = float(pl.z_top_era5.max())
    s_max = max(R * A.ray_polar_angle(model, ha, z_end, R) for ha in np.arange(2.6, z_end - 0.05, 0.5))
    box = P.in_box_distance(g, dl.AREA)
    assert s_max <= min(box["forward"], box["backward"]) - 55.0, (s_max, box)


# ----------------------------------------------------------------------------------- T10 terrain mask
@need_era5
@need_p1
def test_T10_terrain_mask(real):
    pl = real["plane"]
    z = pl.z.values
    for j in range(pl.s.size):
        zs = float(pl.z_surface[j])
        fin = np.isfinite(pl.N.values[j])
        far = np.abs(z - zs) > 1e-9
        assert np.array_equal(fin[far], (z >= zs)[far]), j


# ----------------------------------------------------------------------------------- T11 field validation
@need_era5
def test_T11_meteorological_validation():
    ds = C.load_era5(ERA5_DIR)
    F = C.derived_fields(ds)
    res = np.concatenate([A.thickness_residual_pct(F, it)[0].ravel() for it in (1, 2)])   # 23 and 00 UTC
    res = np.abs(res[np.isfinite(res)])
    assert np.median(res) < 0.1 and res.max() < 3.0, (np.median(res), res.max())
    for it in (1, 2):
        valid = F["p"][:, None, None] < F["ps"][it][None]
        rh = A.relative_humidity_pct(F["T"][it], F["q"][it], F["p"][:, None, None] * np.ones_like(F["T"][it]))
        assert np.nanmax(np.where(valid, rh, np.nan)) <= 110.0
        assert F["T"][it][valid].min() > 150.0 and F["T"][it][valid].max() < 330.0
        assert F["q"][it][valid].min() >= 0.0


@need_era5
@need_p1
def test_T11_plane_state_physical(real):
    pl = real["plane"]
    m = np.isfinite(pl.N.values)
    assert pl.T.values[m].min() > 150.0 and pl.T.values[m].max() < 330.0
    assert pl.q.values[m].min() > 0.0 and pl.N.values[m].min() > 0.0


# ----------------------------------------------------------------------------------- L137 table
def test_l137_table_consistency():
    t = pd.read_csv(PART / "the project notes", comment="#")
    assert len(t) == 138 and t.n.tolist() == list(range(138))
    # p_half = a + b sp with sp = 1013.25 hPa; tolerance = printed precision of b (5e-7 x 1013.25 = 5.1e-4 hPa)
    assert np.abs(t.a_Pa / 100.0 + t.b * 1013.25 - t.ph_hPa).max() < 1e-3
    pf = 0.5 * (t.ph_hPa.values[1:] + t.ph_hPa.values[:-1])
    assert np.abs(pf - t.pf_hPa.values[1:]).max() < 1e-4
    assert np.all(np.diff(t.ph_hPa) > 0)


# ----------------------------------------------------------------------------------- added during (not pre-set)
def test_tabulated_profile_bending_floor():
    """TabulatedN (cubic spline of ln N, 20 m) + Part 1 forward_alpha reproduces the analytic exponential profile's
    bending to < 1e-8 relative: the numerical floor below the E3/E4 and background comparisons (measured ~1e-13 at
    3-45 km). Added after a piecewise-linear ln N gave ~6e-4 quadrature noise."""
    from part1.src.forward_model import forward_alpha, ExponentialN
    ex = ExponentialN()
    z = np.arange(0.0, 160.0001, 0.02)
    tab = A.TabulatedN(z, ex.N(z), tail=lambda zz: (float(ex.N(zz)), float(-ex.N(zz) / ex.H)))
    ha = np.array([3.0, 10.0, 30.0, 45.0])
    assert np.abs(forward_alpha(tab, ha, R=6366.2196) / forward_alpha(ex, ha, R=6366.2196) - 1.0).max() < 1e-8


def test_tabulated_profile_does_not_overshoot_kinks():
    """A profile with a slope jump at a node (kinked ln N): the TabulatedN gradient stays within the range of the
    neighbouring secant slopes."""
    z = np.arange(0.0, 5.0001, 0.02)
    lnN = np.log(350.0) - np.where(z < 0.6, z / 8.0, 0.6 / 8.0 + (z - 0.6) / 2.0)   # dlnN/dz: -0.125 -> -0.5 /km
    tab = A.TabulatedN(z, np.exp(lnN))
    zz = np.arange(0.01, 4.99, 0.001)
    slope = np.array([tab._N_dN(v)[1] / tab._N_dN(v)[0] for v in zz])
    assert slope.min() >= -0.5 - 1e-9 and slope.max() <= -0.125 + 1e-9
