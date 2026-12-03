"""Part 2 tests: thermodynamics, heights, interpolation, collocation, request builder, data structure.

Synthetic tests need no data. Real-data tests skip if the raw files are absent.
Functions are always called through their module (er.f, C.f) so tests/mutation_check.py can patch them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

PART = Path(__file__).resolve().parents[1]
ROOT = PART.parent
sys.path.insert(0, str(PART / "src"))
import collocate as C  # noqa: E402
import era5_download as dl  # noqa: E402
import era5_refractivity as er  # noqa: E402

ERA5_DIR = PART / "data/raw/era5_plev"
P1_RAW = ROOT / "part1/data/raw/cosmic2_nrt_2024_001"
G11 = "C2E1.2024.001.00.01.G11"
need_era5 = pytest.mark.skipif(not (ERA5_DIR / "MANIFEST.json").exists(), reason="ERA5 raw data absent")
need_p1 = pytest.mark.skipif(not P1_RAW.exists(), reason="Part 1 raw data absent")


# ------------------------------------------------------------------------------------ refractivity
def test_refractivity_hand_values():
    # SW53 eq. (10): 77.6 p/T + 3.73e5 e/T^2
    assert er.refractivity(1000.0, 300.0, 0.0) == pytest.approx(77.6 * 1000 / 300, rel=1e-12)
    assert er.refractivity(1000.0, 300.0, 20.0) == pytest.approx(258.666666667 + 3.73e5 * 20 / 300 ** 2, rel=1e-10)
    # RU02 (Healy 2009 eq. 2.6), total-pressure form
    assert er.refractivity(1000.0, 300.0, 20.0, "RU02") == pytest.approx(
        77.6890 * 1000 / 300 - 6.3938 * 20 / 300 + 3.75463e5 * 20 / 300 ** 2, rel=1e-12)


def test_refractivity_wet_term_dominates_near_surface_tropics():
    # 1000 hPa, 300 K, e = 30 hPa: the wet term is ~45 % of the dry term (why humidity dominates low-level N)
    dry, tot = er.refractivity(1000, 300, 0), er.refractivity(1000, 300, 30)
    assert 0.40 < (tot - dry) / dry < 0.50


@pytest.mark.parametrize("bad", [dict(p=101325.0), dict(T=25.0)])
def test_unit_guards(bad):
    p, T = bad.get("p", 1000.0), bad.get("T", 290.0)
    with pytest.raises(ValueError):
        er.refractivity(p, T, 10.0)


def test_q_guard_rejects_g_per_kg():
    with pytest.raises(ValueError):
        er.vapour_pressure(15.0, 1000.0)


# ------------------------------------------------------------------------------------ humidity
def test_vapour_pressure_hand_value_and_limits():
    assert er.vapour_pressure(0.0, 1000.0) == 0.0
    eps = er.R_D / er.R_V
    assert er.vapour_pressure(0.02, 1000.0) == pytest.approx(0.02 * 1000 / (eps + (1 - eps) * 0.02), rel=1e-12)
    # small-q limit e ~ q p / eps
    assert er.vapour_pressure(1e-5, 500.0) == pytest.approx(1e-5 * 500 / eps, rel=1e-4)


def test_vapour_pressure_round_trip():
    q = np.array([1e-6, 1e-3, 0.01, 0.02])
    p = np.array([10.0, 300.0, 850.0, 1000.0])
    assert np.allclose(er.specific_humidity(er.vapour_pressure(q, p), p), q, rtol=1e-12)


def test_saturation_vapour_pressure_reference_points():
    # Tetens/IFS form: 6.1121 hPa at the triple point; ~23.4 hPa at 20 C, ~42.4 hPa at 30 C (standard tables)
    assert er.saturation_vapour_pressure(273.16) == pytest.approx(6.1121, rel=1e-12)
    assert er.saturation_vapour_pressure(293.15) == pytest.approx(23.39, rel=5e-3)
    assert er.saturation_vapour_pressure(303.15) == pytest.approx(42.45, rel=5e-3)


# ------------------------------------------------------------------------------------ heights
def test_geometric_height():
    assert er.geometric_height(0.0) == 0.0
    h = 30.0
    z = er.geometric_height(h)
    assert z - h == pytest.approx(h ** 2 / er.R_E_KM, rel=0.01)          # ~141 m at 30 km
    assert er.geopotential_from_geometric(z) == pytest.approx(h, rel=1e-13)
    assert er.geopotential_height_km(9806.65) == pytest.approx(1.0, rel=1e-15)


def test_ropp_constants_hand_values():
    """D1: Somigliana gravity and R_eff with the GRAS SAF Report 02 constants."""
    assert er.somigliana_gravity(0.0) == pytest.approx(9.7803253359, rel=1e-15)            # equator: g_e
    g90 = 9.7803253359 * (1 + 1.931853e-3) / np.sqrt(1 - 0.081819 ** 2)
    assert er.somigliana_gravity(90.0) == pytest.approx(g90, rel=1e-14)                     # ~9.8322 m s-2
    assert 9.832 < g90 < 9.8323
    assert er.ropp_effective_radius(0.0) == pytest.approx(6378.137 / (1 + 0.003352811 + 0.003449787), rel=1e-15)
    assert er.ropp_effective_radius(90.0) == pytest.approx(6378.137 / (1 + 0.003449787 - 0.003352811), rel=1e-15)
    # G11 latitude: g_s 0.22 % below g0, so levels sit higher than the constant-g0 formula puts them
    assert er.somigliana_gravity(-17.4) / er.G0 == pytest.approx(0.99779, abs=2e-5)
    assert er.geometric_height_ropp(30.0, -17.4) > er.geometric_height(30.0)
    assert er.geometric_height_ropp(0.0, -17.4) == 0.0


@pytest.mark.parametrize("lat", [-17.4, 0.0, 45.0, 80.0])
def test_ropp_conversion_is_the_geopotential_integral(lat):
    """GSR 02 Eq 1.1: h = (1/g0) int_0^z g dz' with g = g_s (R_eff/(R_eff+z'))^2; round trip with the inverse."""
    from scipy.integrate import quad
    gs, R = er.somigliana_gravity(lat), er.ropp_effective_radius(lat)
    for z in (1.0, 15.0, 45.0):
        h = quad(lambda x: gs * (R / (R + x)) ** 2, 0.0, z, epsabs=0, epsrel=1e-13)[0] / er.G0
        assert er.geopotential_from_geometric_ropp(z, lat) == pytest.approx(h, rel=1e-12)
        assert er.geometric_height_ropp(h, lat) == pytest.approx(z, rel=1e-12)


# ------------------------------------------------------------------------------------ interpolation
LAT = np.arange(-20.0, -14.9, 0.25)
LON = np.arange(145.0, 150.1, 0.25)


def test_bilinear_and_bicubic_exact_for_linear_field():
    LA, LO = np.meshgrid(LAT, LON, indexing="ij")
    f = (3.0 + 0.7 * LA - 1.3 * LO)[None]
    la, lo = np.array([-17.41, -15.02, -19.9]), np.array([148.38, 145.1, 149.97])
    for m in ("bilinear", "bicubic"):
        assert np.allclose(C.horizontal(f, LAT, LON, la, lo, m)[0], 3.0 + 0.7 * la - 1.3 * lo, rtol=1e-12)
    nn = C.horizontal(f, LAT, LON, np.array([-17.40]), np.array([148.40]), "nearest")[0, 0]
    assert nn == pytest.approx(3.0 + 0.7 * -17.5 - 1.3 * 148.5)


def test_horizontal_rejects_outside_domain():
    with pytest.raises(ValueError):
        C.horizontal(np.zeros((1, LAT.size, LON.size)), LAT, LON, np.array([-30.0]), np.array([148.0]))


def test_time_weights():
    tg = np.arange(5) * 3600.0
    t = np.array([100.0, 3600.0, 9000.0, 14000.0])
    for m in C.T_METHODS:
        assert np.allclose(C.time_weights(tg, t, m).sum(1), 1.0)
    vals = (2.0 + 1e-3 * tg)[:, None] * np.ones((1, t.size))
    assert np.allclose(C.in_time(vals, tg, t, "linear"), 2.0 + 1e-3 * t, rtol=1e-12)
    cub = (1 + 1e-4 * tg + 1e-8 * tg ** 2 - 1e-12 * tg ** 3)[:, None] * np.ones((1, t.size))
    assert np.allclose(C.in_time(cub, tg, t, "cubic"), 1 + 1e-4 * t + 1e-8 * t ** 2 - 1e-12 * t ** 3, rtol=1e-10)
    assert np.allclose(C.time_weights(tg, np.array([4000.0]), "nearest"), [[0, 1, 0, 0, 0]])


def test_vertical_loglin_exact_for_exponential_and_mask():
    zl = np.array([0.1, 1.0, 3.0, 7.0, 12.0, 20.0])[:, None]
    lnN = np.log(300.0) - zl / 7.0
    valid = np.ones_like(zl, dtype=bool)
    zo = np.array([2.2])
    out = C.vertical(zl, lnN, valid, np.array([0.0]), np.array([np.log(300.0)]), zo, "loglin")
    assert out[0] == pytest.approx(300.0 * np.exp(-2.2 / 7.0), rel=1e-12)
    # an underground level with a wrong value must not influence the result once masked
    bad = lnN.copy()
    bad[1] = np.log(5000.0)
    valid[1] = False
    out2 = C.vertical(zl, bad, valid, np.array([0.0]), np.array([np.log(300.0)]), zo, "loglin")
    assert out2[0] == pytest.approx(300.0 * np.exp(-2.2 / 7.0), rel=1e-12)
    # no extrapolation above the top level
    assert np.isnan(C.vertical(zl, lnN, np.ones_like(valid), np.array([0.0]), np.array([np.log(300.0)]),
                               np.array([25.0]))[0])


# ------------------------------------------------------------------------------------ end to end (synthetic)
def synthetic_ds(T0=250.0):
    """Dry isothermal atmosphere in each column (T varies with longitude), exact hypsometric geopotential."""
    lev = np.array([1000, 925, 850, 700, 500, 300, 200, 100, 50, 20, 10, 5, 2, 1], float)
    lat, lon = LAT, LON
    time = np.array(["2024-01-01T00", "2024-01-01T01"], dtype="datetime64[ns]")
    T = T0 + 0.5 * (lon - lon[0])                                     # [lon]
    H = er.R_D * T / er.G0 / 1000.0                                   # km
    h = H[None, :] * np.log(1013.25 / lev)[:, None]                   # [lev, lon]
    shp4 = (2, lev.size, lat.size, lon.size)
    shp3 = (2, lat.size, lon.size)
    Tt = np.broadcast_to(T[None, None, None, :], shp4).astype("f8")
    zz = np.broadcast_to((h * 1000 * er.G0)[None, :, None, :], shp4).astype("f8")
    ds = xr.Dataset({"t": (("valid_time", "pressure_level", "latitude", "longitude"), Tt, {"units": "K"}),
                     "q": (("valid_time", "pressure_level", "latitude", "longitude"), np.zeros(shp4)),
                     "z": (("valid_time", "pressure_level", "latitude", "longitude"), zz),
                     "zs": (("valid_time", "latitude", "longitude"), np.zeros(shp3)),
                     "sp": (("valid_time", "latitude", "longitude"), np.full(shp3, 101325.0)),
                     "t2m": (("valid_time", "latitude", "longitude"), np.broadcast_to(T[None, None, :], shp3).copy()),
                     "d2m": (("valid_time", "latitude", "longitude"), np.full(shp3, 150.0))},
                    coords={"valid_time": time, "pressure_level": lev, "latitude": lat, "longitude": lon})
    return ds


def test_collocation_recovers_analytic_field():
    ds = synthetic_ds()
    F = C.derived_fields(ds)
    lat = np.array([-17.4, -16.2, -18.9])
    lon = np.array([148.4, 146.1, 149.3])
    z = np.array([2.0, 10.0, 35.0])
    t = np.array([1800.0, 600.0, 3000.0])
    got = C.collocate(ds, F, lat, lon, z, t)                       # baseline: hypsometric + ROPP heights
    T = 250.0 + 0.5 * (lon - LON[0])
    H = er.R_D * T / er.G0 / 1000.0
    p = 1013.25 * np.exp(-er.geopotential_from_geometric_ropp(z, lat) / H)
    truth = 77.6 * p / T
    # isothermal columns: the hypsometric scheme is exact (ln p linear in h), bilinear exact in lon
    assert np.allclose(got, truth, rtol=1e-9)
    # the original log-linear-in-z scheme is exact in h, not z: error ~ curvature of h(z) between levels (< 1e-3)
    old = C.collocate(ds, F, lat, lon, z, t, vmethod="loglin", zmethod="ropp")
    assert np.allclose(old, truth, rtol=1e-3)


def test_destination_great_circle():
    la, lo = C.destination(0.0, 0.0, 90.0, np.array([0.0, 111.2]))
    assert la[0] == 0 and lo[0] == 0
    assert lo[1] == pytest.approx(111.2 / er.R_E_KM * 180 / np.pi, rel=1e-9) and abs(la[1]) < 1e-12


# ------------------------------------------------------------------------------------ request builder
@need_p1
def test_request_area_matches_domain_rule():
    import glob
    d = xr.open_dataset(glob.glob(str(P1_RAW / f"atmPrf_{G11}_*"))[0])
    assert dl.domain_for_event(d.Lat.values, d.Lon.values, d.MSL_alt.values) == dl.AREA


def test_requests_without_network():
    R = dl.requests()
    assert len(R) == 4
    assert {r[0] for r in R} == {"reanalysis-era5-pressure-levels", "reanalysis-era5-single-levels"}
    assert len(dl.LEVELS) == 37 and "1" in dl.LEVELS and "1000" in dl.LEVELS
    assert dl.size_estimate_mb()["total_MB"] < dl.BUDGET_MB
    assert all(r[1]["area"] == dl.AREA for r in R)


# ------------------------------------------------------------------------------------ real data
@need_era5
def test_era5_file_structure():
    ds = C.load_era5(ERA5_DIR)
    assert ds.sizes["valid_time"] == 5 and ds.sizes["pressure_level"] == 37
    assert np.all(np.diff(ds.latitude.values) > 0)
    assert set(ds.expver.values.tolist()) == {"0001"}            # final ERA5, not ERA5T
    assert float(ds.latitude.max()) == dl.AREA[0] and float(ds.longitude.min()) == dl.AREA[1]


@need_p1
def test_selection_rule_picks_g11():
    import select_event as sel
    df = sel.table()
    assert df[df.selected_gps].fileStamp.tolist() == [G11]
    assert df.selected_gps.equals(df.selected_utc)


@need_p1
def test_part1_reuse_reproduces_stored_retrieval():
    """N_ours used here (part1/results CSV) equals a fresh Part 1 Abel inversion via the shared import."""
    import glob
    from part1.src.abel_inversion import invert_profile, reference_radius
    d = xr.open_dataset(glob.glob(str(P1_RAW / f"atmPrf_{G11}_*"))[0])
    h = d.Impact_height.values.astype(float)
    a = d.Bend_ang.values.astype(float)
    ok = np.isfinite(h) & np.isfinite(a)
    o = np.argsort(h[ok])
    hs, as_ = h[ok][o], a[ok][o]
    r = invert_profile(hs, as_, reference_radius(d.attrs, "rfict+rgeoid"), hs)
    p1 = pd.read_csv(ROOT / "part1/results" / f"cdaac_comparison_{G11}.csv")
    p1 = p1[(p1.case == "a") & (p1.z_km <= 45.0)]
    keep = r["z"] <= 50.0                        # N > 0 there; above ~60 km truncation makes N <= 0 possible
    N_new = np.exp(np.interp(p1.z_km.values, r["z"][keep], np.log(r["N"][keep])))
    assert np.allclose(N_new, p1.N_ours.values, rtol=1e-6)


# ------------------------------------------------------------------------------------ review additions
def test_gps_to_era5_seconds_known_value():
    """2024-01-01T00:00:00 UTC = GPS 1388102418 s (16066 days * 86400 + 18 leap s)."""
    import era5_compare as M
    ds = xr.Dataset(coords={"valid_time": np.array(["2023-12-31T22:00"], dtype="datetime64[ns]")})
    assert M.gps_to_era5_seconds(1388102418.0, ds) == pytest.approx(7200.0, abs=1e-6)
    assert M.gps_to_era5_seconds(1388102327.0, ds) == pytest.approx(7200.0 - 91.0, abs=1e-6)


def realistic_column():
    """Tropical-like T(h): -6.5 K/km to 17 km, +1.5 K/km to 32 km, +2.8 K/km above; exact hypsometric p(h)."""
    from scipy.integrate import cumulative_trapezoid
    h = np.linspace(0.0, 50.0, 200001)
    T = np.where(h < 17, 300 - 6.5 * h, np.where(h < 32, 189.5 + 1.5 * (h - 17), 212 + 2.8 * (h - 32)))
    lnp = np.log(1013.25) - er.G0 / er.R_D * 1000.0 * cumulative_trapezoid(1.0 / T, h, initial=0.0)
    lev = np.array([float(x) for x in dl.LEVELS])[::-1]                       # 1000 -> 1 hPa
    hk = np.interp(-np.log(lev), -lnp, h)
    Tk = np.interp(hk, h, T)
    return h, T, lnp, lev, hk, Tk


def test_loglin_vertical_bias_on_non_isothermal_column_is_bounded():
    """Reviewer finding 2: ln N is not linear in z when T varies, so log-linear interpolation between ERA5
    levels is biased (high where T increases with height). This records the size on a realistic column so that a
    change of scheme or levels shows up: mean bias <= 0.25 % per band at 20-45 km, max <= 0.6 %."""
    h, T, lnp, lev, hk, Tk = realistic_column()
    z, zk = er.geometric_height(h), er.geometric_height(hk)
    Nk = er.refractivity(lev, Tk, 0.0)
    Ntrue = 77.6 * np.exp(lnp) / T
    m = (z >= 20.0) & (z <= 45.0)
    valid = np.ones((zk.size, 1), bool)
    got = np.array([C.vertical(zk[:, None], np.log(Nk)[:, None], valid, np.array([-1.0]), np.array([np.log(Nk[0])]),
                               np.array([zz]), "loglin")[0] for zz in z[m][::200]])
    r = 100.0 * (got / Ntrue[m][::200] - 1.0)
    assert 0.0 < r.mean() < 0.25
    assert np.abs(r).max() < 0.6


# ------------------------------------------------------------------------------------ D2 hypsometric
BANDS_KM = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 45)]


def _hyps_on_column(h, T, q, lnp, lev, hk, Tk, qk, every=50):
    """Hypsometric N on the 37 levels vs exact N, per band: dict band -> (mean %, max |%|)."""
    m = (h >= hk[0]) & (h <= 45.0)
    hs = h[m][::every]
    n = hs.size
    col = lambda a: np.repeat(np.asarray(a, float)[:, None], n, axis=1)
    got = C.vertical_hyps(col(hk), col(Tk), col(qk), lev, np.ones((lev.size, n), bool),
                          np.full(n, -1.0), np.full(n, 1100.0), np.full(n, 300.0), np.zeros(n), hs)
    p = np.exp(lnp[m][::every])
    truth = er.refractivity(p, T[m][::every], er.vapour_pressure(q[m][::every], p))
    r = 100.0 * (got / truth - 1.0)
    return {b: (r[(hs >= b[0]) & (hs < b[1])].mean(), np.abs(r[(hs >= b[0]) & (hs < b[1])]).max()) for b in BANDS_KM}


def test_hypsometric_validation_dry_column():
    """ criterion: per-band MEAN error < 0.05 % on the exact synthetic column, except the
    10-20 km band, a known resolution limit (tropopause kink between levels): regression bounds only there."""
    h, T, lnp, lev, hk, Tk = realistic_column()
    res = _hyps_on_column(h, T, np.zeros_like(h), lnp, lev, hk, Tk, np.zeros_like(hk))
    for b, (mean, mx) in res.items():
        if b == (10, 20):
            assert -0.25 < mean < 0.0 and mx < 1.8          # measured: mean -0.161 %, max 1.658 %
        else:
            assert abs(mean) < 0.05, (b, mean)
            assert mx < 0.05, (b, mx)                        # measured max 0.020 % (30-45 km)


def moist_column():
    """Exact moist hydrostatic column: q = 0.018 exp(-h/2.5 km), d ln p/dh = -g0/(R_d T_v)."""
    from scipy.integrate import cumulative_trapezoid
    h, T, _, lev, _, _ = realistic_column()
    q = 0.018 * np.exp(-h / 2.5)
    Tv = er.virtual_temperature(T, q)
    lnp = np.log(1013.25) - er.G0 / er.R_D * 1000.0 * cumulative_trapezoid(1.0 / Tv, h, initial=0.0)
    hk = np.interp(-np.log(lev), -lnp, h)
    return h, T, q, lnp, lev, hk, np.interp(hk, h, T), np.interp(hk, h, q)


def test_hypsometric_validation_moist_column():
    """Same criterion with water vapour (virtual temperature in the hydrostatic step, wet term in N)."""
    h, T, q, lnp, lev, hk, Tk, qk = moist_column()
    res = _hyps_on_column(h, T, q, lnp, lev, hk, Tk, qk)
    for b, (mean, mx) in res.items():
        if b != (10, 20):
            assert abs(mean) < 0.05, (b, mean)


def test_hyps_layer_endpoints_and_isothermal_limit():
    args = dict(h0=1.0, h1=3.0, lnp0=np.log(900.0), lnp1=np.log(700.0), T0=280.0, T1=270.0, q0=0.01, q1=0.005)
    for hh, pp, TT, qq in ((1.0, 900.0, 280.0, 0.01), (3.0, 700.0, 270.0, 0.005)):
        assert C.hyps_layer(hh, **args) == pytest.approx(er.refractivity(pp, TT, er.vapour_pressure(qq, pp)), rel=1e-12)
    iso = C.hyps_layer(2.0, 1.0, 3.0, np.log(900.0), np.log(700.0), 250.0, 250.0, 0.0, 0.0)
    assert iso == pytest.approx(77.6 * np.sqrt(900.0 * 700.0) / 250.0, rel=1e-12)


def _column_from(T, q, h=None):
    """Exact hydrostatic column (T_v) on the 37 ERA5 levels for arbitrary T(h), q(h)."""
    from scipy.integrate import cumulative_trapezoid
    h = np.linspace(0.0, 50.0, 200001) if h is None else h
    T, q = T(h), q(h)
    lnp = np.log(1013.25) - er.G0 / er.R_D * 1000.0 * cumulative_trapezoid(1.0 / er.virtual_temperature(T, q), h,
                                                                           initial=0.0)
    lev = np.array([float(x) for x in dl.LEVELS])[::-1]
    hk = np.interp(-np.log(lev), -lnp, h)
    return h, T, q, lnp, lev, hk, np.interp(hk, h, T), np.interp(hk, h, q)


def _softplus(x, w):
    return w * np.log1p(np.exp(x / w))


@pytest.mark.parametrize("name", ["smoothed_dry", "kinked_moist_layer"])
def test_hypsometric_validation_independent_columns(name):
    """Reviewer: columns whose T or q are NOT of the scheme's assumed form (T curved between levels;
    q with a Gaussian moist layer, not log-linear). Criterion as: per-band mean < 0.05 % except 10-20 km.
    Measured: smoothed 30-45 km mean -0.015 % (max 0.087 %); moist layer 0-5 km mean -0.039 % (max 0.60 %)."""
    if name == "smoothed_dry":
        col = _column_from(lambda h: 300 - 6.5 * h + 8.0 * _softplus(h - 17, 0.5) + 1.3 * _softplus(h - 32, 0.5),
                           lambda h: np.zeros_like(h))
    else:
        col = _column_from(lambda h: np.where(h < 17, 300 - 6.5 * h,
                                              np.where(h < 32, 189.5 + 1.5 * (h - 17), 212 + 2.8 * (h - 32))),
                           lambda h: 0.016 * np.exp(-h / 2.2) * (1 + 0.6 * np.exp(-0.5 * ((h - 3.0) / 0.6) ** 2)) + 3e-6)
    res = _hyps_on_column(*col)
    for b, (mean, mx) in res.items():
        if b == (10, 20):
            assert -0.25 < mean < 0.0 and mx < 1.8
        else:
            assert abs(mean) < 0.05, (b, mean)
