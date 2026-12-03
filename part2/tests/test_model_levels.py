"""Part 2 tests: ERA5 model levels as a level source. Criteria T12-T16 were fixed in the project notes (commit
7861df5) before any code ran; T15's failure at 1-5 hPa was accepted after the result.

Analytic tests need no data; real-data tests skip if the raw files are absent. Functions are called through their
modules (ML.f, A.f) so tests/mutation_check.py m2b can patch them. Expected values are computed independently of the
code under test (explicit formulas and loops).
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
import era5_model_levels as ML  # noqa: E402
import era5_refractivity as er  # noqa: E402
import plane as P  # noqa: E402

ML_DIR = PART / "data/raw/era5_model_levels"
PLEV_DIR = PART / "data/raw/era5_plev"
need_ml = pytest.mark.skipif(not (ML_DIR / "MANIFEST.json").exists() or not (PLEV_DIR / "MANIFEST.json").exists(),
                             reason="ERA5 model-level or raw data absent")
RD, EPS = 287.0597, 287.0597 / 461.5250


def tv(T, q):                                       # independent of er.virtual_temperature
    return T * (1.0 + (1.0 / EPS - 1.0) * q)


def table():
    return ML.l137_table(PART / "the project notes")


# ----------------------------------------------------------------------------------- T12 inputs
@need_ml
def test_T12_inputs_match_manifest_grid_and_table():
    man = ML.verify_manifest(ML_DIR)
    assert len(man) == 4 and all(m["manifest_ok"] for m in man)
    ds, inv = ML.load_model_levels(ML_DIR)
    plev = C.load_era5(PLEV_DIR)
    assert ds.t.shape == (2, 137, 70, 83) and list(ds.level.values) == list(range(1, 138))
    assert np.array_equal(ds.latitude.values, plev.latitude.values)
    assert np.array_equal(ds.longitude.values, plev.longitude.values)
    assert np.array_equal(ML.plev_at_model_level_hours(plev, ds).valid_time.values, ds.valid_time.values)
    t = table()
    assert np.max(np.abs(inv["ab"]["a_Pa"] - t["a_Pa"])) <= 5.1e-7
    assert np.max(np.abs(inv["ab"]["b"] - t["b"])) <= 5.1e-7
    assert 150 < float(ds.t.min()) and float(ds.t.max()) < 330 and float(ds.q.min()) >= 0


# ------------------------------------------------------------------------------- T13 hybrid levels
def test_T13_hybrid_pressures():
    t = table()
    ps = np.array([[1013.25, 850.0], [700.0, 1001.3]])
    ph = ML.half_level_pressure(t["a_Pa"], t["b"], ps)
    assert ph.shape == (138, 2, 2)
    assert np.all(ph[0] == 0.0) and np.array_equal(ph[-1], ps)
    k = 80                                                    # one interior half level by hand
    assert np.allclose(ph[k], t["a_Pa"][k] / 100.0 + t["b"][k] * ps, rtol=0, atol=1e-12)
    for pairing in ("i", "iii"):
        pf = ML.full_level_pressure(ph, pairing)
        assert np.all(np.diff(pf, axis=0) > 0) and np.all(pf < ph[1:]) and np.all(pf > ph[:-1])
    # table pf at 1013.25 hPa; a + b ps carries b's printed precision
    assert np.allclose(ML.full_level_pressure(ph, "i")[:, 0, 0], t["pf_hPa"][1:], rtol=0, atol=5.1e-4)


def test_T13_alpha_and_pairing_by_hand():
    t = table()
    ph = ML.half_level_pressure(t["a_Pa"], t["b"], np.array(1005.0))
    al = ML.alpha_coefficients(ph)
    assert al[0] == pytest.approx(np.log(2.0), abs=1e-15)
    for k in (1, 40, 90, 136):                                # full-level index k between half levels k and k+1
        pa, pb = ph[k], ph[k + 1]
        assert al[k] == pytest.approx(1.0 - pa / (pb - pa) * np.log(pb / pa), rel=1e-13)
        assert ML.full_level_pressure(ph, "iii")[k] == pytest.approx(pb * np.exp(-(1.0 - pa / (pb - pa) * np.log(pb / pa))),
                                                                     rel=1e-13)
        assert ML.full_level_pressure(ph, "i")[k] == pytest.approx(0.5 * (pa + pb), rel=1e-15)
    # level 1: (iii) and (i) coincide (p* = p_half_1 / 2)
    assert ML.full_level_pressure(ph, "iii")[0] == pytest.approx(ML.full_level_pressure(ph, "i")[0], rel=1e-14)


# ------------------------------------------------------------------------------- T14 integration
@pytest.mark.parametrize("q0", [0.0, 0.004])
def test_T14_isothermal_column_exact(q0):
    """Isothermal column: Phi(p) = Phi_s + R_d T_v ln(ps/p) exactly, at half levels, (iii) full levels and any p."""
    t = table()
    ps, Ts, phis = np.array([1005.0]), 250.0, np.array([1234.0])
    ph = ML.half_level_pressure(t["a_Pa"], t["b"], ps)
    T, q = np.full((137, 1), Ts), np.full((137, 1), q0)
    phh, phf = ML.geopotential_levels(T, q, ph, phis)
    ex = lambda p: phis + RD * tv(Ts, q0) * np.log(ps / p)  # noqa: E731
    assert np.isnan(phh[0]).all()
    assert np.allclose(phh[1:], ex(ph[1:]), rtol=1e-12, atol=0)
    assert np.allclose(phf, ex(ML.full_level_pressure(ph, "iii")), rtol=1e-12, atol=0)
    pt = np.array([1000.0, 500.0, 100.0, 10.0, 1.0, 0.1])
    assert np.allclose(ML.geopotential_at_pressure(pt, T, q, ph, phh), ex(pt[:, None]), rtol=1e-12, atol=0)
    assert np.isnan(ML.geopotential_at_pressure(np.array([1006.0]), T, q, ph, phh)).all()   # below ground


def test_T14_layer_sum_matches_explicit_loop():
    """Varying T_v: every half level = surface + sum of the layer thicknesses below it (explicit upward loop)."""
    t = table()
    rng = np.random.default_rng(1)
    ps = np.array([980.0, 1010.0])
    T, q = 200.0 + 80.0 * rng.random((137, 2)), 1e-5 + 0.015 * rng.random((137, 2))
    phis = np.array([500.0, 0.0])
    ph = ML.half_level_pressure(t["a_Pa"], t["b"], ps)
    phh, phf = ML.geopotential_levels(T, q, ph, phis)
    for c in range(2):
        z = phis[c]
        assert phh[137, c] == z
        for k in range(136, 0, -1):                       # layer k lies between half levels k and k+1
            zb = z
            z += RD * tv(T[k, c], q[k, c]) * np.log(ph[k + 1, c] / ph[k, c])
            assert phh[k, c] == pytest.approx(z, rel=1e-13)
            pa, pb = ph[k, c], ph[k + 1, c]
            alpha = 1.0 - pa / (pb - pa) * np.log(pb / pa)
            assert phf[k, c] == pytest.approx(zb + alpha * RD * tv(T[k, c], q[k, c]), rel=1e-13)
        assert phf[0, c] == pytest.approx(z + np.log(2.0) * RD * tv(T[0, c], q[0, c]), rel=1e-13)


# ---------------------------------------------------------------------- T15 independent check (real)
@need_ml
def test_T15_geopotential_check_reproduced():
    """Pre-registered criterion holds at 1000-7 hPa and on the overall max; the accepted failure at 5-1 hPa
    is reproduced exactly as stored."""
    import model_levels_check as IC
    ds, inv = ML.load_model_levels(ML_DIR)
    plev = ML.plev_at_model_level_hours(C.load_era5(PLEV_DIR), ds)
    df, verdict = IC.geopotential_check(ds, inv["ab"], plev)
    ok = df[df.p_hPa >= 7.0]
    assert (ok.mean_dh_m.abs() <= 1.0).all() and (ok.rms_dh_m <= 2.0).all()
    assert verdict["overall_max_abs_dh_m"] <= 10.0
    stored = pd.read_csv(PART / "results/plane_l137_geopotential_check.csv")
    assert np.allclose(df.mean_dh_m, stored.mean_dh_m, rtol=1e-5, atol=1e-6)
    assert np.allclose(df.rms_dh_m, stored.rms_dh_m, rtol=1e-5, atol=1e-6)
    assert set(df.p_hPa[~(df.pass_mean & df.pass_rms)]) == {5.0, 3.0, 2.0, 1.0}


# ---------------------------------------------------------------------------- level source (real)
@need_ml
@pytest.mark.parametrize("pairing,rtol", [("i", 1e-12), ("iii", 1e-6)])
def test_level_source_pressures_and_columns(pairing, rtol):
    """horizontal_columns: model-level p from the interpolated ps equals interpolating p itself exactly for pairing (i)
    (linear in ps) and to rtol 1e-6 for (iii); all model levels
    valid (above ground); h, p monotonic in every column."""
    import era5_compare as M
    ds, F, plev, inv = ML.load_all(pairing, ml_dir=ML_DIR, plev_dir=PLEV_DIR)
    g = P.load_geometry(M.STAMP)
    s = np.array([-600.0, -5.0, 0.0, 300.0, 1000.0])
    lat, lon = P.column_positions(g, s)
    t_s = 1800.0
    H = A.horizontal_columns(ds, F, lat, lon, t_s)
    tg = np.array([0.0, 3600.0])
    p_direct = C.in_time(C.horizontal(F["p_full"], ds.latitude.values, ds.longitude.values, lat, lon, "bicubic"),
                         tg, np.full(s.size, t_s), "linear")
    assert np.allclose(H["p"], p_direct, rtol=rtol, atol=0)
    assert H["valid"].all()
    assert np.all(np.diff(H["p"], axis=0) > 0) and np.all(np.diff(H["h"], axis=0) < 0)
    assert np.all(H["hs"] < H["h"][-1])                      # surface node below the lowest model level


# --------------------------------------------------------------------------- T16 regression (real)
@need_ml
def test_T16_pressure_level_build_reproduces_m2():
    import era5_compare as M
    ds = C.load_era5(PLEV_DIR)
    F = C.derived_fields(ds)
    _, meta = M.load_obs()
    t_s = float(M.gps_to_era5_seconds(meta["t_mid_gps"], ds))
    prof = pd.read_csv(PART / "results/plane_gradient_profile.csv")
    pl = A.build_plane(ds, F, P.load_geometry(M.STAMP), t_s, s=np.array([0.0]), z=prof.z_km.values)
    assert np.allclose(pl.N.values[0], prof.N_s0.values, rtol=6e-6, atol=0)


# ------------------------------------------------------------------- column model below the grid
def test_tabulated_profile_with_surface_duct():
    """A super-refractive lowest cell (as the L137 surface layer) must not break the tangent-point bracket; a normal
    profile keeps the linear continuation."""
    from part1.src.forward_model import forward_alpha
    z = np.round(np.arange(0.0, 60.0 + 1e-9, 0.02), 10)
    N = 320.0 * np.exp(-z / 7.0)
    Nd = N.copy()
    Nd[0] = N[1] + 9.0                                       # -450 N/km over the lowest 20 m
    m_dct, m_ok = A.TabulatedN(z, Nd), A.TabulatedN(z, N)
    assert m_dct._duct_below and not m_ok._duct_below
    assert m_dct.N(-1.0) < 2.0 * Nd[0]                       # bounded continuation below the grid
    a = forward_alpha(m_dct, np.array([3.0, 5.0]), R=6378.0)
    assert np.all(np.isfinite(a)) and np.all(a > 0)
    assert m_ok.N(-1.0) == pytest.approx(N[0] * np.exp(1.0 / 7.0), rel=1e-9)


@need_ml
def test_truncation_keeps_levels_aligned():
    """kmin = 14: h, T, q and p of the kept levels are those of levels 14-137 of the full set."""
    ds, ab = ML.load_model_levels(ML_DIR)
    plev = ML.plev_at_model_level_hours(C.load_era5(PLEV_DIR), ds)
    full = ML.derived_fields_ml(ds, ab["ab"], plev, "iii", 1)
    trunc = ML.derived_fields_ml(ds, ab["ab"], plev, "iii", 14)
    assert list(trunc["levels"]) == list(range(14, 138))
    for k in ("h", "T", "q", "p_full"):
        assert np.array_equal(trunc[k], full[k][:, 13:])
    ps = np.array([1000.0, 900.0])
    assert np.array_equal(trunc["p_of_ps"](ps), full["p_of_ps"](ps)[13:])
    assert np.array_equal(trunc["T"][:, 0], ds.t.values[:, 13])        # level 14 is GRIB level 14


def test_subsurface_tangent_point_is_detectable():
    """With the below-grid continuation a ray can have its tangent point under the grid; build_plane_l137.checked_alpha must
    refuse it."""
    import build_plane_l137 as MB
    z = np.round(np.arange(0.0, 60.0 + 1e-9, 0.02), 10)
    N = 320.0 * np.exp(-z / 7.0)
    N[0] = N[1] + 9.0
    m = A.TabulatedN(z, N)
    R = 6378.0
    assert A.tangent_height(m, 1.0, R) < m.z_bot
    with pytest.raises(ValueError, match="below the profile grid"):
        MB.checked_alpha(m, np.array([1.0]), R)
    assert np.isfinite(MB.checked_alpha(m, np.array([3.0]), R)).all()
