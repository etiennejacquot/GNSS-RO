"""Part 3 tests: case rule, splits, feature definitions and the cross-part regression against Part 2."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import p3_common as K  # noqa: E402

G11_L137 = K.PART2 / "data/processed/plane_G11_L137.nc"
SE_PROF = K.PART2 / "results/symmetry_profiles.csv"
need_g11 = pytest.mark.skipif(not G11_L137.exists(), reason="Part 2 plane not built")


@pytest.fixture(scope="module")
def geo():
    return K.case_geometries()


def test_rule_is_deterministic_and_inside_inset_box(geo):
    assert len(geo) == 38 and len(set(zip(geo.lat0, geo.lon0))) == 17
    assert geo.geometry_id.is_unique
    stored = pd.read_csv(K.RES / "p3_cases_geometry.csv")
    assert stored.geometry_id.tolist() == geo.geometry_id.tolist()
    assert np.allclose(stored[["lat0", "lon0", "azim_deg", "s_half_km", "R_ref_km"]],
                       geo[["lat0", "lon0", "azim_deg", "s_half_km", "R_ref_km"]], rtol=0, atol=1e-6)
    for _, g in geo.iterrows():                       # independent re-check of the coverage condition
        la, lo = K.P.column_positions(K.geometry(g.lat0, g.lon0, g.azim_deg), np.linspace(-880, 880, 1761))
        N, W, S, E = K.AREA_INSET
        assert np.all((la <= N) & (la >= S) & (lo >= W) & (lo <= E))
        assert g.s_half_km >= 880 and g.s_half_km <= min(g.d_inset_fwd_km, g.d_inset_bwd_km)


def test_euler_radius():
    a, f = K.er.ROPP_A_KM, K.er.ROPP_F
    e2 = f * (2 - f)
    lat = -17.0
    s2 = np.sin(np.radians(lat)) ** 2
    M, Nn = a * (1 - e2) / (1 - e2 * s2) ** 1.5, a / np.sqrt(1 - e2 * s2)
    assert np.isclose(K.euler_radius_km(lat, 0.0), M, rtol=1e-14)
    assert np.isclose(K.euler_radius_km(lat, 90.0), Nn, rtol=1e-14)
    assert np.isclose(K.euler_radius_km(lat, 30.0), K.euler_radius_km(lat, 210.0), rtol=1e-14)


def test_folds_disjoint_and_buffered(geo):
    fo = K.folds(geo)
    for b, d in fo.groupby("fold"):
        val = geo[geo.geometry_id.isin(d[d.role == "val"].geometry_id)]
        tr = geo[geo.geometry_id.isin(d[d.role == "train"].geometry_id)]
        assert set(val.geometry_id).isdisjoint(tr.geometry_id)
        assert (val.block == b).all() and len(val) > 0 and len(tr) > 0
        for _, t in tr.iterrows():
            assert min(K.gc_km(t.lat0, t.lon0, v.lat0, v.lon0) for _, v in val.iterrows()) >= K.BUFFER_KM
    # all azimuths at one reference point share a block
    assert (geo.groupby(["lat0", "lon0"]).block.nunique() == 1).all()


def test_feature_lists_have_no_target_or_truth():
    for c in K.FEATURES_A + K.FEATURES_B:
        assert c.startswith(("xa_", "xb_")), c
    assert not set(K.FEATURES_A + K.FEATURES_B) & set(K.TARGETS + K.REFS + K.META)
    assert len(set(K.PROFILE_COLUMNS)) == len(K.PROFILE_COLUMNS)


def _uniform_field(scale=1.0, R=6371.0):
    s = np.arange(-600.0, 600.1, 5.0)
    z = np.round(np.arange(0.0, 60.0 + 1e-9, 0.02), 10)
    return K.RT.Field2D.from_function(lambda S, Z: scale * 300.0 * np.exp(-Z / 7.5) * (1 + 0 * S), R, s, z)


def _structured_field(scale=1.0, R=6371.0):
    s = np.arange(-600.0, 600.1, 5.0)
    z = np.round(np.arange(0.0, 60.0 + 1e-9, 0.02), 10)
    f = lambda S, Z: scale * 300.0 * np.exp(-Z / 7.5) * (1 + 0.01 * np.tanh(S / 300) + 0.004 * (S / 300) ** 2)
    return K.RT.Field2D.from_function(f, R, s, z)


def test_b_features_zero_for_spherical_field():
    z = np.array([1.0, 3.0, 8.0, 20.0, 40.0])
    b = K.b_features(_uniform_field(), z)
    for n in K.B_NAMES:
        assert np.max(np.abs(b[n])) < 1e-9, n


def test_b_features_carry_no_absolute_N():
    """Scaling the whole field by 1.02 (absolute N) leaves every (B) feature unchanged (dimensionless ratios)."""
    z = np.array([1.0, 3.0, 8.0, 20.0])
    b1, b2 = K.b_features(_structured_field(1.0), z), K.b_features(_structured_field(1.02), z)
    for n in K.B_NAMES:
        assert np.allclose(b1[n], b2[n], rtol=1e-6, atol=1e-12), n
    assert np.max(np.abs(b1["b1s"])) > 1e-4 and np.max(np.abs(b1["gsym"])) > 1e-5   # non-trivial signal


def test_b_features_analytic_slope():
    """ln N = ln N0(z) + c s (pure gradient): b1 sigma = c sigma, b2 = 0, local slope = c."""
    c = 2e-5
    s = np.arange(-600.0, 600.1, 5.0)
    zg = np.round(np.arange(0.0, 60.0 + 1e-9, 0.02), 10)
    F = K.RT.Field2D.from_function(lambda S, Z: 300.0 * np.exp(-Z / 7.5 + c * S), 6371.0, s, zg)
    z = np.array([2.0, 10.0])
    b = K.b_features(F, z)
    assert np.allclose(b["b1s"], c * b["sigma_km"], rtol=1e-6)
    assert np.allclose(b["dlnNds"], c, rtol=1e-6)
    assert np.max(np.abs(b["b2s2"])) < 1e-9


def test_time_weights_select_exact_hour():
    tg = np.array([0.0, 3600.0])
    assert np.array_equal(K.A.C.time_weights(tg, np.array([0.0])), [[1.0, 0.0]])
    assert np.array_equal(K.A.C.time_weights(tg, np.array([3600.0])), [[0.0, 1.0]])


@need_g11
def test_z_grid_matches_l137_plane():
    pl = xr.open_dataset(G11_L137)
    assert np.array_equal(pl.z.values, K.Z_ML)


@need_g11
def test_smoothing_keeps_mask_and_uniform_columns():
    pl = xr.open_dataset(G11_L137).load()
    Fs = K.smoothed_field(pl)
    F1, _ = K.fields(pl)
    assert np.array_equal(Fs.z_valid, F1.z_valid)
    # smoothing a field that is uniform in s returns it
    pl2 = pl.copy(deep=True)
    for v in ("N", "T_top", "q_top", "lnp_top", "h_top", "z_top_era5", "z_surface", "lat"):
        pl2[v].values[:] = pl[v].values[pl.s.size // 2]
    Fu, Fsu = K.fields(pl2)[0], K.smoothed_field(pl2)
    z = np.array([1.0, 5.0, 30.0, 70.0])
    for s0 in (-300.0, 0.0, 400.0):
        assert np.allclose(K.SE.field_N(Fu, np.full(4, s0), z), K.SE.field_N(Fsu, np.full(4, s0), z), rtol=1e-12)


@need_g11
def test_cross_part_regression_sym_g11():
    """The Part 3 case computation on the stored G11 L137 plane reproduces Part 2 (lambda = 1, vs R0) for both
    indices (CSV rounding: 9 significant digits)."""
    pl = xr.open_dataset(G11_L137).load()
    F1, _ = K.fields(pl)
    res = K.RT.trace_plane(F1, K.SE.ray_grid())
    out = K.target_and_A(F1, res)
    sym = pd.read_csv(SE_PROF)
    sym = sym[(sym.plane == "L137") & (sym.run == "lam=1.0")]
    assert np.allclose(sym.z_km.values, K.Z_OUT)
    for k, idx in K.INDEX.items():
        ref = sym[f"eps_{idx}_R0"].values
        ok = np.isfinite(ref)
        assert np.array_equal(ok, np.isfinite(out[f"y_eps_{k}"]))
        assert np.max(np.abs(out[f"y_eps_{k}"][ok] - ref[ok])) < 1e-11 + 1e-8 * np.max(np.abs(ref[ok]))


def test_b_fit_is_joint_under_one_sided_terrain():
    """Reviewer ln N = ln N0(z) + c s^2 with terrain on one side (w asymmetric): b1 = 0, b2 sigma^2 = c sigma^2."""
    c = 2e-7
    s = np.arange(-600.0, 600.1, 5.0)
    zg = np.round(np.arange(0.0, 60.0 + 1e-9, 0.02), 10)
    zs = np.where(s < -100.0, 3.0, -np.inf)
    F = K.RT.Field2D.from_function(lambda S, Z: 300.0 * np.exp(-Z / 7.5 + c * S ** 2), 6371.0, s, zg,
                                   z_surface=zs)
    b = K.b_features(F, np.array([2.0, 5.0]))
    assert np.max(np.abs(b["b1s"])) < 1e-9
    assert np.allclose(b["b2s2"], c * b["sigma_km"] ** 2, rtol=1e-6)


def test_retrieval_start_rule():
    z = np.round(np.arange(0.0, 5.0, 0.02), 10)
    for zf in z[(z > 0.5) & (z < 3.0)]:
        res = {"z_t": z, "flags": np.where(z == zf, 1, 0)}
        st = K.retrieval_start(res)
        assert st == max(1.0, float(np.round(zf + 0.26, 10)))
        assert (z >= st).sum() == (z >= max(1.0, zf + 0.26 - 1e-9)).sum()   # the ray exactly 0.26 km above is kept
    assert K.retrieval_start({"z_t": z, "flags": np.zeros(z.size, int)}) == 1.0
