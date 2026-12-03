"""Part 2: tests of the matched-experiment machinery. The full runs and the floor gate are in
src/symmetry_experiment.py (results/symmetry_floor_gate.csv)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import symmetry_experiment as M  # noqa: E402
import raytrace2d as RT  # noqa: E402

R = 6366.219618177473
S = np.arange(-1250.0, 1250.0 + 1e-9, 5.0)
Z = np.round(np.arange(0.0, 160.0 + 1e-9, 0.02), 10)
L137 = Path(__file__).resolve().parents[1] / "data/processed/plane_G11_L137.nc"
need_plane = pytest.mark.skipif(not L137.exists(), reason="processed L137 plane not built (src/build_plane_l137.py)")


def toy_N(seed=0):
    rng = np.random.default_rng(seed)
    N0 = 300.0 * np.exp(-Z[:50] / 7.0)
    return N0[None, :] * (1.0 + 0.01 * rng.standard_normal((S.size, 50)))


def exp_field(fun):
    return RT.Field2D.from_function(lambda s, z: 300.0 * np.exp(-z / 7.0) * fun(s), R, S, Z)


# ------------------------------------------------------------------------------------------- fields
def test_n_lambda_limits_and_linearity():
    N = toy_N()
    j0 = M.centre_index(S)
    N0 = M.n_lambda(N, j0, 0.0)
    assert np.array_equal(N0, np.broadcast_to(N[j0], N.shape))        # lambda = 0: spherical, the s = 0 column
    np.testing.assert_allclose(M.n_lambda(N, j0, 1.0), N, rtol=1e-15)  # lambda = 1: the full field
    for lam in (0.25, 0.5, 0.75):
        Nl = M.n_lambda(N, j0, lam)
        assert np.array_equal(Nl[j0], N[j0])                            # tangent-point column fixed
        np.testing.assert_allclose(Nl - N0, lam * (N - N0), rtol=1e-12, atol=1e-12)


def test_sym_anti_decomposition():
    N = toy_N(1)
    j0 = M.centre_index(S)
    Ns, Na = M.sym_anti_fields(N, j0)
    np.testing.assert_allclose(Ns + Na - N[j0][None, :], N, rtol=1e-14)
    assert np.array_equal(Ns, Ns[::-1])                                 # symmetric about s = 0
    np.testing.assert_allclose(Na - N[j0], -(Na - N[j0])[::-1], atol=1e-12)
    assert np.array_equal(Na[j0], N[j0])


@need_plane
def test_lambda_fields_on_the_l137_plane():
    import xarray as xr
    pl = xr.open_dataset(L137).load()
    F = M.experiment_fields(pl, ["lam=0.0", "lam=1.0"])
    Fp = RT.Field2D.from_plane(pl)                                      # field (refactor must not change it)
    rng = np.random.default_rng(2)
    s, z = rng.uniform(-1200, 1200, 2000), rng.uniform(1.0, 119.0, 2000)
    a, b = F["lam=1.0"].eval(s, z), Fp.eval(s, z)
    for k in range(3):
        np.testing.assert_allclose(a[k], b[k], rtol=1e-13, atol=1e-18)
    l0 = F["lam=0.0"].eval(s, z)
    np.testing.assert_allclose(l0[0], Fp.eval(np.zeros_like(z), z)[0], rtol=1e-13)
    assert np.max(np.abs(l0[2])) < 1e-18                                # no horizontal gradient at lambda = 0 (round-off;
    #                                                                     d ln n/dz ~ 1e-5 /km)


# --------------------------------------------------------------------------------------- references
def test_references_of_a_spherical_field_are_the_column():
    F = exp_field(lambda s: 1.0 + 0.0 * s)
    z = np.array([1.0, 5.0, 20.0, 44.0])
    ref = M.references(F, z, np.array([-40.0, 0.0, 30.0, 90.0]))
    np.testing.assert_allclose(ref["R1"], ref["R0"], rtol=1e-13)
    np.testing.assert_allclose(ref["R2"], ref["R0"], rtol=1e-13)
    np.testing.assert_allclose(ref["sigma_km"], np.sqrt(R * 7.0), rtol=1e-9)     # H(z) = 7 km exactly


def test_footprint_mean_is_gaussian_weighted():
    c = 1e-7
    F = exp_field(lambda s: 1.0 + c * s * s)
    z = np.array([5.0, 20.0])
    ref = M.references(F, z, np.zeros(2))
    sig = np.sqrt(R * 7.0)
    # truncated-normal second moment on [-sigma, sigma]: sigma^2 (1 - 2 phi(1) / (2 Phi(1) - 1)) = 0.29113 sigma^2
    # (an unweighted mean over |s| <= sigma would give sigma^2 / 3)
    expect = 1.0 + c * sig ** 2 * (1.0 - 2 * 0.24197072451914337 / 0.6826894921370859)
    np.testing.assert_allclose(ref["R1"] / ref["R0"], expect, rtol=3e-5)
    w = M.footprint_weights(np.array([0.0, 0.5 * sig, 1.01 * sig]), sig)
    np.testing.assert_allclose(w, [1.0, np.exp(-0.125), 0.0])


def test_drift_reference():
    b = 1e-4
    F = exp_field(lambda s: 1.0 + b * s)
    z, sd = np.array([2.0, 10.0]), np.array([-40.0, 90.0])
    ref = M.references(F, z, sd)
    np.testing.assert_allclose(ref["R2"] / ref["R0"], 1.0 + b * sd, rtol=1e-12)


# ------------------------------------------------------------------------------------- error metrics
def test_relative_error_is_against_the_reference():
    assert M.rel_error(1.01, 1.0) == pytest.approx(0.01, rel=1e-12)
    assert M.rel_error(0.98, 1.0) == pytest.approx(-0.02, rel=1e-12)


def test_eps_interpolated_not_N():
    # the truth has a slope jump between retrieved points; a retrieval exact at its points has eps = 0 on the grid
    z_pts = np.array([19.9, 20.0, 20.1, 20.2])
    lnN = lambda z: np.where(z < 20.06, -0.197 * (z - 20.06), -0.171 * (z - 20.06)) + np.log(50.0)   # noqa: E731
    N_pts = np.exp(lnN(z_pts))
    e = M.eps_on_grid(z_pts, N_pts, N_pts, z_out=np.array([20.0, 20.05, 20.1]))
    np.testing.assert_allclose(e, 0.0, atol=1e-15)
    e2 = M.eps_on_grid(z_pts, N_pts * (1 + 1e-3 * z_pts), N_pts, z_out=np.array([20.05]))
    np.testing.assert_allclose(e2, 1e-3 * 20.05, rtol=1e-9)


def test_band_metrics_known_values():
    z = np.array([1.0, 1.5, 2.0, 3.0, 4.9, 50.0])
    e = np.array([1.0, -3.0, 2.0, 2.0, np.nan, 9.0])
    b = {r["band_km"]: r for r in M.band_metrics(z, e)}
    assert b["1-2"]["n"] == 2 and b["1-2"]["bias"] == -1.0 and b["1-2"]["maxabs"] == 3.0
    assert b["1-2"]["rms"] == pytest.approx(np.sqrt(5.0))
    assert b["2-5"]["n"] == 2 and b["2-5"]["rms"] == 2.0                  # NaN ignored; z = 50 outside all bands


def test_linearity_metric():
    lam = np.array(M.LAMBDAS)
    d = np.array([1e-3, -2e-3, 5e-4])
    nl, c21, _ = M.linearity(lam, lam[:, None] * d[None, :])
    assert nl < 1e-12 and c21 < 1e-12
    nl, c21, _ = M.linearity(lam, (lam + 0.5 * lam ** 2)[:, None] * d[None, :])
    # max_k |lam + 0.5 lam^2 - 1.5 lam| / 1.5 = 0.5 * 0.25 / 1.5 at lam = 0.5
    assert nl == pytest.approx(0.125 / 1.5, rel=1e-12)
    assert c21 == pytest.approx(0.5, rel=1e-10)


# ----------------------------------------------------------------------------------------- retrieval
def test_retrieve_uses_the_requested_index():
    F = exp_field(lambda s: 1.0 + 0.0 * s)
    zt = np.round(np.concatenate([np.arange(1.0, 60.0, 0.1), np.arange(60.0, 118.0 + 1e-9, 0.5)]), 10)
    res = RT.trace_plane(F, zt)
    res = dict(res)
    res["a_mean"] = res["a_mean"] + 0.01                                # shifted index: heights must move with it
    z_t, N_t = M.retrieve(res, "a_t")
    z_m, N_m = M.retrieve(res, "a_mean")
    np.testing.assert_allclose(z_m - z_t, 0.01, atol=2e-4)
    # spherical exponential, index a_t: N recovered to the floor bound
    N_true = 300.0 * np.exp(-z_t / 7.0)
    k = z_t <= 45.0
    assert np.max(np.abs(N_t[k] / N_true[k] - 1.0)) < M.FLOOR_MAX
