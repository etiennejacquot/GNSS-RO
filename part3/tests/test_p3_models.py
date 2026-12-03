"""Part 3 tests: linearised bending correction vs the 2D tracer, splits, leakage, ablation shuffle, July guard."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import p3_common as K  # noqa: E402
import p3_cv as CV  # noqa: E402
import p3_july as J  # noqa: E402
import p3_models as Mo  # noqa: E402
import p3_physcorr as PC  # noqa: E402

R = 6371.0
S = np.arange(-1200.0, 1200.0 + 1e-9, 5.0)
Z = np.round(np.arange(0.0, 120.0 + 1e-9, 0.02), 10)
ZT = np.arange(3.0, 30.0 + 1e-9, 0.25)
have_data = pytest.mark.skipif(not (K.PROC / "p3_train_profiles.csv.gz").exists(), reason=" dataset not built")


def n_exp(s, z):
    return 300.0 * np.exp(-z / 7.0)


def n_pert(amp):
    """Symmetric horizontal structure: N rises away from the tangent point on a 300 km scale, confined below ~15 km."""
    return lambda s, z: 300.0 * np.exp(-z / 7.0) * (1.0 + amp * (1.0 - np.exp(-0.5 * (s / 300.0) ** 2))
                                                     * np.exp(-0.5 * (z / 8.0) ** 2))


@pytest.fixture(scope="module")
def sph():
    F0 = K.RT.Field2D.from_function(n_exp, R, S, Z)
    res, path = PC.trace_with_path(F0, ZT)
    return F0, res, path


def test_dalpha_lin_zero_for_spherical_background(sph):
    F0, res, path = sph
    da, dL = PC.dalpha_lin(res, path, F0)
    ok = np.isfinite(da)
    assert ok.sum() == ZT.size
    assert np.max(np.abs(dL[ok])) < 1e-15 and np.max(np.abs(da[ok])) < 1e-15   # round-off only


def test_dalpha_lin_matches_2d_tracer_at_fixed_mean_impact(sph):
    """First-order theory (Fermat) vs the RK4 2D tracer for a 1 % symmetric structure: d alpha at fixed
    a_mean = (a_T + a_R)/2 (the pairing the theory gives; the spherical ray family has symmetric endpoints)."""
    F0, res, path = sph
    F1 = K.RT.Field2D.from_function(n_pert(0.03), R, S, Z)
    da, _ = PC.dalpha_lin(res, path, F1)
    r1 = K.RT.trace_plane(F1, ZT)
    ok = K.RT.usable(r1, "a_mean")
    o = np.argsort(r1["a_mean"][ok])
    d2 = np.interp(res["a_t"], r1["a_mean"][ok][o], r1["alpha"][ok][o]) - res["alpha"]
    m = (ZT > 3.5) & (ZT < 29.5)
    rel = np.sqrt(np.mean((da[m] - d2[m]) ** 2)) / np.sqrt(np.mean(d2[m] ** 2))
    assert np.sqrt(np.mean(d2[m] ** 2)) > 1e-5          # the perturbation is resolved
    assert rel < 0.05, rel
    assert np.mean(np.sign(da[m]) == np.sign(d2[m])) > 0.95     # same sign ray by ray


def test_folds_have_no_overlap_and_respect_buffer():
    geo = K.case_geometries().set_index("geometry_id")
    for b, (tr, va) in Mo.folds().items():
        assert not (tr & va)
        for g in tr:
            for v in va:
                d = K.gc_km(geo.loc[g, "lat0"], geo.loc[g, "lon0"], geo.loc[v, "lat0"], geo.loc[v, "lon0"])
                assert d >= K.BUFFER_KM - 1e-6
    allval = set().union(*[va for _, va in Mo.folds().values()])
    assert allval == set(geo.index)                     # every geometry validated exactly once
    assert sum(len(va) for _, va in Mo.folds().values()) == len(geo)


def test_no_target_or_reference_columns_in_any_feature_set():
    for k in K.INDEX:
        for sp in CV.specs(k):
            if "fset" in sp:
                cols = Mo.features(sp["fset"], k)
                assert all(c.startswith(("xa_", "xb_")) for c in cols), cols
                assert not any(c.endswith(f"_{j}") for c in cols for j in K.INDEX if j != k and c.startswith("xa_l"))
                if sp["family"] == "ridge":
                    assert len(cols) <= 10                   # cap


@have_data
def test_shuffle_keeps_marginals_and_breaks_link():
    df, _ = Mo.load("train")
    for n in K.B_NAMES:
        for z, d in list(df.groupby("xa_z"))[::100]:
            a, b = np.sort(d[f"xb_{n}_own"].values), np.sort(d[f"xb_{n}_shuf"].values)
            assert np.array_equal(a[np.isfinite(a)], b[np.isfinite(b)])
    assert not np.allclose(df.xb_gsym_own.values, df.xb_gsym_shuf.values)


@have_data
def test_corrected_error_definitions():
    df, _ = Mo.load("train")
    y = df.y_eps_at.values
    e = Mo.corrected_error(df, {"family": "ridge"}, np.nan_to_num(y), "at")
    assert np.nanmax(np.abs(e)) < 1e-15                  # perfect prediction -> zero error
    ep = Mo.corrected_error(df, {"family": "phys", "variant": "own"}, None, "at")
    fin = np.isfinite(y)
    assert np.isfinite(ep[fin]).all()                     # failures fall back to the uncorrected error
    nofix = ~np.isfinite(df.y_phys_own_at.values) & fin
    assert np.array_equal(ep[nofix], y[nofix])


@have_data
def test_cv_predicts_each_case_out_of_fold():
    df, _ = Mo.load("train")
    p = Mo.cv_predict(df, {"family": "const"})
    assert np.isfinite(p).all()
    # const per fold equals the mean of that fold's training rows only
    f = Mo.folds()["C"]
    tr = Mo.fit_rows(df[df.geometry_id.isin(f[0])])
    va = df.geometry_id.isin(f[1]).values & Mo.in_fit_range(df)
    assert np.allclose(p[va], tr.y_eps_at.mean())


def test_july_guard_refuses(monkeypatch):
    monkeypatch.setattr(J, "OUT", K.RES / "p3_folds.csv")             # exists -> "already evaluated"
    with pytest.raises(SystemExit, match="already been evaluated"):
        J.guard()
    monkeypatch.setattr(J, "OUT", K.RES / "does_not_exist.csv")
    monkeypatch.setattr(Mo, "FROZEN", K.RES / "no_frozen_config.json")
    with pytest.raises(SystemExit, match="no frozen configuration"):
        J.guard()


def test_corrected_retrieval_removes_most_of_the_error(sph):
    """End to end: Abel(alpha_2D - d alpha_lin) at a_mean is much closer to the spherical
    retrieval of the tangent column than the uncorrected Abel(alpha_2D). Catches a sign flip or a wrong
    interpolation in corrected_eps."""
    F0, res, path = sph
    F1 = K.RT.Field2D.from_function(n_pert(0.03), R, S, Z)
    da, _ = PC.dalpha_lin(res, path, F1)
    r1 = K.RT.trace_plane(F1, ZT)
    eps_c, n_nc, err = PC.corrected_eps(r1, res, da, F1, "a_mean")
    assert err == "" and n_nc == 0
    _, _, z, N = K.retrieve(r1, "a_mean")
    eps_u = K.SE.eps_on_grid(z, N, K.SE.field_N(F1, np.zeros_like(z), z))
    _, _, z0, N0 = K.retrieve(res, "a_mean")
    eps_s = K.SE.eps_on_grid(z0, N0, K.SE.field_N(F0, np.zeros_like(z0), z0))   # same top truncation, no 2D
    m = (K.Z_OUT >= 4) & (K.Z_OUT <= 20) & np.isfinite(eps_c) & np.isfinite(eps_u) & np.isfinite(eps_s)
    ru = np.sqrt(np.mean((eps_u[m] - eps_s[m]) ** 2))
    rc = np.sqrt(np.mean((eps_c[m] - eps_s[m]) ** 2))
    assert ru > 1e-4 and rc < 0.1 * ru, (ru, rc)


def test_estimators_are_picklable():
    import io
    import joblib
    for fam, grid in Mo.GRIDS.items():
        joblib.dump(Mo.estimator(fam, grid[0]), io.BytesIO())
