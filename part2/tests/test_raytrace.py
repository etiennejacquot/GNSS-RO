"""Part 2: 2D ray tracer tests (fast versions of T17-T25; full runs in src/raytrace_validate.py). Criteria as fixed in
the project notes before any code; T22 needs fine grids (~0.5 GB) and runs only in raytrace_validate.
The pre-registered T25 terrain sub-criterion FAILS and is kept here as a strict xfail; T19b and the
representation test were added after the review (labelled)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import raytrace2d as RT  # noqa: E402
import raytrace_validate as V  # noqa: E402

R = 6366.219618177473                      # G11 R_ref (rfict + rgeoid), as stored in the plane files
ZT = np.array([1.0, 2.0, 5.0, 12.0, 30.0, 55.0])
L137 = Path(__file__).resolve().parents[1] / "data/processed/plane_G11_L137.nc"
need_plane = pytest.mark.skipif(not L137.exists(), reason="processed L137 plane not built (src/build_plane_l137.py)")


@pytest.fixture(scope="module")
def plane():
    return V.load_plane("L137")


@pytest.fixture(scope="module")
def field(plane):
    return RT.Field2D.from_plane(plane)


def test_t17_constant_index_gives_straight_rays():
    r = V.t17_constant(R, ZT)
    assert r["flags"] == 0
    assert r["max_abs_alpha_rad"] <= 1e-12
    assert r["max_path_cross_dev_km"] <= 1e-8 and r["max_path_along_dev_km"] <= 1e-8
    assert r["max_abs_aT_minus_at_km"] <= 1e-9 and r["max_abs_aR_minus_at_km"] <= 1e-9


def test_t18a_t24_exponential_matches_part1_and_conserves_a():
    r = V.t18a_exponential(R, ZT)
    assert r["flags"] == 0
    assert r["max_rel_alpha"] <= 1e-7
    assert r["max_da_along_ray_km"] <= 1e-8


@need_plane
def test_t18b_t24_spherical_era5_column(plane):
    df = V.t18b_spherical_era5(plane, np.array([1.0, 1.5, 2.5, 4.0, 8.0, 20.0, 45.0]))
    assert (df["flags"] == 0).all()
    assert np.abs(df.rel_diff).max() <= 2e-5
    assert df.max_da_along_ray_km.max() <= 2e-5


@need_plane
def test_t18c_columns_equal_column_model(plane):
    r = V.t18c_columns(plane, cols=(0, 250, 433))
    assert r["max_rel_lnn"] <= 1e-12 and r["max_rel_dlnn_dz"] <= 1e-12


def test_t19_displaced_centre():
    r = V.t19_displaced(R, ZT)
    assert r["flags"] == 0
    assert r["analytic_max_rel"] <= 1e-6
    assert r["gridded_max_rel"] <= 1e-4


def test_horizontal_gradient_of_the_grid_matches_analytic():
    """Representation check of d ln n/ds (Catmull-Rom weight derivatives): gridded vs analytic, structured field."""
    Nfun = V.structured(R)
    F = RT.Field2D.from_function(lambda S, Z: Nfun(S, Z)[0], R, V.S_GRID, V.zgrid(20.0), z_top=19.0)
    rng = np.random.default_rng(3)
    s, z = rng.uniform(-1000, 1000, 400), rng.uniform(0.5, 15.0, 400)
    _, gz, gs, _ = F.eval(s, z)
    _, ga_z, ga_s, _ = RT.AnalyticField(Nfun, R, z_top=19.0).eval(s, z)
    assert np.max(np.abs(gs - ga_s)) <= 0.02 * np.max(np.abs(ga_s))
    assert np.max(np.abs(gz - ga_z)) <= 0.02 * np.max(np.abs(ga_z))


@need_plane
def test_t20_reverse_tracing(field):
    r = V.t20_reverse(field, np.array([1.0, 3.0, 10.0, 40.0]))
    assert r["max_rel_alpha"] <= 1e-7 and r["max_abs_exit_a_km"] <= 1e-6


@need_plane
def test_t21_step_convergence(field):
    z = np.array([1.0, 1.6, 2.2, 3.0, 6.0, 15.0, 40.0])
    a, b = RT.trace_plane(field, z, 0.25), RT.trace_plane(field, z, 0.125)
    assert (a["flags"] == 0).all() and (b["flags"] == 0).all()
    assert np.max(np.abs(a["alpha"] / b["alpha"] - 1)) <= 2e-5
    assert max(np.max(np.abs(a["a_T"] - b["a_T"])), np.max(np.abs(a["a_R"] - b["a_R"]))) <= 1e-4


@need_plane
def test_t23_domain_boundaries(plane, field):
    z = np.array([1.0, 2.0, 10.0, 45.0])
    base = RT.trace_plane(field, z)
    r = V.t23_domain(plane, base)
    assert r["ztop140_max_rel_le45"] <= 1e-5 and r["smax1000_max_rel"] <= 1e-6


def test_t25_duct_flags_match_theory():
    r = V.t25_flags(R)
    assert r["mismatch_no_tangent"] == 0 and r["mismatch_trapped"] == 0
    assert r["n_no_tangent"] > 0 and r["n_trapped"] > 0
    assert r["finite_alpha_on_flagged"] == 0
    assert r["terrain_none_flagged_ge_0.6km"]
    assert r["surface_flag_all_le_0.3km"]          # diagnosed property (post hoc), not the pre-registered criterion


@pytest.mark.xfail(strict=True, reason="pre-registered T25 terrain criterion fails: rays NEAR_SURFACE at launch are "
                                       "not traced, so they cannot carry TERRAIN")
def test_t25_terrain_preregistered():
    assert V.t25_flags(R)["terrain_all_flagged_le_0.3km"]


def test_t19b_centre_invariant_conserved():
    """(Post review) the impact parameter about the displaced centre is conserved along every ray (checks the
    horizontal-gradient term, which fixes a_T and a_R)."""
    r = V.t19b_centre_invariant(R, ZT)
    assert r["flags"] == 0 and r["max_dev_km"] <= 1e-8


def test_monotone_mask_and_gate():
    z = np.arange(6.0)
    a = np.array([1.0, 2.0, 1.5, 3.0, 4.0, 5.0])        # ray 2 folds back below ray 1: both share a range
    ok = np.ones(6, bool)
    assert RT.monotone_mask(z, a, ok).tolist() == [True, False, False, True, True, True]
    res = {"z_t": z, "a_t": a + R, "alpha": np.full(6, 1e-3), "flags": np.zeros(6, int),
           "mono_a_t": RT.monotone_mask(z, a, ok), "R": R}
    with pytest.raises(ValueError, match="stop-gate"):
        RT.abel_input(res, "a_t", z_min=0.0, gate=True)
    h, al = RT.abel_input(res, "a_t", z_min=0.0, gate=False)    # Part 3 rule: excluded, not stopped,
    assert h.size == 3 and np.all(np.diff(h) > 0)               # and only the contiguous usable range from the top
    assert RT.lowest_usable(res, "a_t") == 3.0
