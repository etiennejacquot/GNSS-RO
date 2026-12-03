"""Tests for the CDAAC comparison pipeline (src/validate.py). Synthetic only; no CDAAC data needed."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import validate as v  # noqa: E402
from abel_inversion import refractive_to_geometric_height, refractivity  # noqa: E402
from forward_model import R_SYNTH, alpha_pair_a, lnn_pair_a  # noqa: E402


def test_interp_exact_for_exponential():
    """ln N linear in z (exponential N) is reproduced to round-off at arbitrary points between nodes."""
    z = np.linspace(0.0, 60.0, 301)
    N = 300 * np.exp(-z / 7.0)
    zq = np.array([0.013, 7.77, 33.3, 59.99])
    got, nfb = v.interp_to_height(z, N, zq)
    assert nfb == 0
    np.testing.assert_allclose(got, 300 * np.exp(-zq / 7.0), rtol=1e-13)


def test_interp_fallback_and_outside():
    z = np.array([0.0, 1.0, 2.0])
    N = np.array([1.0, -1.0, -2.0])
    got, nfb = v.interp_to_height(z, N, np.array([0.5, 1.5, 3.0]))
    assert nfb == 2
    np.testing.assert_allclose(got[:2], [0.0, -1.5])
    assert np.isnan(got[2])


def test_interp_rejects_nonmonotonic_height():
    with pytest.raises(ValueError):
        v.interp_to_height(np.array([0.0, 2.0, 1.0]), np.ones(3), np.array([0.5]))


def test_band_metrics_hand_computed():
    z = np.array([1.0, 2.0, 6.0, 7.0, 60.0, np.nan])
    x = np.array([1.0, -3.0, 2.0, np.nan, 5.0, 9.0])
    m = v.band_metrics(z, x).set_index("band")
    assert m.loc["0-5", "n"] == 2
    assert m.loc["0-5", "bias"] == pytest.approx(-1.0)
    assert m.loc["0-5", "mae"] == pytest.approx(2.0)
    assert m.loc["0-5", "rmse"] == pytest.approx(np.sqrt(5.0))
    assert m.loc["0-5", "maxabs"] == pytest.approx(3.0)
    assert m.loc["5-10", "n"] == 1  # NaN value dropped
    assert m.loc["50-60", "n"] == 1  # top edge included in the last band
    assert m.loc["10-15", "n"] == 0 and np.isnan(m.loc["10-15", "rmse"])


def _pair_a_obs(top=150.0, ref_top=60.0):
    """Fake atmPrf-like arrays from the analytic pair A: rows at impact heights h, MSL_alt = true tangent z."""
    h = np.round(np.arange(top, 0.0 - 1e-9, -0.02), 6)  # top -> bottom, like the files
    lnn = lnn_pair_a(h)  # row's tangent point has x = a, so h_x = h
    z = refractive_to_geometric_height(h, lnn, R_SYNTH)
    ref = np.where(z <= ref_top, refractivity(lnn), np.nan)
    return {"stamp": "SYN", "R": R_SYNTH, "h_imp": h, "alpha": alpha_pair_a(h), "msl": z, "ref": ref}


def test_end_to_end_pair_a():
    """Whole pipeline (inversion + height mapping + interpolation) on an analytic truth: |eps| <= 2e-6."""
    obs = _pair_a_obs()
    hf, af = v.finite_alpha(obs["h_imp"], obs["alpha"])
    d = v.compare(obs, hf, af, "a")
    assert d.attrs["n_fallback"] == 0
    below = d[d.z_km <= 20.0]
    assert len(below) > 900
    assert np.nanmax(np.abs(below.eps)) < 2e-6
    # dz = -(R + h) * d(ln n): with the discretization error 6.7e-7 * ln n(0) = 2e-10, R * 2e-10 = 1.3 mm
    assert np.nanmax(np.abs(d.dz_row_m)) < 2e-3
    assert np.nanmax(np.abs(d.dz_geom_m)) < 1e-6  # with the d(ln n) part removed, the geometry is exact


def test_end_to_end_detects_height_shift():
    """A 10 m error in CDAAC-side heights must appear as dz_row = -10 m and as eps ~ +dz/H."""
    obs = _pair_a_obs()
    obs["msl"] = obs["msl"] + 0.010
    hf, af = v.finite_alpha(obs["h_imp"], obs["alpha"])
    d = v.compare(obs, hf, af, "a")
    np.testing.assert_allclose(d.dz_row_m, -10.0, atol=2e-3)
    np.testing.assert_allclose(d.dz_geom_m, -10.0, atol=1e-6)  # the pure height error, isolated from d(ln n)
    k = (d.z_km > 5) & (d.z_km < 20)
    # our N evaluated 10 m higher: eps ~ -dz / H_z. Pair A is exponential in h_x (H = 7 km); z = h_x - (n-1) r and
    # (n-1) r shrinks upwards, so dz/dh_x = 1 + R N 1e-6 / H > 1 and H_z = 7 km x (1.01-1.1) over 5-20 km.
    assert np.all((d.eps[k] > -0.010 / 7.0) & (d.eps[k] < -0.010 / 8.0))


def test_variant_uses_only_bend_ang_and_is_continuous():
    obs = _pair_a_obs(top=80.0)
    hf, af = v.finite_alpha(obs["h_imp"], obs["alpha"])
    fit = v.fit_exponential(hf, af)
    obs2 = dict(obs, ref=obs["ref"] * 7.0, msl=obs["msl"] + 1.0)  # mutate CDAAC-side arrays
    fit2 = v.fit_exponential(*v.finite_alpha(obs2["h_imp"], obs2["alpha"]))
    assert fit == fit2
    for h_sw in (60.0, hf[-1]):
        hb, ab = v.build_variant(hf, af, h_sw, fit)
        assert np.all(np.diff(hb) > 0) and hb[-1] <= v.TAIL_TOP + 1e-9 and hb[-1] > v.TAIL_TOP - v.TAIL_STEP
        np.testing.assert_array_equal(ab[hb <= h_sw + 1e-9], af[hf <= h_sw + 1e-9])  # observations untouched
        j = np.searchsorted(hb, h_sw + 1e-9)
        assert abs(ab[j] / ab[j - 1] - 1) < 0.02  # analytic pair A is near-exponential: small step at the switch


def test_variant_fit_recovers_scale_height():
    h = np.arange(0.0, 80.0, 0.02)
    a = 2e-5 * np.exp(-(h - 50.0) / 6.5)
    fit = v.fit_exponential(h, a)
    assert fit["H_km"] == pytest.approx(6.5, rel=1e-6) and fit["A_rad"] == pytest.approx(2e-5, rel=1e-6)


def test_finite_alpha_rejects_interior_gap():
    a = np.ones(10)
    a[5] = np.nan
    with pytest.raises(ValueError):
        v.finite_alpha(np.arange(10.0), a)


def test_signature_discriminates_error_types():
    """Constant d(ln n) (difference from far above) vs constant eps (height/radius error) are told apart."""
    import pandas as pd
    z = np.arange(0.0, 20.0, 0.02)
    N = 300 * np.exp(-z / 7.0)
    for dN, key, other in ((np.full_like(N, 4e-3), "R2_const_dlnn", "R2_const_eps"),
                           (-1e-4 * N, "R2_const_eps", "R2_const_dlnn")):
        d = pd.DataFrame({"z_km": z, "N_cdaac": N, "dN": dN, "eps": dN / N})
        s = v.signature(d)
        cv_small, cv_big = ("dlnn_cv", "eps_cv") if key == "R2_const_dlnn" else ("eps_cv", "dlnn_cv")
        assert s[cv_small] < 1e-3 * s[cv_big] + 1e-12 and s[cv_big] > 0.5
        # N and a constant are both positive, so the wrong one-term model still reaches an uncentered R^2 of
        # ~0.6 by correlation alone; discrimination = the right model ~1, the wrong one near that baseline.
        assert s[key] > 0.999 and s[other] < 0.7
