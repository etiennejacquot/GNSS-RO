"""The synthetic truths must be right before they are used to judge the inversion.

Synthetic convention (also in src/forward_model.py): a sphere of radius
R_SYNTH = 6366.16 km with no geoid; h = r - R, a = R + h_a; km and rad.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import k0e

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import forward_model as fm  # noqa: E402


@pytest.mark.parametrize("h_a", [0.0, 10.0, 60.0, 200.0])
def test_bessel_identity(h_a):
    """int_a^inf e^{-x/H}/sqrt(x^2-a^2) dx = K0(a/H), checked with x = a cosh t (no singularity)."""
    z = (fm.R_SYNTH + h_a) / fm.H_SYNTH
    val, _ = quad(lambda t: np.exp(-z * (np.cosh(t) - 1.0)), 0.0, 30.0, epsabs=0, epsrel=1e-13, limit=200)
    assert val == pytest.approx(k0e(z), rel=1e-12)


def test_forward_model_reproduces_analytic_pair():
    """Forward model B (quadrature in r) on pair A (expressed in r) must give the closed-form alpha.

    Catches: wrong factor 2a, wrong sign, wrong singularity substitution, wrong tangent-point root.
    Measured agreement ~1e-14; tolerance 1e-10.
    """
    h = np.array([0.0, 2.0, 10.0, 30.0, 60.0, 100.0])
    got = fm.forward_alpha(fm.PairAInR(), h)
    np.testing.assert_allclose(got, fm.alpha_pair_a(h), rtol=1e-10)


def test_forward_model_b_matches_thin_atmosphere_limit():
    """High up (n - 1 << H/R), alpha -> 1e-6 N(h) sqrt(2 pi a / H) for N = N0 e^{-z/H} (independent
    asymptotic physics; next-order term ~ H/(8a) ~ 1.4e-4). Tolerance 1e-3."""
    h = np.array([50.0, 70.0, 90.0])
    got = fm.forward_alpha(fm.ExponentialN(), h)
    a = fm.R_SYNTH + h
    approx = 1e-6 * fm.N0_SYNTH * np.exp(-h / fm.H_SYNTH) * np.sqrt(2 * np.pi * a / fm.H_SYNTH)
    np.testing.assert_allclose(got, approx, rtol=1e-3)
    assert np.all(got > 0)  # bending towards the Earth for N decreasing with height
