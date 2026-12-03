"""Tests for src/abel_inversion.py. Each test names the implementation errors it is designed to catch.

Tolerances come from the a priori error estimate of the piecewise-linear rule, (da/H)^2/12 = 6.8e-7
for da = 20 m, H = 7 km (measured: 6.7e-7). The 1e-5 tolerance is ~15x above that, but far below the
error of an O(da) scheme (~3e-3) or an O(sqrt(da)) scheme (~5e-2), so such errors cannot pass.
Synthetic convention: sphere of radius R_SYNTH, no geoid, h = r - R, a = R + h_a (src/forward_model.py).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import abel_inversion as ai  # noqa: E402
import forward_model as fm  # noqa: E402

R = fm.R_SYNTH
H_EVAL = np.arange(0.0, 60.0 + 1e-9, 5.0)


def grid(top, da):
    return da * np.arange(0, int(round(top / da)) + 1)


def rel_err_pair_a(da, top=250.0, h_out=H_EVAL):
    h = grid(top, da)
    hx, lnn = ai.abel_invert(h, fm.alpha_pair_a(h), R, h_out)
    return np.expm1(lnn) / np.expm1(fm.lnn_pair_a(hx)) - 1


@pytest.fixture(scope="module")
def pair_b():
    h = grid(200.0, 0.02)
    return h, fm.forward_alpha(fm.ExponentialN(), h)


# ------------------------------------------------------------------------------------ accuracy
def test_pair_a_accuracy():
    """Analytic Bessel pair. Catches: missing 1/pi or factor 2, flipped sign, swapped arccosh/sqrt
    terms, km/m mixing inside the kernel."""
    err = rel_err_pair_a(0.02)
    assert np.max(np.abs(err)) < 1e-5


def test_convergence_order_is_two():
    """Fitted order of max|dN/N| vs da must be 2. Catches: the singular first segment skipped, capped
    or trapezoided (order ~0.5), wrong segment slope term (order ~1)."""
    das = np.array([0.2, 0.1, 0.05, 0.02, 0.01])
    errs = [np.max(np.abs(rel_err_pair_a(d))) for d in das]
    slope = np.polyfit(np.log(das), np.log(errs), 1)[0]
    assert 1.8 < slope < 2.2, slope


def test_nonuniform_grid():
    """A jittered grid (+-40 % around 20 m) must be as accurate: catches code assuming uniform spacing."""
    rng = np.random.default_rng(1)
    h = np.concatenate(([0.0], np.cumsum(0.02 * (1 + 0.4 * rng.uniform(-1, 1, 12600)))))
    h = h[h <= 250.0]
    hx, lnn = ai.abel_invert(h, fm.alpha_pair_a(h), R, H_EVAL)
    assert np.max(np.abs(np.expm1(lnn) / np.expm1(fm.lnn_pair_a(hx)) - 1)) < 1e-5


def test_pair_b_round_trip_in_geometric_height(pair_b):
    """N = N0 exp(-z/H) defined in geometric height, alpha from the independent forward model.
    Compared at the retrieved geometric height z. Catches: wrong x -> z conversion (e.g. z = x - R gives
    ~50 % error), and errors shared with no analytic formula."""
    h, alpha = pair_b
    r = ai.invert_profile(h, alpha, R, H_EVAL)
    truth = fm.ExponentialN().N(r["z"])
    assert np.max(np.abs(r["N"] / truth - 1)) < 1e-5
    wrong = fm.ExponentialN().N(r["h_x"])  # what a forgotten r = x/n would compare against
    assert np.max(np.abs(r["N"] / wrong - 1)) > 0.1


# ------------------------------------------------------------------------------------ boundary
def test_truncation_error_equals_missing_integral():
    """With alpha = 0 above a_top, the ln n deficit must equal (1/pi) int_{a_top}^inf alpha/sqrt(a^2-x^2) da,
    computed independently with quad on the analytic alpha. Catches tail bookkeeping and top-segment
    off-by-one errors.

    The deficit is taken between two inversions on the *same* 20 m grid (top 250 km minus top 60 km), so
    the O(da^2) discretization error below 60 km cancels. (A first version compared with the analytic
    truth instead; at 10 km the discretization error of ln n, 4.8e-11, is 0.4 % of the 1.1e-8 deficit, so
    that test failed for a reason unrelated to the tail.)
    Measured agreement 6.8e-7 = (da/H)^2/12 of the tail part; tolerance 1e-5."""
    top = 60.0
    h_full = grid(250.0, 0.02)
    h = h_full[h_full <= top + 1e-9]
    h_out = np.array([10.0, 30.0, 50.0])
    hx, lnn = ai.abel_invert(h, fm.alpha_pair_a(h), R, h_out)
    lnn_full = ai.abel_invert(h_full, fm.alpha_pair_a(h_full), R, h_out)[1]
    deficit = lnn_full - lnn
    for x_h, d in zip(hx, deficit):
        x = R + x_h

        def f(u):
            a = R + top + u
            return fm.alpha_pair_a(top + u) / np.sqrt((a - x) * (a + x))

        missing = quad(f, 0.0, 60 * fm.H_SYNTH, epsabs=0, epsrel=1e-12, limit=200)[0] / np.pi
        assert d == pytest.approx(missing, rel=1e-5)


def test_exponential_tail_reduces_truncation_error():
    """An exponential tail with the correct scale must cut the error at 50 km by >10x vs truncation."""
    top = 60.0
    h = grid(top, 0.02)
    a = fm.alpha_pair_a(h)
    H_loc = -0.02 / np.log(a[-1] / a[-2])
    he, ae = ai.extend_exponential(h, a, H_loc, h_max=200.0)
    assert np.all(np.diff(he) > 0) and he[-1] == pytest.approx(200.0, abs=0.02)
    h_out = np.array([50.0])
    truth = fm.lnn_pair_a(h_out)
    e_trunc = abs(ai.abel_invert(h, a, R, h_out)[1][0] / truth[0] - 1)
    e_tail = abs(ai.abel_invert(he, ae, R, h_out)[1][0] / truth[0] - 1)
    assert e_tail < e_trunc / 10


# ------------------------------------------------------------------------- linearity / negative alpha
def test_linearity_with_negative_samples():
    """ln n is linear in alpha. Adding a perturbation with negative values must change ln n by exactly
    the inversion of the perturbation. Catches hidden clipping or dropping of alpha <= 0."""
    h = grid(80.0, 0.02)
    a1 = fm.alpha_pair_a(h)
    rng = np.random.default_rng(0)
    a2 = np.where(h > 40, rng.normal(0, 2e-6, h.size), 0.0)  # makes alpha negative at many levels
    assert np.sum(a1 + a2 < 0) > 50
    h_out = np.arange(0.0, 79.0, 3.0)
    l1 = ai.abel_invert(h, a1, R, h_out)[1]
    l2 = ai.abel_invert(h, a2, R, h_out)[1]
    l12 = ai.abel_invert(h, a1 + a2, R, h_out)[1]
    np.testing.assert_allclose(l12, l1 + l2, rtol=0, atol=1e-15)


def test_input_order_irrelevant():
    """The COSMIC-2 files are top -> bottom; reversed input must give identical output."""
    h = grid(80.0, 0.02)
    a = fm.alpha_pair_a(h)
    h_out = np.arange(0.0, 79.0, 7.0)
    np.testing.assert_array_equal(ai.abel_invert(h, a, R, h_out)[1], ai.abel_invert(h[::-1], a[::-1], R, h_out)[1])


def test_native_grid_output():
    """Default output is on the input levels; the top level has ln n = 0 (nothing above it)."""
    h = grid(80.0, 0.02)[::-1]
    hx, lnn = ai.abel_invert(h, fm.alpha_pair_a(h), R)
    np.testing.assert_array_equal(hx, np.sort(h))
    assert lnn[-1] == 0.0 and np.all(lnn[:-1] > 0)


# ------------------------------------------------------------------------------------- guards
@pytest.mark.parametrize("bad", ["nan", "dup", "metres", "degrees", "R_metres", "out_of_range"])
def test_invalid_input_raises(bad):
    h = grid(80.0, 0.02)
    a = fm.alpha_pair_a(h)
    Rr, h_out = R, None
    if bad == "nan":
        a = a.copy()
        a[100] = np.nan
    elif bad == "dup":
        h = h.copy()
        h[101] = h[100]
    elif bad == "metres":
        h = h * 1000.0
    elif bad == "degrees":
        a = np.degrees(a)
    elif bad == "R_metres":
        Rr = R * 1000.0
    elif bad == "out_of_range":
        h_out = np.array([90.0])
    with pytest.raises(ValueError):
        ai.abel_invert(h, a, Rr, h_out)


# ------------------------------------------------------------------------------------- geometry
def test_reference_radius_enters_kernel_as_predicted():
    """Same (h, alpha) inverted with R + dR changes N by -dR/(2R): R enters through a + x ~ 2R.
    Catches radius/height confusion in the kernel. Also quantifies 6371 km vs rfict (~ -3.8e-4)."""
    h = grid(250.0, 0.02)
    a = fm.alpha_pair_a(h)
    l0 = ai.abel_invert(h, a, R, H_EVAL)[1]
    for dR in (0.061, 6371.0 - R):
        l1 = ai.abel_invert(h, a, R + dR, H_EVAL)[1]
        rel = np.median(ai.refractivity(l1) / ai.refractivity(l0) - 1)
        assert rel == pytest.approx(-dR / (2 * R), rel=0.2)


def test_geometric_height_formula():
    """z = x/n - R in height form agrees with the direct formula (computed here in extended precision)."""
    hx = np.array([0.0, 1.0, 10.0, 60.0])
    lnn = np.array([4e-4, 3e-4, 1e-4, 1e-7])
    z = ai.refractive_to_geometric_height(hx, lnn, R)
    direct = (np.longdouble(R) + hx) / np.exp(np.longdouble(1) * lnn) - np.longdouble(R)
    np.testing.assert_allclose(z, direct.astype(float), rtol=0, atol=1e-9)
    assert np.all(z <= hx)  # n >= 1 puts the tangent point below its refractive radius


def test_reference_radius_conventions():
    attrs = {"rfict": 6366.158728177474, "rgeoid": 0.06089}
    assert ai.reference_radius(attrs, "rfict") == attrs["rfict"]
    assert ai.reference_radius(attrs, "rfict+rgeoid") == pytest.approx(6366.219618177474)
    with pytest.raises(ValueError):
        ai.reference_radius(attrs, "6371")
