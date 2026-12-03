"""Synthetic truths for validating the Abel inversion.

Kept independent of ``abel_inversion.py``: nothing is imported from it.

A. Exact analytic Abel pair (no forward numerics)
   ln n(x) = k exp(-(x - R)/H)   (exponential in the refractive radius x)
   alpha(a) = -2a int_a^inf (d ln n/dx) / sqrt(x^2 - a^2) dx
            = (2 a k / H) e^{R/H} K0(a/H)            [int_a^inf e^{-x/H}/sqrt(x^2-a^2) dx = K0(a/H)]
            = (2 a k / H) k0e(a/H) exp(-(a - R)/H)   (k0e = exponentially scaled K0, avoids underflow)

B. Numerical forward model for a refractivity profile given in geometric height z = r - R
   alpha(a) = -2a int_{r0}^inf (d ln n/dr) / sqrt(n^2 r^2 - a^2) dr,   n(r0) r0 = a.
   Differences from the inverse: integration variable r (not a); the endpoint singularity is removed by
   the substitution r = r0 + s^2 (not by closed-form segments); adaptive Gauss-Kronrod quadrature
   (scipy.integrate.quad) on the exact analytic integrand (not piecewise-linear data). Valid only when
   x = n r increases monotonically with r (no super-refraction), which holds for the profiles used here.

Synthetic convention: a sphere of radius R with no geoid;
all heights are measured from it, h = r - R, and a = R + h_a. The same R is used in the inversion.
Units: km, rad.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import k0e

# Synthetic parameters (stated once, used by tests and experiments)
R_SYNTH = 6366.16      # km: rfict of C2E1.2024.001.00.01.G11, rounded; a representative local radius
N0_SYNTH = 300.0       # N-units at z = 0
H_SYNTH = 7.0          # km scale height
K_SYNTH = N0_SYNTH * 1e-6  # ln n amplitude for pair A (ln n(0) = 3e-4)


# ---------------------------------------------------------------------------- A: analytic pair
def lnn_pair_a(h_x, k: float = K_SYNTH, H: float = H_SYNTH):
    """ln n as a function of refractive-radius height h_x = x - R."""
    return k * np.exp(-np.asarray(h_x, dtype=np.float64) / H)


def alpha_pair_a(h_a, R: float = R_SYNTH, k: float = K_SYNTH, H: float = H_SYNTH):
    """Exact bending angle (rad) for pair A at impact heights h_a = a - R (km)."""
    h_a = np.asarray(h_a, dtype=np.float64)
    a = R + h_a
    return 2.0 * a * k / H * k0e(a / H) * np.exp(-h_a / H)


# ----------------------------------------------------------------------- B: numerical forward model
class ExponentialN:
    """N(z) = N0 exp(-z/H) in geometric height z = r - R (the standard test profile)."""

    def __init__(self, N0: float = N0_SYNTH, H: float = H_SYNTH):
        self.N0, self.H = N0, H

    def lnn(self, z):
        return np.log1p(1e-6 * self.N0 * np.exp(-np.asarray(z, dtype=np.float64) / self.H))

    def dlnn_dz(self, z):
        N = self.N0 * np.exp(-np.asarray(z, dtype=np.float64) / self.H)
        return -(1e-6 * N / self.H) / (1.0 + 1e-6 * N)

    def N(self, z):
        return self.N0 * np.exp(-np.asarray(z, dtype=np.float64) / self.H)


class PairAInR:
    """Pair A expressed as a function of geometric height, for validating the forward model itself.

    ln n is defined through x: ln n = k exp(-h_x/H). For a given z, h_x solves h_x = z + (R+z) expm1(ln n(h_x))
    (fixed point; contraction factor ~ k R / H ~ 0.27). d ln n/dz = (d ln n/dh_x) * dh_x/dz with
    dh_x/dz = n / (1 - (R+z) n dlnn/dh_x)  (from x = n r).
    """

    def __init__(self, R: float = R_SYNTH, k: float = K_SYNTH, H: float = H_SYNTH):
        self.R, self.k, self.H = R, k, H

    def h_x(self, z):
        hx = z
        for _ in range(200):
            new = z + (self.R + z) * np.expm1(self.k * np.exp(-hx / self.H))
            if abs(new - hx) < 1e-15 * max(1.0, abs(z)):
                return new
            hx = new
        return hx

    def lnn(self, z):
        return self.k * np.exp(-self.h_x(z) / self.H)

    def dlnn_dz(self, z):
        hx = self.h_x(z)
        l = self.k * np.exp(-hx / self.H)
        dl_dhx = -l / self.H
        n = np.exp(l)
        dhx_dz = n / (1.0 - (self.R + z) * n * dl_dhx)
        return dl_dhx * dhx_dz


def _tangent_height(model, h_a: float, R: float) -> float:
    """Solve n(r0) r0 = a for z0 = r0 - R, written in heights: z + (R+z) expm1(ln n(z)) = h_a."""
    f = lambda z: z + (R + z) * np.expm1(model.lnn(z)) - h_a  # noqa: E731
    lo = h_a - 5.0  # (n-1) r < 5 km for any terrestrial profile
    return brentq(f, lo, h_a, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=200)


def forward_alpha(model, h_a, R: float = R_SYNTH, z_inf_scale: float = 60.0) -> np.ndarray:
    """Bending angle (rad) at impact heights h_a (km) by quadrature in r with r = r0 + s^2.

    n^2 r^2 - a^2 = (n r - a)(n r + a); n r - a is evaluated as a height difference relative to the
    tangent point so that it does not lose precision near s = 0. Integration extends z_inf_scale scale
    heights above the tangent point (remaining contribution < e^-60).
    """
    out = np.empty(np.size(h_a))
    for i, ha in enumerate(np.atleast_1d(np.asarray(h_a, dtype=np.float64))):
        z0 = _tangent_height(model, ha, R)
        l0 = float(model.lnn(z0))
        a = (R + z0) * np.exp(l0)  # = R + ha up to the root tolerance; used consistently below

        def integrand(s):
            z = z0 + s * s
            l = float(model.lnn(z))
            # n r - a = (R+z) e^l - (R+z0) e^l0 = s^2 e^l + (R+z0) e^l0 expm1(l - l0)
            d = s * s * np.exp(l) + (R + z0) * np.exp(l0) * np.expm1(l - l0)
            nr_plus_a = (R + z) * np.exp(l) + a
            if d <= 0.0:
                return 0.0
            return -2.0 * a * float(model.dlnn_dz(z)) * 2.0 * s / np.sqrt(d * nr_plus_a)

        H = getattr(model, "H", 7.0)
        s_max = np.sqrt(z_inf_scale * H)
        val, _ = quad(integrand, 0.0, s_max, epsabs=0.0, epsrel=1e-12, limit=400)
        out[i] = val
    return out
