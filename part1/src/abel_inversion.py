"""Independent Abel inversion: bending angle alpha(a) -> refractive index n(x).

Physics (spherical symmetry, Bouguer's rule a = n r sin(phi) constant along the ray):

    ln n(x) = (1/pi) * integral_x^inf  alpha(a) / sqrt(a^2 - x^2)  da,      N = (n - 1) * 1e6,

with a the impact parameter, x = n r the refractive radius of the tangent point, and alpha > 0 when the
ray bends towards the Earth (n decreasing outwards), which gives n > 1.

Numerical method
----------------
* alpha is taken as piecewise linear in a between the samples (no resampling, no smoothing).
* Each segment [a_j, a_{j+1}] is integrated *analytically* against the kernel 1/sqrt(a^2 - x^2):
      int (alpha_j + c (a - a_j)) / sqrt(a^2 - x^2) da
          = alpha_j * dA + c * (dS - a_j * dA),     A(a) = arccosh(a/x),  S(a) = sqrt(a^2 - x^2),
  so the integrable singularity at a = x is absorbed exactly (the first segment has a finite closed
  form). The only approximation is the linear interpolation of alpha: global error O(da^2).
* Negative alpha samples (noise) are used as they are; the operator is linear.
* Precision: all radii enter only through height differences (a - x = h_a - h_x) and through a + x,
  never as differences of ~6400 km numbers:  arccosh(a/x) = log1p(d + sqrt(d (2 + d))), d = (a-x)/x,
  and sqrt(a^2 - x^2) = sqrt((a - x)(a + x)).  N = 1e6 * expm1(ln n) keeps precision where ln n ~ 1e-9.
* Upper boundary: by default alpha = 0 above the highest sample (truncation, no outside assumption).
  ``extend_exponential`` appends an explicit exponential tail when the caller supplies its parameters.

Units: heights and radii in km, alpha in rad (verified from the COSMIC-2 ``units`` attributes).

Geometry: impact *heights* h_a = a - R are inverted, with the reference radius R passed explicitly.
``reference_radius`` gives the two candidate COSMIC-2 conventions; the data evidence for choosing between
them is produced by ``src/geometry_check.py``.
"""
from __future__ import annotations

import numpy as np

CONVENTIONS = ("rfict", "rfict+rgeoid")


# ----------------------------------------------------------------------------------------- geometry
def reference_radius(attrs, convention: str) -> float:
    """Reference radius R (km) such that a = R + Impact_height and r = R + MSL_alt.

    ``attrs``: mapping with the COSMIC-2 global attributes ``rfict`` (local radius of curvature of the
    ellipsoid at the occultation point, km) and ``rgeoid`` (geoid undulation, km; its meaning and unit are
    inferred from the data check in src/geometry_check.py, not stated in the official docs).
    No default: the caller must choose the convention.
    """
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got {convention!r}")
    R = float(attrs["rfict"])
    if convention == "rfict+rgeoid":
        R += float(attrs["rgeoid"])
    return R


def refractive_to_geometric_height(h_x, ln_n, R: float):
    """Height z = r - R (km) of the tangent point from its refractive-radius height h_x = x - R.

    x = n r  =>  r = x / n  =>  z = h_x - (1 - 1/n) (R + h_x),  with 1 - 1/n = -expm1(-ln n).
    Written in height form so that no ~6400 km numbers are subtracted.
    """
    h_x = np.asarray(h_x, dtype=np.float64)
    ln_n = np.asarray(ln_n, dtype=np.float64)
    return h_x + np.expm1(-ln_n) * (R + h_x)


def refractivity(ln_n):
    """N = (n - 1) * 1e6 from ln n (N-units)."""
    return 1e6 * np.expm1(np.asarray(ln_n, dtype=np.float64))


# ----------------------------------------------------------------------------------- input checking
def _check_inputs(h, alpha, R):
    h = np.asarray(h, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    if h.ndim != 1 or h.shape != alpha.shape:
        raise ValueError("h and alpha must be 1-D arrays of equal length")
    if h.size < 2:
        raise ValueError("need at least two samples")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(alpha))):
        raise ValueError("NaN/inf in impact height or bending angle: select a finite range first "
                         "(no gap filling is done)")
    if not (6000.0 < R < 7000.0):
        raise ValueError(f"R = {R} does not look like an Earth radius in km")
    if np.max(np.abs(h)) > 1000.0:
        raise ValueError("impact heights > 1000: heights must be in km (relative to R), not m")
    if np.max(np.abs(alpha)) > 0.1:
        raise ValueError("|alpha| > 0.1: bending angle must be in rad, not degrees")
    order = np.argsort(h, kind="stable")
    h, alpha = h[order], alpha[order]
    if np.any(np.diff(h) <= 0.0):
        raise ValueError("impact heights must be strictly monotonic (duplicates found)")
    return h, alpha


# ------------------------------------------------------------------------------------------ inversion
def _lnn_at(hx: float, h: np.ndarray, alpha: np.ndarray, R: float) -> float:
    """(1/pi) * int_x^{a_top} alpha / sqrt(a^2 - x^2) da with alpha piecewise linear (h ascending)."""
    k = np.searchsorted(h, hx, side="right")  # first node strictly above hx
    if k >= h.size:
        return 0.0  # x at (or above) the top: nothing above it
    if k == 0:
        alpha_x = alpha[0]  # hx below the grid: not allowed by the caller, kept for safety
    else:
        alpha_x = alpha[k - 1] + (alpha[k] - alpha[k - 1]) * (hx - h[k - 1]) / (h[k] - h[k - 1])
    nodes_h = np.concatenate(([hx], h[k:]))
    nodes_a = np.concatenate(([alpha_x], alpha[k:]))
    x = R + hx
    d = nodes_h - hx                     # a - x  (exact height difference)
    s = np.sqrt(d * (2.0 * x + d))       # sqrt(a^2 - x^2) = sqrt((a-x)(a+x))
    q = d / x
    A = np.log1p(q + np.sqrt(q * (2.0 + q)))  # arccosh(a/x)
    dA, dS, da = np.diff(A), np.diff(s), np.diff(nodes_h)
    slope = np.diff(nodes_a) / da
    a_lo = R + nodes_h[:-1]
    seg = nodes_a[:-1] * dA + slope * (dS - a_lo * dA)
    return float(np.sum(seg) / np.pi)


def abel_invert(h_imp, alpha, R: float, h_out=None):
    """Invert bending angle to ln n.

    Parameters
    ----------
    h_imp : impact heights a - R (km), any monotonic order (the COSMIC-2 files are top -> bottom).
    alpha : bending angle (rad), same length. Must be finite; negative values are kept.
    R     : reference radius (km), see ``reference_radius``.
    h_out : refractive-radius heights x - R (km) where ln n is wanted. Default: the input grid.
            Values must lie within [min(h_imp), max(h_imp)].

    Returns
    -------
    h_x  : refractive-radius heights (ascending), km
    ln_n : ln n at h_x (alpha = 0 assumed above max(h_imp); see ``extend_exponential``)
    """
    h, a = _check_inputs(h_imp, alpha, R)
    h_x = h if h_out is None else np.sort(np.asarray(h_out, dtype=np.float64))
    if h_x.min() < h[0] - 1e-9 or h_x.max() > h[-1] + 1e-9:
        raise ValueError("h_out outside the input impact-height range")
    ln_n = np.array([_lnn_at(hx, h, a, R) for hx in h_x])
    return h_x, ln_n


def invert_profile(h_imp, alpha, R: float, h_out=None) -> dict:
    """Convenience wrapper: ln n, N and geometric height z (same R as the inversion)."""
    h_x, ln_n = abel_invert(h_imp, alpha, R, h_out)
    return {"h_x": h_x, "ln_n": ln_n, "N": refractivity(ln_n),
            "z": refractive_to_geometric_height(h_x, ln_n, R)}


# ----------------------------------------------------------------------------------- tail extension
def extend_exponential(h_imp, alpha, H_tail: float, alpha_top: float | None = None,
                       h_max: float = 150.0, step: float | None = None):
    """Append alpha(h) = alpha_top * exp(-(h - h_top) / H_tail) above the top sample, up to h_max (km).

    This is an explicit, caller-specified assumption about the atmosphere above the data. It is not
    applied by default. ``alpha_top`` defaults to the top sample; ``step`` to the median input spacing.
    Returns ascending (h, alpha).
    """
    h = np.asarray(h_imp, dtype=np.float64)
    a = np.asarray(alpha, dtype=np.float64)
    order = np.argsort(h)
    h, a = h[order], a[order]
    if H_tail <= 0:
        raise ValueError("H_tail must be positive")
    step = float(np.median(np.diff(h))) if step is None else float(step)
    a_top = a[-1] if alpha_top is None else float(alpha_top)
    n_new = int(np.floor((h_max - h[-1]) / step + 1e-9))
    if n_new < 1:
        return h, a
    h_new = h[-1] + step * np.arange(1, n_new + 1)
    a_new = a_top * np.exp(-(h_new - h[-1]) / H_tail)
    return np.concatenate((h, h_new)), np.concatenate((a, a_new))
