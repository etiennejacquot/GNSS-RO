"""Part 2 mutation check: inject known physics errors IN MEMORY and confirm the tests fail.

Not collected by pytest (no test_ prefix). Run from part2/: ../.venv/bin/python -I tests/mutation_check.py [plane|plane_l137|raytrace|symmetry]
Source files are never modified.
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import collocate as C  # noqa: E402
import era5_refractivity as er  # noqa: E402

orig = {"vapour_pressure": er.vapour_pressure, "refractivity": er.refractivity,
        "geometric_height": er.geometric_height, "vertical": C.vertical,
        "somigliana_gravity": er.somigliana_gravity, "hyps_layer": C.hyps_layer,
        "virtual_temperature": er.virtual_temperature, "to_geopotential": C.to_geopotential}


def e_no_moist_term(q, p_hpa):            # e = q p / eps (drops (1 - eps) q in the denominator)
    return np.asarray(q, float) * np.asarray(p_hpa, float) / er.EPS


def wet_term_over_T(p_hpa, T, e_hpa, coeffs="SW53"):   # 3.73e5 e / T instead of / T^2
    k1, k2p, k3 = er.COEFFS[coeffs]
    p, T, e = (np.asarray(v, float) for v in (p_hpa, T, e_hpa))
    return k1 * p / T + k2p * e / T + k3 * e / T


def no_height_conversion(h_km, R=er.R_E_KM):            # z = h
    return np.asarray(h_km, float)


def vertical_linear_N(z_lev, lnN_lev, valid, z_s, lnN_s, z_out, method="loglin"):
    return orig["vertical"](z_lev, lnN_lev, valid, z_s, lnN_s, z_out, "lin")


def gravity_constant_g0(lat_deg):               # D1: drop the latitude dependence of gravity
    return np.full(np.shape(lat_deg), er.G0, dtype=float) if np.ndim(lat_deg) else er.G0


def hyps_lnp_linear_in_h(h, h0, h1, lnp0, lnp1, T0, T1, q0, q1, coeffs="SW53"):   # D2: no hydrostatic curvature
    w = (h - h0) / (h1 - h0)
    p = np.exp(lnp0 + (lnp1 - lnp0) * w)
    T = T0 + w * (T1 - T0)
    q = q0 + w * (q1 - q0)
    return er.refractivity(p, T, er.vapour_pressure(q, p), coeffs)


def tv_equals_T(T, q):                           # D2: dry temperature in the hydrostatic step
    return np.asarray(T, float)


def geopotential_at_equator(z, lat, zmethod):      # D1: sample latitude not passed to the conversion
    return orig["to_geopotential"](z, 0.0 * np.asarray(lat, float), zmethod)


MUTANTS = {"e without (1-eps)q": (er, "vapour_pressure", e_no_moist_term),
           "wet term e/T": (er, "refractivity", wet_term_over_T),
           "z = h (no geopotential conversion)": (er, "geometric_height", no_height_conversion),
           "vertical interpolation linear in N": (C, "vertical", vertical_linear_N),
           "D1: gravity without latitude dependence": (er, "somigliana_gravity", gravity_constant_g0),
           "D2: ln p linear in h (no hydrostatic curvature)": (C, "hyps_layer", hyps_lnp_linear_in_h),
           "D2: T_v = T (humidity ignored in hydrostatics)": (er, "virtual_temperature", tv_equals_T),
           "D1: conversion at latitude 0 instead of the sample's": (C, "to_geopotential", geopotential_at_equator)}

# ------------------------------------------------------------------------------------------ mutants
import atmosphere2d as A  # noqa: E402
import plane as P  # noqa: E402

orig.update({"column_positions": P.column_positions, "column_heights": A.column_heights, "partials": A.partials,
             "background_state": A.background_state, "lnN_interpolator": A.lnN_interpolator})


def plane_sign_flipped(geom, s_km):                # s > 0 toward the LEO instead of the GNSS
    return C.destination(geom["lat0"], geom["lon0"], geom["azim"] + 180.0, np.asarray(s_km, float), R=geom["R_ref"])


def heights_at_reference_latitude(z, lat_j, zmethod="ropp"):   # one latitude for every column
    return orig["column_heights"](z, -17.4089, zmethod)


def partials_wet_T_without_2(p, T, e, coeffs="SW53"):           # decomposition: d(k3 e/T^2)/dT = -k3 e/T^3
    k1, k2p, k3 = er.COEFFS[coeffs]
    return k1 / T, -k1 * p / T ** 2 - k2p * e / T ** 2 - k3 * e / T ** 3, k2p / T + k3 / T ** 2


def background_10K_warmer(h, h_top, lnp_top, T_top, q_top):     # background not joined continuously
    return orig["background_state"](h, h_top, lnp_top, T_top + 10.0, q_top)


def interpolator_always_linear(s, z, lnN, kind="cubic"):        # /T6: bilinear instead of bicubic
    return orig["lnN_interpolator"](s, z, lnN, "linear")


MUTANTS_PLANE = {"plane sign flipped (s > 0 toward LEO)": (P, "column_positions", plane_sign_flipped),
              "heights at the reference latitude for every column": (A, "column_heights", heights_at_reference_latitude),
              "wet dN/dT without the factor 2": (A, "partials", partials_wet_T_without_2),
              "background 10 K warmer than the top level": (A, "background_state", background_10K_warmer),
              "bilinear representation instead of bicubic": (A, "lnN_interpolator", interpolator_always_linear)}


# ----------------------------------------------------------------------------------------- mutants
import era5_model_levels as ML  # noqa: E402

orig.update({"geopotential_levels": ML.geopotential_levels, "alpha_coefficients": ML.alpha_coefficients,
             "half_level_pressure": ML.half_level_pressure})


def geopotential_with_T(T, q, ph, phi_s):                    # hydrostatics with T instead of T_v
    return orig["geopotential_levels"](T, np.zeros_like(np.asarray(q, float)), ph, phi_s)


def alpha_half_dlnp(ph):                                      # alpha_k = delta/2 (no in-layer curvature term)
    out = orig["alpha_coefficients"](ph)
    with np.errstate(divide="ignore"):
        out[1:] = 0.5 * np.log(ph[2:] / ph[1:-1])
    return out


def ab_shifted_one_half_level(a_pa, b, ps_hpa):               # a, b read one half level off
    a, b = np.asarray(a_pa, float), np.asarray(b, float)
    return orig["half_level_pressure"](np.r_[a[1:], a[-1]], np.r_[b[1:], b[-1]], ps_hpa)


def integrated_from_the_top(T, q, ph, phi_s):                 # cumulative sum in the wrong direction
    RTv = er.R_D * er.virtual_temperature(T, q)
    with np.errstate(divide="ignore"):
        dlnp = np.log(ph[1:] / ph[:-1])
    inc = RTv[1:] * dlnp[1:]
    phi_half = np.empty(ph.shape)
    phi_half[-1] = phi_s
    phi_half[1:-1] = phi_s[None] + np.cumsum(inc, axis=0)
    phi_half[0] = np.nan
    return phi_half, phi_half[1:] + ML.alpha_coefficients(ph) * RTv


MUTANTS_L137 = {"T instead of T_v in the hydrostatic integral": (ML, "geopotential_levels", geopotential_with_T),
               "alpha = delta/2": (ML, "alpha_coefficients", alpha_half_dlnp),
               "a/b shifted by one half level": (ML, "half_level_pressure", ab_shifted_one_half_level),
               "integration accumulated from the top": (ML, "geopotential_levels", integrated_from_the_top)}


# ------------------------------------------------------------------------------------------ mutants
import raytrace2d as RT  # noqa: E402

orig.update({"_rhs": RT._rhs, "bending_from_legs": RT.bending_from_legs, "_no_tangent": RT._no_tangent,
             "_cr_weights": RT._cr_weights})


def rhs_without_theta_term(field, y):              # drop the horizontal-gradient term (cos phi / r) d ln n/d theta
    d = orig["_rhs"](field, y)
    d[2] = d[3]
    return d


def rhs_dtheta_over_R(field, y):                    # dtheta/dsigma = sin phi / R instead of / r
    d = orig["_rhs"](field, y)
    d[1] = np.sin(y[2] - y[1]) / field.R
    return d


def legs_added(db_plus, db_minus):                  # wrong sign for the leg towards -theta
    return db_plus + db_minus


def no_tangent_never(field, z_t):                   # super-refraction at the launch point not detected
    return np.zeros(np.shape(z_t), bool)


def cr_derivative_half(t, ds):                      # Catmull-Rom s-derivative weights scaled by 1/2
    w, wd = orig["_cr_weights"](t, ds)
    return w, tuple(0.5 * x for x in wd)


MUTANTS_RAYTRACE = {"d ln n/d theta term dropped": (RT, "_rhs", rhs_without_theta_term),
              "dtheta/dsigma = sin(phi)/R": (RT, "_rhs", rhs_dtheta_over_R),
              "leg bending added with wrong sign": (RT, "bending_from_legs", legs_added),
              "NO_TANGENT check removed": (RT, "_no_tangent", no_tangent_never),
              "Catmull-Rom s-derivative halved": (RT, "_cr_weights", cr_derivative_half)}


# ------------------------------------------------------------------------------------------------- 
import symmetry_experiment as SE  # noqa: E402

orig.update({"n_lambda": SE.n_lambda, "footprint_weights": SE.footprint_weights, "rel_error": SE.rel_error,
             "sym_anti_fields": SE.sym_anti_fields, "retrieve": SE.retrieve})


def n_lambda_without_minus_N0(N, j0, lam):          # N0 + lam N instead of N0 + lam (N - N0)
    return N[j0][None, :] + lam * N


def footprint_unweighted(s, sigma):                 # R1 as a plain mean over |s| <= sigma
    return 1.0 * (np.abs(s) <= sigma)


def rel_error_over_retrieved(N_ret, N_ref):         # eps normalised by the retrieval instead of the reference
    return (N_ret - N_ref) / N_ret


def sym_anti_sign_flipped(N, j0):                    # antisymmetric part with the wrong sign
    Ns, Na = orig["sym_anti_fields"](N, j0)
    return Ns, 2 * N[j0][None, :] - Na


def retrieve_a_T_for_a_mean(res, index):            # observation-like index replaced by the GNSS-end a_T
    return orig["retrieve"](res, "a_T" if index == "a_mean" else index)


MUTANTS_SYM = {"N_lambda = N0 + lambda N": (SE, "n_lambda", n_lambda_without_minus_N0),
              "R1 unweighted": (SE, "footprint_weights", footprint_unweighted),
              "eps divided by the retrieved N": (SE, "rel_error", rel_error_over_retrieved),
              "antisymmetric part sign flipped": (SE, "sym_anti_fields", sym_anti_sign_flipped),
              "a_T used for a_mean": (SE, "retrieve", retrieve_a_T_for_a_mean)}

def run(mutants, testfile):
    for name, (mod, attr, fn) in mutants.items():
        setattr(mod, attr, fn)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pytest.main(["-q", "-p", "no:cacheprovider", testfile])
        fails = sorted({ln.split("::")[1].split(" ")[0] for ln in buf.getvalue().splitlines() if ln.startswith("FAILED")})
        print(f"MUTANT {name!r}: exit={rc}, {len(fails)} failed: {fails}")
        setattr(mod, attr, orig[attr])


# Usage: no argument -> mutants on the tests (results/compare_mutation_check.txt);
# "m2" -> mutants on the tests (results/plane_mutation_check.txt);
# "m2b" -> mutants on the tests (results/plane_l137_mutation_check.txt);
# "m3" -> mutants on the tests (results/raytrace_mutation_check.txt);
# "m4" -> mutants on the tests (results/symmetry_mutation_check.txt).
if len(sys.argv) > 1 and sys.argv[1] == "plane":
    run(MUTANTS_PLANE, "tests/test_atmosphere2d.py")
elif len(sys.argv) > 1 and sys.argv[1] == "symmetry":
    run(MUTANTS_SYM, "tests/test_symmetry_experiment.py")
elif len(sys.argv) > 1 and sys.argv[1] == "raytrace":
    run(MUTANTS_RAYTRACE, "tests/test_raytrace.py")
elif len(sys.argv) > 1 and sys.argv[1] == "plane_l137":
    run(MUTANTS_L137, "tests/test_model_levels.py")
else:
    run(MUTANTS, "tests/test_era5.py")
