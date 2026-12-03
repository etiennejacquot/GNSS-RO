"""Synthetic validation experiments for the Abel inversion.

Experiments (all noise-free unless stated; synthetic convention in src/forward_model.py):
  1. accuracy     pair A (analytic Bessel pair) and pair B (N = N0 e^{-z/H}, numerical forward model),
                  20 m grid, top 250 km (A) / 200 km (B), so the top truncation is negligible.
  2. convergence  max |dN/N| at refractive-radius heights h_x = 0-60 km (1 km step; for pair B, h_x = 0
                  is z ~ -1.9 km) versus grid spacing 5-500 m; jittered (non-uniform) grid.
  3. tail         pair B truncated at 40/60/80/100/150 km: alpha = 0 above the top (truncation) versus an
                  exponential tail with H fitted to the top 1 km of the noise-free data.
  4. radius       sensitivity of N to the reference radius used in the kernel (R + 61 m; 6371 km).
  5. noise        illustrative: correlated noise above 50 km (RMS 1 urad, Gaussian-filtered with
                  sigma 0.5 km), top 80 km, 100 realizations. Not a model of CDAAC's noise.

Usage: ../.venv/bin/python -I src/synthetic_validation.py      (about 1 minute)
Writes results/synthetic_*.csv and results/synthetic_summary.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abel_inversion import (abel_invert, extend_exponential, invert_profile,  # noqa: E402
                            refractive_to_geometric_height, refractivity)
from forward_model import (H_SYNTH, R_SYNTH, ExponentialN, alpha_pair_a, forward_alpha,  # noqa: E402
                           lnn_pair_a)

RES = Path("results")
DA_LIST_M = [500, 200, 100, 50, 20, 10, 5]
TOPS_KM = [40, 60, 80, 100, 150]
H_EVAL = np.arange(0.0, 60.0 + 1e-9, 1.0)  # output heights for convergence (km)
MODEL_B = ExponentialN()


def grid(top: float, da_km: float) -> np.ndarray:
    return da_km * np.arange(0, int(round(top / da_km)) + 1)


def pair_b_retrieval(h, alpha, h_out=None):
    """Invert pair B and compare with the truth at the retrieved geometric heights."""
    r = invert_profile(h, alpha, R_SYNTH, h_out)
    r["N_true"] = MODEL_B.N(r["z"])
    return r


def exp_accuracy():
    h = grid(250.0, 0.02)
    hx, lnn = abel_invert(h, alpha_pair_a(h), R_SYNTH)
    z = refractive_to_geometric_height(hx, lnn_pair_a(hx), R_SYNTH)  # true geometric height of each level
    k = (z >= 0.0) & (z <= 60.0)
    A = pd.DataFrame({"z_km": z[k], "h_x_km": hx[k], "N_true": refractivity(lnn_pair_a(hx[k])),
                      "N_ret": refractivity(lnn[k])})
    A["rel_err"] = A.N_ret / A.N_true - 1
    hb = grid(200.0, 0.02)
    rb = pair_b_retrieval(hb, forward_alpha(MODEL_B, hb))
    k = (rb["z"] >= 0.0) & (rb["z"] <= 60.0)
    B = pd.DataFrame({"z_km": rb["z"][k], "h_x_km": rb["h_x"][k], "N_true": rb["N_true"][k], "N_ret": rb["N"][k]})
    B["rel_err"] = B.N_ret / B.N_true - 1
    A.to_csv(RES / "synthetic_accuracy_pairA.csv", index=False, float_format="%.10g")
    B.to_csv(RES / "synthetic_accuracy_pairB.csv", index=False, float_format="%.10g")
    return A, B, hb, rb


def exp_convergence():
    rows = []
    for da_m in DA_LIST_M:
        da = da_m / 1000.0
        h = grid(250.0, da)
        hx, lnn = abel_invert(h, alpha_pair_a(h), R_SYNTH, H_EVAL)
        eA = np.max(np.abs(np.expm1(lnn) / np.expm1(lnn_pair_a(hx)) - 1))
        hb = grid(200.0, da)
        rb = pair_b_retrieval(hb, forward_alpha(MODEL_B, hb), H_EVAL)
        eB = np.max(np.abs(rb["N"] / rb["N_true"] - 1))
        rows.append({"da_m": da_m, "max_rel_err_pairA": eA, "max_rel_err_pairB": eB})
        print(f"  convergence da = {da_m:4d} m: pair A {eA:.3e}, pair B {eB:.3e}")
    df = pd.DataFrame(rows)
    sel = df.da_m.between(10, 200)
    for p in ("A", "B"):
        df.attrs[f"slope_{p}"] = np.polyfit(np.log(df.da_m[sel]), np.log(df[f"max_rel_err_pair{p}"][sel]), 1)[0]
    # non-uniform grid: 20 m spacing with +-40 % random jitter
    rng = np.random.default_rng(42)
    steps = 0.02 * (1 + 0.4 * rng.uniform(-1, 1, 13000))
    hj = np.concatenate(([0.0], np.cumsum(steps)))
    hj = hj[hj <= 250.0]
    hx, lnn = abel_invert(hj, alpha_pair_a(hj), R_SYNTH, H_EVAL)
    df.attrs["jitter_max_rel_err_pairA"] = float(np.max(np.abs(np.expm1(lnn) / np.expm1(lnn_pair_a(hx)) - 1)))
    df.to_csv(RES / "synthetic_convergence.csv", index=False, float_format="%.6g")
    return df


def exp_tail(hb_full, alpha_full, rb_ref):
    """Tail experiments on pair B; reference = 200 km-top retrieval (top effect < 1e-9 below 60 km)."""
    profiles, table = [], []
    for top in TOPS_KM:
        k = hb_full <= top + 1e-9
        h, a = hb_full[k], alpha_full[k]
        top1 = h >= top - 1.0
        H_fit = -np.polyfit(h[top1], np.log(a[top1]), 1)[0] ** -1
        cases = {"truncation": (h, a), "exp_tail": extend_exponential(h, a, H_fit, h_max=200.0)}
        for case, (hh, aa) in cases.items():
            hx_out = h[h <= top]  # evaluate on the data levels only
            r = invert_profile(hh, aa, R_SYNTH, hx_out)
            N_ref = np.interp(r["h_x"], rb_ref["h_x"], rb_ref["N"])
            rel = r["N"] / N_ref - 1
            profiles.append(pd.DataFrame({"top_km": top, "case": case, "h_x_km": r["h_x"], "z_km": r["z"],
                                          "rel_err": rel}))
            row = {"top_km": top, "case": case, "H_fit_km": H_fit if case == "exp_tail" else np.nan}
            for thr in (1e-3, 1e-4):
                bad = np.abs(rel) >= thr
                # highest z such that every level below it meets the threshold; NaN if the lowest fails
                if bad[0]:
                    row[f"z_below_which_lt_{thr:g}"] = np.nan
                else:
                    row[f"z_below_which_lt_{thr:g}"] = float(r["z"][bad].min()) if bad.any() else float(r["z"].max())
            table.append(row)
    prof = pd.concat(profiles)
    prof.to_csv(RES / "synthetic_tail_profiles.csv", index=False, float_format="%.6g")
    tab = pd.DataFrame(table)
    tab.to_csv(RES / "synthetic_tail_table.csv", index=False, float_format="%.4g")
    return tab


def exp_radius():
    h = grid(250.0, 0.02)
    a = alpha_pair_a(h)
    _, l0 = abel_invert(h, a, R_SYNTH, H_EVAL)
    out = {}
    for name, dR in (("plus_61m", 0.061), ("6371km", 6371.0 - R_SYNTH)):
        _, l1 = abel_invert(h, a, R_SYNTH + dR, H_EVAL)
        rel = refractivity(l1) / refractivity(l0) - 1
        out[name] = (dR, float(np.median(rel)), float(-dR / (2 * R_SYNTH)))
    return out


def exp_noise(hb_full, alpha_full, n_real: int = 100, top: float = 80.0, h_noise: float = 50.0,
              rms: float = 1e-6, sigma_km: float = 0.5, out: str | None = "synthetic_noise.csv"):
    """Response of N to correlated noise above ``h_noise`` (linear operator). ``out=None``: do not write."""
    k = hb_full <= top + 1e-9
    h = hb_full[k]
    h_out = np.arange(0.0, top - 0.5 + 1e-9, 0.5)
    rb = pair_b_retrieval(h, alpha_full[k], h_out)
    rng = np.random.default_rng(2026)
    dz = np.median(np.diff(h))
    rel = np.empty((n_real, h_out.size))
    for i in range(n_real):
        w = gaussian_filter1d(rng.standard_normal(h.size), sigma_km / dz)
        w *= rms / np.std(w[h > h_noise])
        w[h <= h_noise] = 0.0
        _, dl = abel_invert(h, w, R_SYNTH, h_out)  # linear operator: response to the noise alone
        rel[i] = refractivity(dl) / rb["N"]
    df = pd.DataFrame({"h_x_km": h_out, "z_km": rb["z"], "rms_rel": np.sqrt(np.mean(rel ** 2, 0)),
                       "mean_rel": rel.mean(0), "p95_abs_rel": np.percentile(np.abs(rel), 95, 0)})
    if out is not None:
        df.to_csv(RES / out, index=False, float_format="%.6g")
    return df


def check_truths():
    """Checks of the synthetic truths: Bessel identity and forward model B vs pair A."""
    from scipy.integrate import quad
    from scipy.special import k0e
    from forward_model import PairAInR
    worst = 0.0
    for h_a in (0.0, 10.0, 60.0, 200.0):
        zz = (R_SYNTH + h_a) / H_SYNTH
        v = quad(lambda t: np.exp(-zz * (np.cosh(t) - 1.0)), 0.0, 30.0, epsabs=0, epsrel=1e-13, limit=200)[0]
        worst = max(worst, abs(v / k0e(zz) - 1))
    h = np.array([0.0, 2.0, 10.0, 30.0, 60.0, 100.0])
    fwd = np.max(np.abs(forward_alpha(PairAInR(), h) / alpha_pair_a(h) - 1))
    print(f"  Bessel identity max rel residual (h_a = 0, 10, 60, 200 km): {worst:.1e}")
    print(f"  forward model B on pair A vs closed form, max rel diff (h_a = 0-100 km): {fwd:.1e}")


def main():
    RES.mkdir(exist_ok=True)
    print("0. synthetic truths")
    check_truths()
    print("1. accuracy")
    A, B, hb, rb = exp_accuracy()
    print(f"  pair A (20 m, top 250 km): max |dN/N| over z = 0-60 km = {A.rel_err.abs().max():.3e}")
    print(f"  pair B (20 m, top 200 km): max |dN/N| over z = 0-60 km = {B.rel_err.abs().max():.3e}"
          f" (at z = {B.z_km[B.rel_err.abs().idxmax()]:.2f} km)")
    print(f"  a priori estimate (da/H)^2/12 = {(0.02 / H_SYNTH) ** 2 / 12:.2e}")
    print("2. convergence")
    C = exp_convergence()
    print(f"  fitted order (10-200 m): pair A {C.attrs['slope_A']:.3f}, pair B {C.attrs['slope_B']:.3f};"
          f" jittered 20 m grid pair A: {C.attrs['jitter_max_rel_err_pairA']:.3e}")
    print("3. tail (pair B)")
    T = exp_tail(hb, forward_alpha(MODEL_B, hb), rb)
    print(T.to_string(index=False))
    print("4. reference radius in the kernel (pair A data, R changed)")
    Rres = exp_radius()
    for k, (dR, got, pred) in Rres.items():
        print(f"  {k}: dR = {dR * 1e3:.0f} m -> median dN/N = {got:.3e}  (prediction -dR/2R = {pred:.3e})")
    print("5. noise illustration (pair B, top 80 km)")
    Nz = exp_noise(hb, forward_alpha(MODEL_B, hb))
    for zz in (20, 30, 40, 50, 60, 70):
        i = np.argmin(np.abs(Nz.z_km - zz))
        print(f"  z = {Nz.z_km[i]:5.1f} km: RMS dN/N = {Nz.rms_rel[i]:.2e}, 95th pct |dN/N| = {Nz.p95_abs_rel[i]:.2e}")
    with open(RES / "synthetic_summary.md", "w") as f:
        f.write("# Synthetic validation summary (generated by src/synthetic_validation.py)\n\n")
        f.write(f"- pair A max |dN/N| 0-60 km (20 m): {A.rel_err.abs().max():.3e}\n")
        f.write(f"- pair B max |dN/N| 0-60 km (20 m): {B.rel_err.abs().max():.3e}\n")
        f.write(f"- convergence order (10-200 m): A {C.attrs['slope_A']:.3f}, B {C.attrs['slope_B']:.3f}\n")
        f.write(f"- jittered 20 m grid, pair A: {C.attrs['jitter_max_rel_err_pairA']:.3e}\n\n")
        f.write("## Convergence\n\n```\n" + C.to_string(index=False) + "\n```\n\n")
        f.write("## Upper boundary (pair B): height below which |dN/N| < threshold\n\n"
                + "```\n" + T.to_string(index=False) + "\n```\n\n")
        f.write("## Reference radius in the kernel\n\n")
        for k, (dR, got, pred) in Rres.items():
            f.write(f"- {k}: dR = {dR * 1e3:.0f} m, median dN/N = {got:.3e}, prediction {pred:.3e}\n")
        f.write("\n## Noise illustration (pair B, top 80 km, correlated noise above 50 km)\n\n"
                + "```\n" + Nz.iloc[::10].to_string(index=False) + "\n```\n")
    print("wrote results/synthetic_*.csv, results/synthetic_summary.md")


if __name__ == "__main__":
    main()
