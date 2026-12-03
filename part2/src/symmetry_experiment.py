"""Part 2: matched spherical vs horizontally varying experiments for G11.

Physics. The Abel inversion assumes n = n(r). The ray tracer propagates rays through the 2D ERA5 plane, so the
bending angle contains the horizontal structure along the ~±400 km ray path. Scaling that structure,
    N_lambda(s, z) = N0(z) + lambda [N(s, z) - N0(z)], N0 = the s = 0 column,
keeps the tangent-point column fixed (N_lambda(0, z) = N0 for every lambda) and dials the horizontal variation from 0
(spherical control) to 1 (full ERA5). A5: N_lambda is a kinematic sensitivity field, NOT hydrostatically or
thermodynamically consistent. The symmetric (N(s)+N(-s))/2 and antisymmetric parts are traced separately to test
whether the symmetric part drives the retrieval error.

Heights: z = geometric height above the geoid; impact height a - R with R = rfict + rgeoid.
Retrieval: Part 1 invert_profile (spherical Abel) on (a - R, alpha) for z_t >= 1 km, index a_t (baseline)
and a_mean = (a_T + a_R)/2. eps = N_ret / N_ref - 1 at each retrieved height, then
interpolated onto the common 50 m grid.

Inputs: data/processed/plane_G11_L137.nc, data/processed/plane_G11.nc, results/plane_track_drift.csv.
Outputs (results/): symmetry_runs.csv, symmetry_profiles.csv, symmetry_bending.csv, symmetry_metrics_by_band.csv, symmetry_linearity.csv,
symmetry_hsym.csv, symmetry_summary.json, symmetry_runtime.csv (wall clock, machine-dependent).
Usage (from part2/): ../.venv/bin/python -I src/symmetry_experiment.py > results/symmetry_experiment_stdout.txt
Exit 2 if the floor gate or the gate fails (the remaining runs are then not made).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import atmosphere2d as A  # noqa: E402
import raytrace2d as RT  # noqa: E402
from part1.src.abel_inversion import invert_profile  # noqa: E402

RES, PROC = Path("results"), Path("data/processed")
PLANES = {"L137": PROC / "plane_G11_L137.nc", "37PL": PROC / "plane_G11.nc"}
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BANDS = ((1, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 45))
Z_OUT = np.round(np.arange(1.0, 45.0 + 1e-9, 0.05), 10)       # common geometric-height grid [km]
INDEX = ("a_t", "a_mean")
REFS = ("R0", "R1", "R2")
FLOOR_MAX, FLOOR_BIAS = 5e-4, 1e-4                             # floor gate
LIN_FACTOR, LIN_NL = 10.0, 0.1                                 # linearity
ALPHA_FLOOR = 6.3e-6                                           # T21 convergence, bending linearity threshold base
HSYM_OK, HSYM_REJECT = 0.2, 0.5


def ray_grid():
    """ tangent_grid (to 60 km) + 60.5-118 km every 0.5 km."""
    return np.round(np.concatenate([RT.tangent_grid(), np.arange(60.5, 118.0 + 1e-9, 0.5)]), 10)


# ------------------------------------------------------------------------------------------------- fields
def centre_index(s):
    j0 = int(np.argmin(np.abs(s)))
    if abs(s[j0]) > 1e-9:
        raise ValueError("no column at s = 0")
    return j0


def n_lambda(N, j0, lam):
    """N0 + lam (N - N0) per height (NaN where either is NaN). Linear in lam; N_lam[j0] = N0 exactly."""
    N0 = N[j0][None, :]
    return N0 + lam * (N - N0)


def sym_anti_fields(N, j0):
    """Symmetric-only field (N(s) + N(-s))/2 and antisymmetric-only field N0 + (N(s) - N(-s))/2 (s grid symmetric)."""
    Nr = N[::-1]
    return 0.5 * (N + Nr), N[j0][None, :] + 0.5 * (N - Nr)


def make_field(s, z, N, R, zsurf):
    return RT.Field2D.from_columns(s, z, N, R, z_surface=zsurf, z_top=RT.Z_TOP_KM)


def experiment_fields(pl, kinds):
    """{name: Field2D} for 'lam=<x>', 'sym', 'anti'."""
    s, z, N = RT.plane_columns(pl)
    if not np.allclose(s, -s[::-1], atol=1e-9):
        raise ValueError("s grid must be symmetric about 0")
    j0 = centre_index(s)
    R = float(pl.attrs["R_ref_km"])
    zs = pl.z_surface.values
    out = {}
    for k in kinds:
        if k.startswith("lam="):
            Nk, zk = n_lambda(N, j0, float(k[4:])), np.maximum(zs, zs[j0])
        else:
            Nk = sym_anti_fields(N, j0)[0 if k == "sym" else 1]
            zk = np.maximum(np.maximum(zs, zs[::-1]), zs[j0])
        out[k] = make_field(s, z, Nk, R, zk)
    return out


# ------------------------------------------------------------------------------------------------- references
def field_N(F, s, z):
    return 1e6 * np.expm1(F.eval(np.asarray(s, float), np.asarray(z, float))[0])


def local_scale_height(F, z):
    """H(z) of the s = 0 column: secant of ln N over [max(z - 1, z_valid), z + 1] km."""
    z = np.asarray(z, float)
    zv = float(F.z_valid[1 + centre_index(F.s_nodes)])
    lo, hi = np.maximum(z - 1.0, zv), z + 1.0
    zero = np.zeros_like(z)
    return (hi - lo) / (np.log(field_N(F, zero, lo)) - np.log(field_N(F, zero, hi)))


def footprint_weights(s, sigma):
    """Gaussian ray footprint exp(-s^2 / 2 sigma^2), truncated at |s| <= sigma (R1)."""
    return np.exp(-0.5 * (s / sigma) ** 2) * (np.abs(s) <= sigma)


def references(F, z, s_drift):
    """R0 = N(0, z); R1 = footprint mean over |s| <= sigma(z) = sqrt(R H(z)); R2 = N(s_drift(z), z)."""
    s = F.s_nodes
    S, Z = np.meshgrid(s, z, indexing="ij")
    Nall = field_N(F, S.ravel(), Z.ravel()).reshape(S.shape)
    sigma = np.sqrt(F.R * local_scale_height(F, z))
    W = footprint_weights(S, sigma[None, :])
    return {"R0": field_N(F, np.zeros_like(z), z), "R1": (W * Nall).sum(0) / W.sum(0),
            "R2": field_N(F, s_drift, z), "sigma_km": sigma}


def drift_offset(z, path=RES / "plane_track_drift.csv"):
    d = pd.read_csv(path)
    return np.interp(z, d.z_km.values, d.s_along_km.values)


def sym_metric_plane(F, z, sigma_km):
    """ metric sym_path_weighted_minus_s0 (build_plane.gradient_tables): sum w (N_sym - N0) / sum w / N0 with
    w = exp(-s^2/2 sigma^2) (|s| <= 3 sigma), sigma = sqrt(R 7 km); fraction (not %)."""
    s = F.s_nodes
    S, Z = np.meshgrid(s, z, indexing="ij")
    Nall = field_N(F, S.ravel(), Z.ravel()).reshape(S.shape)
    N0 = field_N(F, np.zeros_like(z), z)
    Nsym = 0.5 * (Nall + Nall[::-1])
    w = (np.exp(-0.5 * (s / sigma_km) ** 2) * (np.abs(s) <= 3 * sigma_km))[:, None]
    return (w * (Nsym - N0[None, :])).sum(0) / w.sum() / N0


# ------------------------------------------------------------------------------------------------- retrieval
def retrieve(res, index):
    """Abel retrieval (Part 1) with the given index: retrieved geometric heights z [km] (increasing) and N."""
    h, al = RT.abel_input(res, index, z_min=1.0, gate=True)
    out = invert_profile(h, al, res["R"])
    z, N = out["z"], out["N"]
    if np.any(np.diff(z) <= 0):
        raise ValueError("retrieved geometric heights not increasing")
    return z, N


def eps_on_grid(z, N_ret, N_ref, z_out=Z_OUT):
    """ eps = N_ret / N_ref - 1 at the retrieved heights z (reference evaluated there), then eps interpolated
    linearly onto z_out (NaN outside the retrieved range). Interpolating N instead adds ~ dslope dz / 4 at level kinks."""
    return np.interp(z_out, z, rel_error(N_ret, N_ref), left=np.nan, right=np.nan)


def rel_error(N_ret, N_ref):
    return N_ret / N_ref - 1.0


def band_metrics(z, e, bands=BANDS):
    rows = []
    for lo, hi in bands:
        m = (z >= lo) & (z < hi) & np.isfinite(e)
        x = e[m]
        rows.append({"band_km": f"{lo}-{hi}", "n": int(m.sum()), "bias": float(x.mean()) if x.size else np.nan,
                     "rms": float(np.sqrt(np.mean(x * x))) if x.size else np.nan,
                     "maxabs": float(np.abs(x).max()) if x.size else np.nan})
    return rows


def linearity(lams, D):
    """D[k] = delta eps(lam_k) on one set of heights (D[0] = 0). NL = max_k |D_k - lam_k D_1| / max |D_1|, and
    ||c2|| / ||c1|| from per-height least squares D = c1 lam + c2 lam^2 (through the origin)."""
    lams = np.asarray(lams, float)
    D = np.asarray(D, float)
    d1 = D[np.argmax(lams)]
    scale = np.nanmax(np.abs(d1))
    nl = np.nanmax(np.abs(D - lams[:, None] * d1[None, :])) / scale
    X = np.stack([lams, lams ** 2], 1)
    ok = np.all(np.isfinite(D), 0)
    c = np.linalg.lstsq(X, D[:, ok], rcond=None)[0]
    return float(nl), float(np.linalg.norm(c[1]) / np.linalg.norm(c[0])), float(scale)


def rms(x):
    x = np.asarray(x)[np.isfinite(x)]
    return float(np.sqrt(np.mean(x * x)))


# ------------------------------------------------------------------------------------------------- driver
def run_one(F, zt):
    """Trace one field, retrieve with both indices, eps against R0/R1/R2 on Z_OUT."""
    t0 = time.perf_counter()
    res = RT.trace_plane(F, zt)
    out = {"res": res, "ref": references(F, Z_OUT, drift_offset(Z_OUT)), "eps": {}}
    for idx in INDEX:
        z, N = retrieve(res, idx)
        k = np.flatnonzero(z <= Z_OUT[-1])
        k = np.arange(min(k[-1] + 2, z.size))                 # retrieved heights to just above 45 km
        ref = references(F, z[k], drift_offset(z[k]))
        for name in REFS:
            out["eps"][(idx, name)] = eps_on_grid(z[k], N[k], ref[name])
    out["runtime_s"] = time.perf_counter() - t0
    return out


def gate_floor(name, run):
    rows, ok = [], True
    for idx in INDEX:
        for b in band_metrics(Z_OUT, run["eps"][(idx, "R0")]):
            p = b["maxabs"] <= FLOOR_MAX and abs(b["bias"]) <= FLOOR_BIAS
            ok &= p
            rows.append({"plane": name, "index": idx, **b, "pass": p})
    return ok, rows


def main():
    T0 = time.perf_counter()
    zt = ray_grid()
    planes = {k: xr.open_dataset(p).load() for k, p in PLANES.items()}
    kinds = {"L137": [f"lam={x}" for x in LAMBDAS] + ["sym", "anti"], "37PL": ["lam=0.0", "lam=1.0"]}
    runs, runrows = {}, []

    def do(plane, kind, F):
        try:
            r = run_one(F, zt)
        except ValueError as exc:                         # abel_input gate=True raises on a flagged ray >= 1 km
            if "stop-gate " not in str(exc):
                raise
            print(f"STOP: floor gate failed for {plane} {kind}: {exc}")
            sys.exit(2)
        runs[(plane, kind)] = r
        summ = RT.plane_summary(r["res"])
        runrows.append({"plane": plane, "run": kind, **{k: v for k, v in summ.items() if k != "runtime_s"},
                        "n_rays_ge_1km": int((zt >= 1.0).sum()), "gate_P2D20": True})
        print(f"{plane} {kind}: flagged {summ['n_flagged']} (highest z_t {summ['z_highest_flagged_km']:.2f} km), "
              f"{r['runtime_s']:.1f} s")

    fields = {p: experiment_fields(planes[p], kinds[p]) for p in planes}
    # 1. controls first: floor gate before any lambda > 0 run
    for p in planes:
        do(p, "lam=0.0", fields[p]["lam=0.0"])
    floor_rows, floor_ok = [], True
    for p in planes:
        ok, rows = gate_floor(p, runs[(p, "lam=0.0")])
        floor_ok &= ok
        floor_rows += rows
    fl = pd.DataFrame(floor_rows)
    fl.to_csv(RES / "symmetry_floor_gate.csv", index=False, float_format="%.4e")
    print("\nFloor gate (lambda = 0 vs R0; max <= 5e-4, |bias| <= 1e-4):")
    print(fl.to_string(index=False))
    if not floor_ok:
        print("STOP: floor gate failed")
        sys.exit(2)
    for p in planes:
        for k in kinds[p]:
            if k != "lam=0.0":
                do(p, k, fields[p][k])

    # 2. tables
    prof, bend, met = [], [], []
    for (p, k), r in runs.items():
        lam = float(k[4:]) if k.startswith("lam=") else np.nan
        c = runs[(p, "lam=0.0")]
        d = {"plane": p, "run": k, "lam": lam, "z_km": Z_OUT, "sigma_km": r["ref"]["sigma_km"]}
        for ref in REFS:
            d[f"N_{ref}"] = r["ref"][ref]
        for idx in INDEX:
            for ref in REFS:
                d[f"eps_{idx}_{ref}"] = r["eps"][(idx, ref)]
        prof.append(pd.DataFrame(d))
        res, rc = r["res"], c["res"]
        if np.nanmax(np.abs(res["a_t"] - rc["a_t"])) > 1e-9:
            raise AssertionError("a_t differs between runs: N_lambda(0, z) must equal N0")
        a0 = rc["a_mean"]
        ok0 = np.isfinite(a0) & np.isfinite(rc["alpha"])
        if not np.all(np.diff(a0[ok0]) > 0):
            raise AssertionError("control a_mean not increasing: interpolation of alpha_1D(a_mean) invalid")
        al0_at_am = np.interp(res["a_mean"], a0[ok0], rc["alpha"][ok0], left=np.nan, right=np.nan)
        bend.append(pd.DataFrame({"plane": p, "run": k, "lam": lam, "z_t_km": res["z_t"], "h_at_km": res["a_t"] - res["R"],
                                  "h_amean_km": res["a_mean"] - res["R"], "alpha_rad": res["alpha"],
                                  "alpha_1d_rad": rc["alpha"], "dalpha_rel_at": res["alpha"] / rc["alpha"] - 1.0,
                                  "dalpha_rel_amean": res["alpha"] / al0_at_am - 1.0,
                                  "h_aT_minus_at_m": 1e3 * (res["a_T"] - res["a_t"]),
                                  "h_aR_minus_at_m": 1e3 * (res["a_R"] - res["a_t"]), "flags": res["flags"]}))
        for idx in INDEX:
            for ref in REFS:
                for b in band_metrics(Z_OUT, r["eps"][(idx, ref)]):
                    met.append({"plane": p, "run": k, "lam": lam, "index": idx, "reference": ref, "quantity": "eps", **b})
            de = r["eps"][(idx, "R0")] - c["eps"][(idx, "R0")]
            for b in band_metrics(Z_OUT, de):
                met.append({"plane": p, "run": k, "lam": lam, "index": idx, "reference": "R0", "quantity": "deps", **b})
        ic = r["eps"][("a_mean", "R0")] - r["eps"][("a_t", "R0")]
        for b in band_metrics(Z_OUT, ic):
            met.append({"plane": p, "run": k, "lam": lam, "index": "a_mean-a_t", "reference": "R0",
                        "quantity": "index_component", **b})
    prof = pd.concat(prof, ignore_index=True)
    bend = pd.concat(bend, ignore_index=True)
    met = pd.DataFrame(met)

    # 3. linearity (L137, R0)
    def deps(k, idx):
        r, c = runs[("L137", k)], runs[("L137", "lam=0.0")]
        return r["eps"][(idx, "R0")] - c["eps"][(idx, "R0")]

    lin = []
    for idx in INDEX:
        D = np.array([deps(f"lam={x}", idx) for x in LAMBDAS])
        e0 = runs[("L137", "lam=0.0")]["eps"][(idx, "R0")]
        for lo, hi in BANDS:
            m = (Z_OUT >= lo) & (Z_OUT < hi) & np.all(np.isfinite(D), 0)
            floor = np.nanmax(np.abs(e0[m]))
            nl, c21, scale = linearity(LAMBDAS, D[:, m])
            tested = scale >= LIN_FACTOR * floor
            lin.append({"quantity": f"deps_{idx}", "band_km": f"{lo}-{hi}", "max_abs_d1": scale, "floor": floor,
                        "tested": tested, "NL": nl, "c2_over_c1": c21,
                        "verdict": ("approximately linear" if nl <= LIN_NL else "not linear") if tested else "undetermined"})
    L = bend[bend.plane == "L137"]
    hb = L[L.run == "lam=0.0"].h_at_km.values
    for lo, hi in BANDS:
        D = np.array([L[L.run == f"lam={x}"].dalpha_rel_at.values for x in LAMBDAS])
        zt0 = L[L.run == "lam=0.0"].z_t_km.values
        m = (hb >= lo) & (hb < hi) & (zt0 >= 1.0) & np.all(np.isfinite(D), 0)
        if not m.any():                     # impact height a - R >= ~2.4 km at z_t = 1 km: no rays in 1-2 km
            lin.append({"quantity": "dalpha_rel_at (impact height bands)", "band_km": f"{lo}-{hi}", "tested": False,
                        "verdict": "no rays"})
            continue
        D = D[:, m]
        nl, c21, scale = linearity(LAMBDAS, D)
        tested = scale >= LIN_FACTOR * ALPHA_FLOOR
        lin.append({"quantity": "dalpha_rel_at (impact height bands)", "band_km": f"{lo}-{hi}", "max_abs_d1": scale,
                    "floor": ALPHA_FLOOR, "tested": tested, "NL": nl, "c2_over_c1": c21,
                    "verdict": ("approximately linear" if nl <= LIN_NL else "not linear") if tested else "undetermined"})
    lin = pd.DataFrame(lin)

    # 4. H-sym
    hs = []
    m110 = (Z_OUT >= 1.0) & (Z_OUT < 10.0)
    for idx in INDEX:
        full, sym, anti = deps("lam=1.0", idx), deps("sym", idx), deps("anti", idx)
        k = m110 & np.isfinite(full) & np.isfinite(sym) & np.isfinite(anti)
        rf = rms(full[k])
        r_sym, r_anti = rms(sym[k] - full[k]) / rf, rms(anti[k]) / rf
        verdict = ("supported" if (r_sym <= HSYM_OK and r_anti <= HSYM_OK) else
                   "rejected" if r_anti >= HSYM_REJECT else "inconclusive")
        hs.append({"index": idx, "band_km": "1-10", "rms_full": rf, "ratio_sym_residual": r_sym,
                   "ratio_anti": r_anti, "verdict": verdict + (" (pre-registered)" if idx == "a_t" else " (report)")})
    F1 = fields["L137"]["lam=1.0"]
    Ssym = sym_metric_plane(F1, Z_OUT, A.path_sigma(F1.R))
    full = deps("lam=1.0", "a_t")
    for lo, hi in ((1, 10), (1, 45)):
        k = (Z_OUT >= lo) & (Z_OUT < hi) & np.isfinite(full)
        slope, icpt = np.polyfit(Ssym[k], full[k], 1)
        hs.append({"index": "a_t", "band_km": f"{lo}-{hi}", "regression_on": " sym_path_weighted_minus_s0",
                   "slope": slope, "intercept": icpt, "corr": float(np.corrcoef(Ssym[k], full[k])[0, 1])})
    hs = pd.DataFrame(hs)
    prof.loc[(prof.plane == "L137") & (prof.run == "lam=1.0"), "S_sym_plane"] = Ssym

    # 5. write
    RES.mkdir(exist_ok=True)
    pd.DataFrame(runrows).to_csv(RES / "symmetry_runs.csv", index=False)
    prof.to_csv(RES / "symmetry_profiles.csv", index=False, float_format="%.9g")
    bend.to_csv(RES / "symmetry_bending.csv", index=False, float_format="%.9g")
    met.to_csv(RES / "symmetry_metrics_by_band.csv", index=False, float_format="%.4e")
    lin.to_csv(RES / "symmetry_linearity.csv", index=False, float_format="%.4e")
    hs.to_csv(RES / "symmetry_hsym.csv", index=False, float_format="%.4e")
    pd.DataFrame([{"plane": p, "run": k, "runtime_s": r["runtime_s"]} for (p, k), r in runs.items()] +
                 [{"plane": "all", "run": "total", "runtime_s": time.perf_counter() - T0}]).to_csv(
        RES / "symmetry_runtime.csv", index=False, float_format="%.2f")

    def bands(p, k, idx, ref, q="eps"):
        x = met[(met.plane == p) & (met.run == k) & (met["index"] == idx) & (met.reference == ref) & (met.quantity == q)]
        return {r.band_km: {"bias": r.bias, "rms": r.rms, "max": r.maxabs} for r in x.itertuples()}

    def bend_bands(p, k):
        x = bend[(bend.plane == p) & (bend.run == k)]
        out = {}
        for lo, hi in BANDS:
            m = (x.h_at_km >= lo) & (x.h_at_km < hi) & (x.z_t_km >= 1.0) & np.isfinite(x.dalpha_rel_at)
            if not m.any():
                continue
            v = x.dalpha_rel_at[m]
            out[f"{lo}-{hi}"] = {"mean": float(v.mean()), "rms": float(np.sqrt((v ** 2).mean())),
                                 "max": float(v.abs().max())}
        return out

    summary = {
        "description": "G11 matched spherical vs horizontally varying experiments. eps = N_ret/N_ref - 1 at "
                       "the geometric height above the geoid; bands in km. A5: N_lambda is not hydrostatically "
                       "consistent.",
        "floor_gate_pass": bool(floor_ok),
        "floor_lambda0_max_abs_eps": {f"{p} {i}": float(fl[(fl.plane == p) & (fl["index"] == i)].maxabs.max())
                                      for p in planes for i in INDEX},
        "L137_lam1_a_t_eps_vs_R0": bands("L137", "lam=1.0", "a_t", "R0"),
        "L137_lam1_a_t_deps_vs_R0": bands("L137", "lam=1.0", "a_t", "R0", "deps"),
        "L137_lam1_a_mean_eps_vs_R0": bands("L137", "lam=1.0", "a_mean", "R0"),
        "L137_lam1_index_component": bands("L137", "lam=1.0", "a_mean-a_t", "R0", "index_component"),
        "L137_lam1_a_t_eps_vs_R1": bands("L137", "lam=1.0", "a_t", "R1"),
        "L137_lam1_a_t_eps_vs_R2": bands("L137", "lam=1.0", "a_t", "R2"),
        "37PL_lam1_a_t_eps_vs_R0": bands("37PL", "lam=1.0", "a_t", "R0"),
        "L137_lam1_dalpha_rel_at_impact_height_bands": bend_bands("L137", "lam=1.0"),
        "linearity": {f"{r.quantity} {r.band_km}": {"NL": r.NL, "c2_over_c1": r.c2_over_c1, "verdict": r.verdict}
                      for r in lin.itertuples() if r.verdict != "no rays"},
        "hsym": {f"{r['index']} {r['band_km']}" + (" regression" if pd.notna(r.get("regression_on")) else " verdict"): {k: (v if isinstance(v, str) else float(v)) for k, v in r.items()
                                                  if pd.notna(v) and k not in ("index", "band_km")}
                 for _, r in hs.iterrows()},
        "n_flagged_ge_1km_all_runs": int(sum(((r["res"]["flags"] != 0) & (r["res"]["z_t"] >= 1.0)).sum()
                                                 for r in runs.values())),
        "ray_grid": " tangent_grid + 60.5-118 km every 0.5 km (1067 rays), h = 0.25 km, z_top = 120 km",
    }
    with open(RES / "symmetry_summary.json", "w") as f:
        json.dump(summary, f, indent=1, sort_keys=False, default=float, allow_nan=True)

    pd.set_option("display.width", 200)
    print("\nL137 lambda = 1, a_t, eps vs R0/R1/R2 and delta eps:")
    print(met[(met.plane == "L137") & (met.run == "lam=1.0") & (met["index"] == "a_t")].to_string(index=False))
    print("\nIndex component (a_mean - a_t), L137:")
    print(met[(met.plane == "L137") & (met.quantity == "index_component")].to_string(index=False))
    print("\nLinearity:")
    print(lin.to_string(index=False))
    print("\nH-sym:")
    print(hs.to_string(index=False))
    print(f"\nTotal runtime {time.perf_counter() - T0:.0f} s")


if __name__ == "__main__":
    main()
