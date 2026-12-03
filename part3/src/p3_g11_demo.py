"""G11 end-to-end DEMONSTRATION (n = 1, not evidence): the frozen corrections applied to the REAL occultation
C2E1.2024.001.00.01.G11 and compared with the smoothed Willis Island sonde, 1-10 km.

Caveats, stated wherever these numbers are reported:
  - n = 1;
  - the frozen models were trained on simulations that include 2024-01-01 00 UTC, the day of G11: not a held-out test;
  - the ERA5 background very likely assimilated this sonde;
  - the expected correction (~0.2 %) is far below the observed residual (~4 % at 1-5 km): no accuracy conclusion.

Methods (no downloads, no retuning; the only tracing is the spherical trace of G11's own L137 plane):
  uncorrected Part 1 case a rebuilt (Bend_ang at the file's impact heights, R = rfict + rgeoid, alpha = 0 above the
               top); checked against part1/results/cdaac_comparison_<G11>.csv and sonde_profiles.csv N_abel.
  physical Bend_ang - d alpha_lin, d alpha_lin = -d dL/da along the spherical rays of the plane's lambda = 0
               field, dn = departure of the plane (lambda = 1) from its s = 0 column (p3_physcorr). Paired by impact
               height (plane: a_t - R_ref; real: Impact_height). PRIMARY: only rays at or
               above Part 3's start (z_t >= max(1 km, highest flagged ray of the plane's full-field trace +
               0.26 km), as impact height from the stored lambda = 1 trace) are corrected; rays below are dropped
               (the Abel integral runs downward from the top, so N above is unaffected); correction 0 above the
               plane's rays (as Part 3). Re-inverted with the same Part 1 call. Non-increasing retrieved z -> FAILED. The literal full-range application (all real rays) is also run and its outcome stored.
  learned frozen histgb:AB_own; A features from the real retrieval exactly as p3_common.target_and_A (the observed
               impact parameter fills the '_at' slot), B features p3_common.b_features on the plane;
               N = N_abel / (1 + e_hat), 1-10 km only.
  hybrid frozen per-band picks (hybrid_ridge:B_own < 5 km, hybrid_histgb:B_own 5-10 km);
               N = N_phys / (1 + e_hat) (N_abel if the physical correction failed).
The models were never saved (p3_multiday_test.py refits them in memory). They are refitted here with the frozen
hyperparameters on the identical 17-day pool (inputs SHA-256 = frozen; fixed seeds) and must reproduce the stored
2022 test RMS (results/p3_multiday_test_metrics.csv) before they are used.

Comparison on the sonde grid (sonde_profiles.csv, 50 m), humidity-valid heights, bands [1, 5) and [5, 10) km,
geometric height above the geoid:
  difference d = 100 (N_x - N_sonde) / N_sonde
  double difference dd = 100 [(N_x - N_sonde) - (N_era5_track - N_era5_sonde_drift)] / N_sonde

Usage (from part3/): ../.venv/bin/python -I src/p3_g11_demo.py > results/p3_g11_demo_stdout.txt
Outputs: results/p3_g11_demo_{profiles,metrics}.csv, results/p3_g11_demo_summary.json
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402
import p3_multiday_models as MD  # noqa: E402
import p3_models as Mo  # noqa: E402
import p3_physcorr as PC  # noqa: E402
from part1.src.abel_inversion import invert_profile, reference_radius  # noqa: E402

STAMP = "C2E1.2024.001.00.01.G11"
P1R = K.ROOT / "part1" / "results"
P2R = K.PART2 / "results"
OBS_GLOB = str(K.ROOT / "part1/data/raw/cosmic2_nrt_2024_001" / f"atmPrf_{STAMP}_*")
PLANE = K.PART2 / "data/processed/plane_G11_L137.nc"
BANDS = ((1, 5), (5, 10))                      # Part 1 sonde_check rule: [lo, hi)
LEARNED = "histgb:AB_own"
HYBRID = {"lo": "hybrid_ridge:B_own", "hi": "hybrid_histgb:B_own"}    # frozen figure_picks: < 5 km, 5-10 km
Z_SPLIT = 5.0
METHODS = ("uncorrected", "learned", "hybrid", "physical")
OUT = K.RES


# ============================================================================================ helpers
def interp_to_height(z_src, N_src, z_dst):
    """As part1/src/validate.interp_to_height (rebuilt: Part 3 may import only abel_inversion): linear in ln N where
    both neighbours are > 0, else linear in N; NaN outside; z_src must be strictly increasing."""
    z_src, N_src, z_dst = (np.asarray(v, float) for v in (z_src, N_src, z_dst))
    if np.any(np.diff(z_src) <= 0):
        raise ValueError("retrieved geometric height is not strictly increasing")
    j = np.clip(np.searchsorted(z_src, z_dst) - 1, 0, z_src.size - 2)
    z0, z1, N0, N1 = z_src[j], z_src[j + 1], N_src[j], N_src[j + 1]
    w = (z_dst - z0) / (z1 - z0)
    pos = (N0 > 0) & (N1 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(pos, np.exp(np.log(np.where(pos, N0, 1)) * (1 - w) + np.log(np.where(pos, N1, 1)) * w),
                       N0 + w * (N1 - N0))
    return np.where((z_dst >= z_src[0]) & (z_dst <= z_src[-1]), out, np.nan)


def to_sonde_grid(z_ret, N_ret, msl, zg):
    """Part 1's chain: retrieval -> the file's MSL_alt rows (validate.compare) -> the sonde grid (sonde_check.on_grid)."""
    N_rows = interp_to_height(z_ret, N_ret, msl)
    ok = np.isfinite(N_rows)
    o = np.argsort(msl[ok])
    return interp_to_height(msl[ok][o], N_rows[ok][o], zg)


def load_obs():
    files = glob.glob(OBS_GLOB)
    if len(files) != 1:
        raise ValueError(f"expected one G11 atmPrf file, found {len(files)}")
    with xr.open_dataset(files[0]) as d:
        R = reference_radius(d.attrs, "rfict+rgeoid")
        h, al = d.Impact_height.values.astype(np.float64), d.Bend_ang.values.astype(np.float64)
        msl, ref = d.MSL_alt.values.astype(np.float64), d.Ref.values.astype(np.float64)
    ok = np.isfinite(h) & np.isfinite(al)
    idx = np.flatnonzero(ok)
    if idx[-1] - idx[0] + 1 != idx.size:
        raise ValueError("Bend_ang finite samples are not one contiguous block")
    o = np.argsort(h[ok])
    rows = np.isfinite(ref) & np.isfinite(msl) & np.isfinite(h)
    return {"R": R, "h": h[ok][o], "alpha": al[ok][o], "msl": msl[rows], "ref": ref[rows], "h_rows": h[rows]}


def band_sel(z, lo, hi):
    return (z >= lo - 1e-9) & (z < hi - 1e-9)


# ============================================================================================ frozen models
def frozen_models():
    fz = json.loads(MD.FROZEN.read_text())
    bad = [rel for rel, h in fz["input_sha256"].items() if K.sha256_file(K.PART3 / rel) != h]
    bad += [n for n, h in fz["code_sha256"].items() if K.sha256_file(K.PART3 / "src" / n) != h]
    if bad:
        raise SystemExit(f"STOP: differs from the frozen hashes: {bad}")
    names = [LEARNED, HYBRID["lo"], HYBRID["hi"]]
    tr, te = MD.pool("train"), MD.pool("test")
    models = {n: MD.fit(fz["models"][n], tr) for n in names}
    stored = pd.read_csv(K.RES / "p3_multiday_test_metrics.csv").set_index(["model", "band"])
    band = Mo.band_of(te.xa_z.values)
    checks = []
    for n in names:
        e = MD.corrected_error(te, fz["models"][n], MD.predict(fz["models"][n], models[n], te))
        for b in ("1-2", "2-5", "5-10"):
            m = (band == b) & np.isfinite(te.y_eps_at.values)
            rms, ref = float(np.sqrt(np.mean(e[m] ** 2))), float(stored.loc[(n, b), "rms"])
            checks.append({"model": n, "band": b, "rms_refit": rms, "rms_stored": ref,
                           "ok": bool(abs(rms - ref) <= 1e-6 * ref)})
    if not all(c["ok"] for c in checks):
        raise SystemExit(f"STOP: refit does not reproduce the stored test RMS: {checks}")
    fit_tr = Mo.fit_rows(tr)
    return fz, models, checks, fit_tr, tr.day.nunique()


# ============================================================================================ main
def main():
    T0 = time.perf_counter()
    summ = {"label": "DEMONSTRATION, n = 1, not evidence", "ro_event": STAMP,
            "caveats": ["n = 1",
                        "the frozen models were trained on simulations that include 2024-01-01 00 UTC (the G11 day): "
                        "not a held-out test",
                        "the ERA5 background very likely assimilated this sonde",
                        "the expected correction (~0.2 %) is far below the observed residual (~4 % at 1-5 km): "
                        "no conclusion about accuracy is possible"],
            "heights": "geometric height above the geoid; bands [lo, hi)", "checks": {}}

    # ---------------------------------------------------------------- 1. uncorrected (Part 1 case a)
    obs = load_obs()
    h, al, R = obs["h"], obs["alpha"], obs["R"]
    r0 = invert_profile(h, al, R, h)
    if np.any(np.diff(r0["z"]) <= 0):
        raise ValueError("uncorrected retrieval: z not increasing")
    p1 = pd.read_csv(P1R / f"cdaac_comparison_{STAMP}.csv")
    p1 = p1[p1.case == "a"].sort_values("z_km")
    N_rows = interp_to_height(r0["z"], r0["N"], np.sort(obs["msl"]))
    if not np.allclose(np.sort(obs["msl"]), p1.z_km.values, rtol=0, atol=1e-6):
        raise ValueError("MSL rows differ from the Part 1 CSV")
    d1 = float(np.nanmax(np.abs(N_rows / p1.N_ours.values - 1)))
    G = pd.read_csv(P1R / "sonde_profiles.csv")
    zg = np.round(G.z_km.values, 6)
    N0g = to_sonde_grid(r0["z"], r0["N"], obs["msl"], zg)
    d2 = float(np.nanmax(np.abs(N0g / G.N_abel.values - 1)))
    if d1 > 1e-6 or d2 > 1e-6:
        raise SystemExit(f"STOP: Part 1 retrieval not reproduced ({d1:.1e}, {d2:.1e})")
    summ["checks"]["part1_case_a_max_rel_diff"] = {"vs_m5_comparison_N_ours": d1, "vs_sonde_profiles_N_abel": d2}
    print(f"1. Part 1 case a reproduced: max |rel diff| {d1:.1e} (MSL rows), {d2:.1e} (sonde grid); R = {R:.4f} km")

    # ---------------------------------------------------------------- 2. physical correction
    with xr.open_dataset(PLANE) as ds:
        pl = ds.load()
    R_ref = float(pl.attrs["R_ref_km"])
    full, sph = K.fields(pl)
    zt = K.SE.ray_grid()
    t1 = time.perf_counter()
    res_s, path = PC.trace_with_path(sph, zt)
    t_trace = time.perf_counter() - t1
    st = pd.read_csv(P2R / "symmetry_bending.csv")
    st = st[(st.plane == "L137") & (st.run == "lam=0.0")]
    same_nan = np.array_equal(np.isnan(st.alpha_rad.values), np.isnan(res_s["alpha"]))
    dmax = float(np.nanmax(np.abs(st.alpha_rad.values - res_s["alpha"]) / np.abs(res_s["alpha"])))
    if not (len(st) == zt.size and same_nan and dmax < 1e-7):
        raise SystemExit(f"STOP: spherical trace differs from stored lam = 0 bending ({dmax:.1e})")
    summ["checks"]["spherical_trace_vs_m4_bending_max_rel"] = dmax
    da, _ = PC.dalpha_lin(res_s, path, full)
    ok = np.isfinite(da)
    hs = res_s["a_t"][ok] - R_ref
    o = np.argsort(hs)
    corr = np.interp(h, hs[o], da[ok][o], left=np.nan, right=0.0)
    # (a) literal: every real ray with a correction (down to z ~ 0.2 km) -> finding, not used
    keep_all = np.isfinite(corr)
    ra = invert_profile(h[keep_all], al[keep_all] - corr[keep_all], R, h[keep_all])
    bad = np.flatnonzero(np.diff(ra["z"]) <= 0)
    full_range = {"failed": bool(bad.size), "n_rays": int(keep_all.sum()), "lowest_z_km": float(r0["z"][keep_all][0]),
                  "n_non_increasing_steps": int(bad.size),
                  "z_of_non_increasing_steps_km": [float(v) for v in ra["z"][bad]],
                  "impact_height_of_steps_km": [float(v) for v in h[keep_all][bad]]}
    # (b) PRIMARY: Part 3's domain, start z_t >= max(1 km, highest flagged ray of
    # the plane's full-field trace + 0.26 km), from the stored Part 2 lambda = 1 trace of this plane
    f1 = pd.read_csv(P2R / "symmetry_bending.csv")
    f1 = f1[(f1.plane == "L137") & (f1.run == "lam=1.0")]
    z_start = K.retrieval_start({"z_t": f1.z_t_km.values, "flags": f1["flags"].values})
    h_start = float(f1.h_at_km.values[np.isclose(f1.z_t_km.values, z_start)][0])
    keep = np.isfinite(corr) & (h >= h_start - 1e-9)
    if not keep[keep.argmax():].all():
        raise ValueError("correction undefined above the lowest corrected ray")
    hc, alc = h[keep], al[keep] - corr[keep]
    phys_fail = ""
    rp = invert_profile(hc, alc, R, hc)
    if np.any(np.diff(rp["z"]) <= 0):
        phys_fail = "retrieved geometric heights not increasing"
        Npg = np.full(zg.size, np.nan)
    else:
        Npg = to_sonde_grid(rp["z"], rp["N"], obs["msl"], zg)
    # uncorrected retrieval truncated to the same rays: N above must be unchanged (Abel runs from the top down)
    rt = invert_profile(hc, al[keep], R, hc)
    big = np.abs(r0["N"][keep]) > 1.0                        # N-units; near the 80 km top N -> 0
    dtr = float(np.max(np.abs(rt["N"][big] / r0["N"][keep][big] - 1)))
    summ["physical"] = {"failed": phys_fail, "start_rule": "",
                        "z_t_start_km": z_start, "impact_height_start_km": h_start,
                        "R_real_km": R, "R_plane_km": R_ref, "R_real_minus_R_plane_km": R - R_ref,
                        "n_rays_real": int(h.size), "n_rays_corrected": int(keep.sum()),
                        "lowest_corrected_impact_height_km": float(hc[0]),
                        "lowest_corrected_z_km": float(rp["z"][0]),
                        "truncation_max_rel_change_of_uncorrected_N_where_N_gt_1": dtr,
                        "max_abs_dalpha_lin_rad_used": float(np.max(np.abs(corr[keep]))),
                        # below 13 km impact height (z <~ 10 km); above ~40 km alpha is noise-level (~1e-9 rad)
                        "max_abs_dalpha_over_alpha_used_h_lt_13km": float(np.max(np.abs(corr[keep & (h < 13.0)]
                                                                                    / al[keep & (h < 13.0)]))),
                        "max_abs_dalpha_lin_rad_below_start": float(np.max(np.abs(corr[keep_all & ~keep]))),
                        "full_range_attempt": full_range, "spherical_trace_s": round(t_trace, 1)}
    print(f"2. physical, full range ({keep_all.sum()} rays, from z {full_range['lowest_z_km']:.2f} km): "
          f"{'FAILED' if full_range['failed'] else 'ok'} monotonicity, {bad.size} non-increasing step(s) at z = "
          f"{[round(v, 3) for v in full_range['z_of_non_increasing_steps_km']]} km; max |d alpha_lin| below the "
          f"start {summ['physical']['max_abs_dalpha_lin_rad_below_start']:.3f} rad")
    print(f"   physical, PRIMARY (start z_t {z_start:.2f} km = impact height {h_start:.3f} km): {keep.sum()} of "
          f"{h.size} rays corrected (lowest z {rp['z'][0]:.3f} km); max |d alpha/alpha| "
          f"{summ['physical']['max_abs_dalpha_over_alpha_used_h_lt_13km']:.3f} (impact height < 13 km); R_real - R_plane = {R - R_ref:+.4f} km; "
          f"truncation changes uncorrected N by <= {dtr:.1e}; monotonicity "
          f"{'FAILED: ' + phys_fail if phys_fail else 'ok'}; trace {t_trace:.1f} s")

    # ---------------------------------------------------------------- 3. frozen learned / hybrid
    fz, models, rchecks, fit_tr, n_days = frozen_models()
    summ["checks"]["refit_reproduces_stored_test_rms"] = rchecks
    print(f"3. frozen models refitted on {n_days} training days; stored 2022 test RMS reproduced: "
          + ", ".join(f"{c['model']} {c['band']} {100 * c['rms_refit']:.4f} %" for c in rchecks))
    with np.errstate(divide="ignore", invalid="ignore"):          # N <= 0 / alpha <= 0 occur only near the top
        lnN = np.where(r0["N"] > 0, np.log(r0["N"]), np.nan)
        lna = np.where(al > 0, np.log(al), np.nan)
    on = lambda v: np.interp(K.Z_OUT, r0["z"], v, left=np.nan, right=np.nan)  # noqa: E731  (= K._on_grid)
    X = pd.DataFrame({"xa_z": np.round(K.Z_OUT, 6), "xa_lat0": float(pl.attrs["lat0"]),
                      "xa_cos2az": np.cos(np.radians(2 * float(pl.attrs["azim_deg"]))),
                      "xa_sin2az": np.sin(np.radians(2 * float(pl.attrs["azim_deg"]))),
                      "xa_lnN_at": on(lnN), "xa_dlnNdz_at": on(np.gradient(lnN, r0["z"])),
                      "xa_lnalpha_at": on(lna), "xa_dlnalpha_da_at": on(np.gradient(lna, h))})
    B = K.b_features(full)
    for n in K.B_NAMES:
        X[f"xb_{n}_own"] = B[n]
    spec = fz["models"]
    e_learn = MD.predict(spec[LEARNED], models[LEARNED], X)
    e_hlo = MD.predict(spec[HYBRID["lo"]], models[HYBRID["lo"]], X)
    e_hhi = MD.predict(spec[HYBRID["hi"]], models[HYBRID["hi"]], X)
    e_hyb = np.where(X.xa_z.values < Z_SPLIT - 1e-9, e_hlo, e_hhi)
    # domain shift: real A features at 1-10 km vs the 1-99 % range of the training rows
    fit = Mo.in_fit_range(X)
    shift = {}
    for c in Mo.features("AB_own"):
        if c in ("xa_z", "xa_lat0", "xa_cos2az", "xa_sin2az"):
            continue
        q1, q99 = np.nanpercentile(fit_tr[c].values, [1, 99])
        v = X.loc[fit, c].values
        v = v[np.isfinite(v)]
        shift[c] = {"train_p01": float(q1), "train_p99": float(q99), "real_min": float(v.min()),
                    "real_max": float(v.max()), "frac_outside": float(np.mean((v < q1) | (v > q99))),
                    "n_real": int(v.size)}
    summ["domain_shift_1_10km"] = shift
    print("   domain shift, fraction of real 1-10 km values outside the training 1-99 % range: "
          + ", ".join(f"{c} {s['frac_outside']:.2f}" for c, s in shift.items()))

    # ---------------------------------------------------------------- 4. on the sonde grid, compare
    zo = np.round(K.Z_OUT, 6)
    if not np.isin(zg[(zg >= 1 - 1e-9) & (zg <= 10 + 1e-9)], zo).all():
        raise ValueError("sonde grid not on Z_OUT")
    pick = lambda e: np.interp(zg, zo, e)                                    # noqa: E731  (exact nodes)
    in_fit = (zg >= 1 - 1e-9) & (zg <= 10 + 1e-9)
    base_h = Npg if not phys_fail else N0g
    Ng = {"uncorrected": N0g,
          "learned": np.where(in_fit, N0g / (1 + pick(e_learn)), np.nan),
          "hybrid": np.where(in_fit, base_h / (1 + pick(e_hyb)), np.nan),
          "physical": Npg}
    ref = G.N_sonde_cdaac_windows.values
    era = G.N_era5_track.values - G.N_era5_sonde_drift.values
    hum = G.sonde_humidity_valid.values.astype(bool)
    prof = pd.DataFrame({"z_km": zg, "N_sonde_cdaac_windows": ref, "sonde_humidity_valid": hum,
                         "era5_track_minus_sonde": era})
    for k, N in Ng.items():
        prof[f"N_{k}"] = N
        prof[f"corr_{k}_pct"] = 100 * (N / N0g - 1)
        prof[f"d_{k}_pct"] = np.where(hum, 100 * (N - ref) / ref, np.nan)
        prof[f"dd_{k}_pct"] = np.where(hum, 100 * (N - ref - era) / ref, np.nan)
    eps_sym = pd.read_csv(P2R / "symmetry_profiles.csv")
    eps_sym = eps_sym[(eps_sym.plane == "L137") & (eps_sym.run == "lam=1.0")]
    prof["minus_eps_a_t_R0_m4_pct"] = -100 * np.interp(zg, np.round(eps_sym.z_km.values, 6), eps_sym.eps_a_t_R0.values,
                                                       left=np.nan, right=np.nan)
    prof = prof[(zg >= 1 - 1e-9) & (zg <= 10 + 1e-9)].reset_index(drop=True)

    # check: CDAAC double difference reproduces Part 1's stored diagnostic
    Mb = pd.read_csv(P1R / "sonde_metrics_by_band.csv")
    D = Mb[Mb.table == "diagnostic_adjusted"].set_index("band_km")
    rows = []
    for lo, hi in BANDS:
        b = f"{lo}-{hi}"
        zz = prof.z_km.values
        sb = band_sel(zz, lo, hi)
        c = 100 * (G.N_cdaac.values - ref - era) / ref
        cm = band_sel(zg, lo, hi) & hum & np.isfinite(c)
        if abs(np.sqrt(np.mean(c[cm] ** 2)) - D.loc[b, "rms_eps_pct"]) > 1e-3:
            raise SystemExit(f"STOP: CDAAC double difference {b} does not reproduce Part 1")
        for k in METHODS:
            for q in ("d", "dd"):
                v = prof[f"{q}_{k}_pct"].values[sb]
                v = v[np.isfinite(v)]
                cr = prof[f"corr_{k}_pct"].values[sb]
                cr = cr[np.isfinite(cr)]
                rows.append({"method": k, "quantity": "difference" if q == "d" else "double_difference",
                             "band_km": b, "n": int(v.size),
                             "mean_pct": float(v.mean()) if v.size else np.nan,
                             "rms_pct": float(np.sqrt(np.mean(v ** 2))) if v.size else np.nan,
                             "rms_correction_pct": float(np.sqrt(np.mean(cr ** 2))) if cr.size else np.nan,
                             "mean_correction_pct": float(cr.mean()) if cr.size else np.nan})
    met = pd.DataFrame(rows)
    # physics check (not a gate): applied physical correction vs -eps_a_t of Part 2 (same plane)
    m = np.isfinite(prof.corr_physical_pct) & np.isfinite(prof.minus_eps_a_t_R0_sym_pct)
    a, bb = prof.corr_physical_pct.values[m], prof.minus_eps_a_t_R0_sym_pct.values[m]
    summ["physics_check_phys_corr_vs_minus_eps_m4"] = {
        "n": int(m.sum()), "corr": float(np.corrcoef(a, bb)[0, 1]), "rms_corr_pct": float(np.sqrt(np.mean(a ** 2))),
        "rms_minus_eps_pct": float(np.sqrt(np.mean(bb ** 2))), "rms_diff_pct": float(np.sqrt(np.mean((a - bb) ** 2)))}
    summ["models"] = {"learned": LEARNED, "hybrid_below_5km": HYBRID["lo"], "hybrid_5_10km": HYBRID["hi"],
                      "frozen_config": str(MD.FROZEN.relative_to(K.PART3)),
                      "refit": "frozen hyperparameters, identical 17-day pool, fixed seeds; not saved"}
    summ["deviations"] = ["models refitted deterministically, checked against the stored test RMS",
                          "d alpha_lin paired by impact height, each side with its own R",
                          "the observed impact parameter fills the a_t feature slot",
                          "real A features are noisy and on the 20 m impact-height grid (simulation: noise-free, "
                          "ray grid): see domain_shift_1_10km",
                          "hybrid uses the per-band frozen picks: step possible at 5 km"]
    summ["metrics"] = met.to_dict(orient="records")
    prof.to_csv(OUT / "p3_g11_demo_profiles.csv", index=False, float_format="%.6f")
    met.to_csv(OUT / "p3_g11_demo_metrics.csv", index=False, float_format="%.4f")
    Mo.write_json(OUT / "p3_g11_demo_summary.json", summ)
    pd.set_option("display.width", 200)
    print("\n4. vs the smoothed sonde (humidity-valid heights; %):\n" + met.round(3).to_string(index=False))
    print("\nphysics check, physical correction vs -eps_a_t:",
          json.dumps(summ["physics_check_phys_corr_vs_minus_eps_m4"]))
    print(f"\nwall {time.perf_counter() - T0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
