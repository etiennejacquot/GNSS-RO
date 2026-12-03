"""Part 3: linearised bending correction and the sigma-leak features.

Physics. The phase path along a ray, L = integral of n dl, is stationary under small changes of the path (Fermat).
A small perturbation dn of a spherical atmosphere n0(r) therefore changes the phase of the ray with impact parameter a
(fixed transmitter and receiver far outside the atmosphere) by, to first order,
    dL(a) = integral of dn along the UNPERTURBED (spherical) ray,
and since the bending angle is minus the derivative of the phase path with respect to the impact parameter
(da = d dL/dtheta at fixed theta; theta(a) = alpha(a) + geometry(a), so d alpha(a) = -(dtheta/da) da),
    d alpha_lin(a) = - d dL / da.
Path changes drop out exactly at first order; a plain integral of the perturbed ray curvature along the spherical
path would miss a first-order path term. Here dn = n_bg(s, z) - n_bg(0, z): the background's departure from its own
tangent column, so the corrected bending alpha - d alpha_lin is what a spherically symmetric atmosphere equal to the
background's s = 0 column would have produced, and N_corr = Abel(alpha - d alpha_lin).

Implementation: the spherical ray of each tangent height is the RK4 path of the plane's lambda = 0 field (Part 2
tracer, observer hook, arc-length step h = 0.25 km); dn is summed on the path points below 82 km (dn = 0 at the launch
point, s = 0, and negligible at 82 km, so the rectangle sum equals the trapezoid). d/da: np.gradient over the usable
spherical rays sorted by a. Backgrounds: own field (= truth's source: upper bound), the other hour (1 h offset), own
field smoothed along s (100 km); all on the own spherical path (the path difference is second order).
Also stored: the (B) features of the own field with sigma from H = 7 km.

Blind rule: for the July day nothing about targets or corrections is printed; only counts and timing.

Usage (from part3/, one chunk per command, ~5 min each):
  ../.venv/bin/python -I src/p3_physcorr.py <train|test> <start> <stop> > results/p3_physcorr_<day>_<aa>-<bb>_stdout.txt
Outputs: data/processed/p3_chunks/phys_<day>_<aa>-<bb>_{profiles,rays}.csv.gz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402

Z_REC_KM = K.Z_GRID_TOP_ML_KM          # path points recorded below the ERA5 plane top
H_NOMINAL_KM = 7.0                     # sigma-leak check (atmosphere2d.H_PATH_KM)
VARIANTS = ("own", "oth", "smo")
NO_CORR_FLAG = 1 << 12                 # ray outside the range of usable spherical rays: no correction available
EVAL_CHUNK = 1_000_000


def trace_with_path(field, zt):
    """Trace the spherical field, recording (ray index, s, z) at every RK4 step below Z_REC_KM (both legs)."""
    rec = []

    def obs(idx, y):
        m = y[0] < Z_REC_KM
        if m.any():
            rec.append((idx[m].astype(np.int32), y[1][m] * field.R, y[0][m]))

    res = K.RT.trace_plane(field, zt, observer=obs)
    ii = np.concatenate([r[0] for r in rec])
    ss = np.concatenate([r[1] for r in rec])
    zz = np.concatenate([r[2] for r in rec])
    return res, (ii, ss, zz)


def delta_n(Fb, s, z):
    """n_bg(s, z) - n_bg(0, z) (dimensionless), evaluated in chunks."""
    out = np.empty(s.size)
    for a in range(0, s.size, EVAL_CHUNK):
        b = min(a + EVAL_CHUNK, s.size)
        l1 = Fb.eval(s[a:b], z[a:b])[0]
        l0 = Fb.eval(np.zeros(b - a), z[a:b])[0]
        out[a:b] = np.expm1(l1) - np.expm1(l0)
    return out


def dalpha_lin(res_sph, path, Fb, h=K.RT.H_STEP_KM):
    """First-order bending perturbation (rad) for each ray of the spherical trace (NaN where the spherical ray is not
    usable), from the background Fb's horizontal departure from its own s = 0 column."""
    ii, ss, zz = path
    m = int(res_sph["go"].sum())
    dL2 = h * np.bincount(ii, weights=delta_n(Fb, ss, zz), minlength=2 * m)   # km, per leg
    dL = np.full(res_sph["z_t"].size, np.nan)
    dL[res_sph["go"]] = dL2[:m] + dL2[m:]
    ok = K.RT.usable(res_sph, "a_t") & np.isfinite(dL)
    a = res_sph["a_t"][ok]
    o = np.argsort(a)
    da = np.full(dL.size, np.nan)
    da_ok = -np.gradient(dL[ok][o], a[o])
    tmp = np.empty(o.size)
    tmp[o] = da_ok
    da[ok] = tmp
    return da, dL


def res_from_rays(d, R):
    """Trace dict from stored rays (as p3_merge_validate: monotonicity masks recomputed as raytrace2d does)."""
    fl = d["flags"].values.astype(np.int64)
    res = {"z_t": d.z_t_km.values, "a_t": d.a_t_km.values, "a_T": d.a_T_km.values, "a_R": d.a_R_km.values,
           "alpha": d.alpha_rad.values, "flags": fl, "R": float(R)}
    res["a_mean"] = 0.5 * (res["a_T"] + res["a_R"])
    phys = (fl & K.RT.PHYSICAL) == 0
    for idx in K.RT.INDICES:
        res[f"mono_{idx}"] = K.RT.monotone_mask(res["z_t"], res[idx], phys)
    return res


def corrected_eps(res_full, res_sph, da, F_truth, index):
    """eps of Abel(alpha - d alpha_lin) vs R0 on Z_OUT, with the uncorrected retrieval's start height; and the number
    of usable rays above that start without a correction (excluded)."""
    ok = np.isfinite(da)
    a_s = res_sph["a_t"][ok]
    o = np.argsort(a_s)
    a = res_full[index]
    corr = np.interp(a, a_s[o], da[ok][o], left=np.nan, right=0.0)
    r = dict(res_full)
    start = K.retrieval_start(res_full)
    bad = ~np.isfinite(corr) & K.RT.usable(res_full, index) & (res_full["z_t"] >= start)
    r["flags"] = np.where(bad, res_full["flags"] | NO_CORR_FLAG, res_full["flags"])
    r["alpha"] = np.where(np.isfinite(corr), res_full["alpha"] - corr, np.nan)
    try:
        h, al, z, N = K.retrieve(r, index, start=start)
    except ValueError as exc:        # corrected retrieval invalid (outside first-order range) -> failed
        return np.full(K.Z_OUT.size, np.nan), int(bad.sum()), str(exc)
    R0 = K.SE.field_N(F_truth, np.zeros_like(z), z)
    return K.SE.eps_on_grid(z, N, R0), int(bad.sum()), ""


def band_rows(case_id, zt, d2d, dlin, pairing):
    rows = []
    for lo, hi in K.BANDS:
        m = (zt >= lo) & (zt < hi) & np.isfinite(d2d) & np.isfinite(dlin)
        if m.sum() < 3:
            continue
        r2d = float(np.sqrt(np.mean(d2d[m] ** 2)))
        rows.append({"case_id": case_id, "pairing": pairing, "band": f"{lo:g}-{hi:g}", "n_rays": int(m.sum()), "rms_dalpha_2d": r2d,
                     "rms_dalpha_lin_minus_2d": float(np.sqrt(np.mean((dlin[m] - d2d[m]) ** 2))),
                     "corr": float(np.corrcoef(d2d[m], dlin[m])[0, 1]) if m.sum() > 2 else np.nan})
    return rows


def geometry(ds_ml, F, g, day, hours, cases, rays):
    pls = [K.build(ds_ml, F, g, h) for h in (0, 1)]
    cids = [f"{day}-{g.geometry_id}-{hours[h]}" for h in (0, 1)]
    for h in (0, 1):
        if K.plane_sha256(pls[h]) != cases.loc[cids[h], "plane_sha256"]:
            raise ValueError(f"{cids[h]}: rebuilt plane SHA-256 differs from the stored one")
    full, sph = zip(*[K.fields(pl) for pl in pls])
    smo = [K.smoothed_field(pl) for pl in pls]
    zt = K.SE.ray_grid()
    profs, rows, checks = [], [], []
    for h in (0, 1):
        res_s, path = trace_with_path(sph[h], zt)
        st = rays[(rays.case_id == cids[1]) & (rays.run == "control")] if h == K.CONTROL_HOUR else None
        if st is not None:   # determinism: the stored 00 UTC control vs this trace (CSV keeps 12 digits)
            dd = np.nanmax(np.abs(st.alpha_rad.values - res_s["alpha"]))
            if not (np.array_equal(np.isnan(st.alpha_rad.values), np.isnan(res_s["alpha"])) and dd < 1e-12):
                raise ValueError(f"{cids[h]}: spherical trace differs from the stored control ({dd:.1e} rad)")
        res_f = res_from_rays(rays[(rays.case_id == cids[h]) & (rays.run == "full")], g.R_ref_km)
        bg = {"own": full[h], "oth": full[1 - h], "smo": smo[h]}
        prof = {"case_id": cids[h], "xa_z": K.Z_OUT}
        n_nc = {}
        for v in VARIANTS:
            da, dL = dalpha_lin(res_s, path, bg[v])
            for k, idx in K.INDEX.items():
                prof[f"y_phys_{v}_{k}"], n_nc[f"{v}_{k}"], err = corrected_eps(res_f, res_s, da, full[h], idx)
                n_nc[f"fail_{v}_{k}"] = err
            if v == "own":
                d2d = res_f["alpha"] - res_s["alpha"]           # fixed a_t: same z_t, same s = 0 column
                # fixed a_mean (the pairing the first-order theory gives: the spherical ray family has symmetric
                # endpoints, so d dL/da is the change of (a_T + a_R)/2): 2D alpha interpolated in a_mean
                okm = K.RT.usable(res_f, "a_mean")
                om = np.argsort(res_f["a_mean"][okm])
                d2m = np.interp(res_s["a_t"], res_f["a_mean"][okm][om], res_f["alpha"][okm][om],
                                left=np.nan, right=np.nan) - res_s["alpha"]
                rows.append(pd.DataFrame({"case_id": cids[h], "z_t_km": zt, "a_t_km": res_s["a_t"],
                                          "alpha_sph_rad": res_s["alpha"], "dalpha_2d_at_rad": d2d,
                                          "dalpha_2d_am_rad": d2m, "dalpha_lin_own_rad": da, "dL_own_km": dL}))
                checks += band_rows(cids[h], zt, d2d, da, "a_t") + band_rows(cids[h], zt, d2m, da, "a_mean")
        Bh = K.b_features(full[h], H_km=H_NOMINAL_KM)
        for n in K.B_NAMES:
            prof[f"xb_{n}_h7"] = Bh[n]
        profs.append(pd.DataFrame(prof))
        checks.append({"case_id": cids[h], "pairing": "", "band": "n_no_correction", **n_nc})
    return pd.concat(profs, ignore_index=True), pd.concat(rows, ignore_index=True), checks


def main(argv):
    day, start, stop = argv[1], int(argv[2]), int(argv[3])
    blind = day == "test"
    T0 = time.perf_counter()
    geo = K.case_geometries()
    cases = pd.read_csv(K.RES / f"p3_cases_{day}.csv").set_index("case_id")
    rays = pd.read_csv(K.PROC / f"p3_{day}_rays.csv.gz")
    ds_ml, F, man = K.load_day(day)
    print(f"{day}: {len(man)} raw files match MANIFEST.json; geometries {start}..{stop - 1}")
    hours = K.DAYS[day]["hours"]
    P, Rr, C = [], [], []
    for _, g in geo.iloc[start:stop].iterrows():
        t0 = time.perf_counter()
        c0 = cases.loc[f"{day}-{g.geometry_id}-{hours[0]}"]
        if not bool(c0.meta_include):
            print(f"{g.geometry_id}: not included in the dataset, skipped", flush=True)
            continue
        p, r, ch = geometry(ds_ml, F, g, day, hours, cases, rays)
        P.append(p)
        Rr.append(r)
        C += ch
        msg = f"{g.geometry_id}: planes SHA-256 ok, spherical traces ok, {time.perf_counter() - t0:.1f} s"
        if not blind:
            nc = [c for c in ch if c["band"] == "n_no_correction"]
            msg += f"; rays without correction (own, at) {[c['own_at'] for c in nc]}"
        nf = sum(bool(v) for c in ch if c["band"] == "n_no_correction" for k, v in c.items() if k.startswith("fail_"))
        msg += f"; failed corrected retrievals (of 12) {nf}"
        print(msg, flush=True)
    tag = f"{day}_{start:02d}-{stop:02d}"
    K.CHUNKS.mkdir(parents=True, exist_ok=True)
    (K.CHUNKS / f"phys_{tag}_profiles.csv.gz").write_bytes(K.csv_gz_bytes(pd.concat(P, ignore_index=True)))
    (K.CHUNKS / f"phys_{tag}_rays.csv.gz").write_bytes(K.csv_gz_bytes(pd.concat(Rr, ignore_index=True), "%.12g"))
    (K.CHUNKS / f"phys_{tag}_checks.csv.gz").write_bytes(K.csv_gz_bytes(pd.DataFrame(C).fillna({c: "" for c in
                                                                     pd.DataFrame(C).columns if c.startswith("fail_")}), "%.6e"))
    print(f"chunk {tag}: {len(P)} geometries; wall {time.perf_counter() - T0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
