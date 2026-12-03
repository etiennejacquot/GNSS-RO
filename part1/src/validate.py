"""Abel inversion of COSMIC-2 ``Bend_ang`` and comparison with CDAAC ``Ref``.

Primary method (a): invert the observational L3 ``Bend_ang`` over its full finite range
(about 2.3-80 km impact height) with alpha = 0 above the top sample (truncation). Negative alpha is kept
and nothing is smoothed. Geometry (verified on the data, geometry_check.py): a = R + Impact_height, r = R + MSL_alt, with
R = rfict + rgeoid.

Comparison on a common geometric height. Our N is computed at the file's impact heights, which gives our
own tangent-point heights z_ours (from our ln n). ln N_ours(z_ours) is interpolated linearly onto CDAAC's
``MSL_alt``; where a bracketing N_ours <= 0 we fall back to linear interpolation in N, and count those points.
Separate geometry diagnostic: dz_row = z_ours - MSL_alt at the same impact-height row.

Metrics: dN = N_ours - N_CDAAC (N-units); eps = dN / N_CDAAC only where N_CDAAC >= REL_MIN_N.
Bands of MSL altitude: BANDS. Each band is checked against the pre-registered envelope E_p(z)
(results/cdaac_envelope.csv, src/high_altitude_prediction.py, written before this comparison was first run).

Sensitivity (b), separate and not used for the primary result. Nothing is fitted to Ref:
  alpha = A exp(-(h - 50)/H) is fitted to the profile's own Bend_ang over FIT_WINDOW (unweighted, all
  samples including negatives). Then
  b1: observations up to 60 km, fit from 60 to 150 km;
  b2: observations up to 80 km (top), fit from 80 to 150 km.

Usage: ../.venv/bin/python -I src/validate.py data/raw/cosmic2_nrt_2024_001
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abel_inversion import invert_profile, reference_radius  # noqa: E402

RES = Path("results")
CONVENTION = "rfict+rgeoid"
BANDS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 50), (50, 60)]
Z_STAR_KM = 20.0           # pre-registered (results/high_altitude_prediction.md)
REL_MIN_N = 0.05           # N-units. Non-binding guard against Ref <= 0, chosen after seeing min(Ref) = 0.058,
                           # so it excludes nothing here. Above ~40 km (N < 1) eps is dominated by the absolute
                           # high-altitude difference (dN ~ 1e-2) and is reported, not used to judge the inversion.
FIT_WINDOW = (40.0, 60.0)  # km impact height, option (b)
H_PIVOT = 50.0             # km, pivot of the exponential fit (decorrelates A and H)
TAIL_TOP = 150.0           # km, CDAAC's integration start (Sokolovskiy 2021, step 27)
TAIL_STEP = 0.02           # km, the file's impact-height spacing


# ------------------------------------------------------------------------------------------- inputs
def load_obs(ds) -> dict:
    """Arrays needed for the comparison, from an atmPrf xarray Dataset (no modification of the file)."""
    return {"stamp": str(ds.attrs.get("fileStamp", "?")),
            "R": reference_radius(ds.attrs, CONVENTION),
            "h_imp": ds["Impact_height"].values.astype(np.float64),
            "alpha": ds["Bend_ang"].values.astype(np.float64),
            "msl": ds["MSL_alt"].values.astype(np.float64),
            "ref": ds["Ref"].values.astype(np.float64)}


def finite_alpha(h, alpha):
    """Finite (h, alpha), ascending in h. Fails if the finite samples are not one contiguous block."""
    h, alpha = np.asarray(h, float), np.asarray(alpha, float)
    ok = np.isfinite(h) & np.isfinite(alpha)
    idx = np.flatnonzero(ok)
    if idx.size < 2 or idx[-1] - idx[0] + 1 != idx.size:
        raise ValueError("Bend_ang finite samples are not one contiguous block; no gap filling is done")
    o = np.argsort(h[ok])
    return h[ok][o], alpha[ok][o]


# ------------------------------------------------------------------------------------- option (b)
def _expo(h, A, H):
    return A * np.exp(-(h - H_PIVOT) / H)


def fit_exponential(h, alpha, window=FIT_WINDOW) -> dict:
    """Unweighted least-squares fit of alpha = A exp(-(h - 50)/H) over ``window`` (uses only Bend_ang)."""
    h, alpha = finite_alpha(h, alpha)
    k = (h >= window[0]) & (h <= window[1])
    p0 = (float(np.median(alpha[k])), 7.0)
    (A, H), cov = curve_fit(_expo, h[k], alpha[k], p0=p0, maxfev=10000)
    res = alpha[k] - _expo(h[k], A, H)
    return {"A_rad": float(A), "H_km": float(H), "A_se": float(np.sqrt(cov[0, 0])),
            "H_se": float(np.sqrt(cov[1, 1])), "resid_rms_rad": float(res.std()), "n_fit": int(k.sum())}


def build_variant(h, alpha, h_switch: float, fit: dict, top: float = TAIL_TOP, step: float = TAIL_STEP):
    """Observations at h <= h_switch, then the fitted exponential on a regular grid up to ``top``."""
    h, alpha = finite_alpha(h, alpha)
    keep = h <= h_switch + 1e-9
    h0, a0 = h[keep], alpha[keep]
    n_new = int(np.floor((top - h0[-1]) / step + 1e-9))
    h_new = h0[-1] + step * np.arange(1, n_new + 1)
    return np.concatenate((h0, h_new)), np.concatenate((a0, _expo(h_new, fit["A_rad"], fit["H_km"])))


# --------------------------------------------------------------------------------------- comparison
def interp_to_height(z_src, N_src, z_dst):
    """N at z_dst from (z_src, N_src): linear in ln N where both neighbours are > 0, else linear in N.

    z_src must be strictly increasing (a near-critical layer could break this; then we fail, not fix).
    Returns (N_dst, n_fallback). Points outside [z_src.min, z_src.max] are NaN.
    """
    z_src, N_src, z_dst = (np.asarray(v, float) for v in (z_src, N_src, z_dst))
    if np.any(np.diff(z_src) <= 0):
        raise ValueError("retrieved geometric height is not strictly increasing; inspect the profile")
    j = np.clip(np.searchsorted(z_src, z_dst) - 1, 0, z_src.size - 2)
    z0, z1, N0, N1 = z_src[j], z_src[j + 1], N_src[j], N_src[j + 1]
    w = (z_dst - z0) / (z1 - z0)
    pos = (N0 > 0) & (N1 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(pos, np.exp(np.log(np.where(pos, N0, 1)) * (1 - w) + np.log(np.where(pos, N1, 1)) * w),
                       N0 + w * (N1 - N0))
    inside = (z_dst >= z_src[0]) & (z_dst <= z_src[-1])
    out = np.where(inside, out, np.nan)
    return out, int(np.sum(inside & ~pos))


def compare(obs: dict, h_alpha, alpha, label: str) -> pd.DataFrame:
    """Invert (h_alpha, alpha) with obs['R'] and compare with obs['ref'] on obs['msl'] (Ref-valid rows)."""
    hf, _ = finite_alpha(obs["h_imp"], obs["alpha"])
    h_out = hf  # our N at the file's own impact heights (inside the observed range)
    r = invert_profile(h_alpha, alpha, obs["R"], h_out)
    rowv = np.isfinite(obs["ref"]) & np.isfinite(obs["msl"]) & np.isfinite(obs["h_imp"])
    msl, ref, hrow = obs["msl"][rowv], obs["ref"][rowv], obs["h_imp"][rowv]
    N_c, n_fb = interp_to_height(r["z"], r["N"], msl)
    # Same-row diagnostics. At a row the tangent point has x = a, so h_x = Impact_height and the rows are nodes of
    # r["h_x"] (interp is exact there). Rows outside our h_x range get NaN instead of a silently clamped value.
    inr = (hrow >= r["h_x"][0] - 1e-9) & (hrow <= r["h_x"][-1] + 1e-9)
    z_row = np.where(inr, np.interp(hrow, r["h_x"], r["z"]), np.nan)
    l_row = np.where(inr, np.interp(hrow, r["h_x"], r["ln_n"]), np.nan)
    l_cd = np.log1p(1e-6 * ref)
    # dz_row is NOT independent of the refractivity difference: z = h_x + expm1(-ln n)(R + h_x) at fixed h_x, so
    # a difference in ln n alone moves z by (R + h_x)(e^{-l_ours} - e^{-l_cdaac}) ~ -(R + h) d(ln n).
    # dz_geom_m is what remains: the height-conversion difference proper (R convention, CDAAC's z computation,
    # float32 storage of MSL_alt and Ref).
    dz_from_dlnn = (obs["R"] + hrow) * (np.exp(-l_row) - np.exp(-l_cd))
    df = pd.DataFrame({"case": label, "z_km": msl, "impact_height_km": hrow, "N_cdaac": ref, "N_ours": N_c,
                       "dz_row_m": (z_row - msl) * 1e3, "dlnn_row": l_row - l_cd,
                       "dz_geom_m": (z_row - msl - dz_from_dlnn) * 1e3})
    df["dN"] = df.N_ours - df.N_cdaac
    df["eps"] = np.where(df.N_cdaac >= REL_MIN_N, df.dN / df.N_cdaac, np.nan)
    df.attrs.update(n_fallback=n_fb, n_rel_excluded=int(np.sum(ref < REL_MIN_N)),
                    n_rows_excluded_invalid=int(np.sum(~rowv)), n_outside=int(np.isnan(N_c).sum()))
    return df.sort_values("z_km").reset_index(drop=True)


def band_metrics(z, v, bands=BANDS) -> pd.DataFrame:
    """n, mean bias, MAE, RMSE, max |v| of v (NaNs dropped) in each [lo, hi) band of z (last band closed)."""
    z, v = np.asarray(z, float), np.asarray(v, float)
    rows = []
    for i, (lo, hi) in enumerate(bands):
        k = (z >= lo) & ((z < hi) if i < len(bands) - 1 else (z <= hi)) & np.isfinite(v)
        x = v[k]
        rows.append({"band": f"{lo}-{hi}", "n": int(k.sum()),
                     "bias": x.mean() if x.size else np.nan, "mae": np.abs(x).mean() if x.size else np.nan,
                     "rmse": np.sqrt((x ** 2).mean()) if x.size else np.nan,
                     "maxabs": np.abs(x).max() if x.size else np.nan})
    return pd.DataFrame(rows)


def envelope_check(df: pd.DataFrame, stamp: str, env: pd.DataFrame, bands=BANDS) -> pd.DataFrame:
    """Per band: max |eps| / E_p(z) (primary envelope) and the fraction of samples above E_p."""
    E = np.interp(df.z_km, env.z_km, env[f"E50_{stamp}"])
    ratio = np.abs(df.eps) / E
    rows = []
    for i, (lo, hi) in enumerate(bands):
        k = (df.z_km >= lo) & ((df.z_km < hi) if i < len(bands) - 1 else (df.z_km <= hi)) & np.isfinite(ratio)
        rows.append({"band": f"{lo}-{hi}", "max_ratio_to_E": ratio[k].max() if k.any() else np.nan,
                     "frac_above_E": float((ratio[k] > 1).mean()) if k.any() else np.nan})
    return pd.DataFrame(rows)


def signature(d: pd.DataFrame, zmax: float = Z_STAR_KM) -> dict:
    """Which kind of error explains dN below zmax? (diagnostic added after the first run)

    * a difference in alpha well above the tangent point gives a slowly varying d(ln n) = dN 1e-6/(1 + N 1e-6):
      with a - x <= 150 km << x, the kernel ~ (2 x (a - x))^{-1/2} varies only with a - x (about 18 % for inputs
      near 70 km and x from 0 to 20 km), so eps = d(ln n) 1e6/N grows roughly as 1/N;
    * a height error dz gives eps ~ -dz/H, a radius error eps ~ -dR/2R: an almost constant eps.
    Least squares dN = c + b N over 0-zmax km. c (N-units) is the constant-d(ln n) part. b is NOT a clean
    height/radius term: mapping a constant d(ln n) at fixed x to fixed z gives dN ~ 1e6 d(ln n)(1 - 9.1e-4 N)
    (exponential, H = 7 km), i.e. b ~ -9.1e-4 c from a pure from-above difference.
    R2_const_dlnn / R2_const_eps: uncentered R^2 (1 - RSS / sum dN^2) of the one-term models dN = c and dN = b N.
    For any sign-consistent signal the wrong one-term model still reaches ~0.6 by construction
    ((sum N)^2 / (n sum N^2) for H = 7 km over 0-20 km); discrimination = one model near 1, the other near 0.6.
    """
    k = (d.z_km <= zmax) & np.isfinite(d.dN)
    N, dN = d.N_cdaac[k].to_numpy(), d.dN[k].to_numpy()
    dl = dN * 1e-6 / (1 + N * 1e-6)
    X = np.column_stack((np.ones_like(N), N))
    (c, b), *_ = np.linalg.lstsq(X, dN, rcond=None)
    ss_tot = np.sum(dN ** 2)
    rss_c = np.sum((dN - dN.mean()) ** 2)      # c-only model
    rss_b = np.sum((dN - N * (N @ dN) / (N @ N)) ** 2)  # b-only model
    eps = d.eps[k].to_numpy()
    return {"dlnn_mean": float(dl.mean()), "dlnn_cv": float(dl.std() / abs(dl.mean())),
            "eps_cv": float(eps.std() / abs(eps.mean())), "c_N": float(c), "b_rel": float(b),
            "R2_const_dlnn": float(1 - rss_c / ss_tot), "R2_const_eps": float(1 - rss_b / ss_tot)}


# --------------------------------------------------------------------------------------------- main
def run(rawdir: str) -> dict:
    from inspect_data import open_profile
    from inventory import load_inventory
    RES.mkdir(exist_ok=True)
    inv = load_inventory()
    env = pd.read_csv(RES / "cdaac_envelope.csv")
    metrics, fits, envrows, sigs, out = [], [], [], [], {}
    for f, stamp in zip(inv.file, inv.fileStamp):
        ds = open_profile(Path(rawdir) / f)
        obs = load_obs(ds)
        assert obs["stamp"] == stamp
        h, a = finite_alpha(obs["h_imp"], obs["alpha"])
        fit = fit_exponential(h, a)
        fits.append({"fileStamp": stamp, **fit})
        cases = {"a": (h, a), "b1": build_variant(h, a, 60.0, fit), "b2": build_variant(h, a, h[-1], fit)}
        dfs = []
        for label, (hh, aa) in cases.items():
            d = compare(obs, hh, aa, label)
            dfs.append(d)
            print(f"{stamp} case {label}: rows {len(d)}, ln-interp fallback {d.attrs['n_fallback']}, "
                  f"rel. excluded (Ref<{REL_MIN_N}) {d.attrs['n_rel_excluded']}, invalid rows excluded "
                  f"{d.attrs['n_rows_excluded_invalid']}, outside our z-range {d.attrs['n_outside']}; "
                  f"max|dz_row| {np.nanmax(np.abs(d.dz_row_m)) * 100:.2f} cm, "
                  f"max|dz_geom| (dz_row minus the part due to d(ln n)) {np.nanmax(np.abs(d.dz_geom_m)) * 1e3:.2f} mm")
            for qty in ("dN", "eps"):
                m = band_metrics(d.z_km, d[qty])
                m.insert(0, "quantity", qty); m.insert(0, "case", label); m.insert(0, "fileStamp", stamp)
                metrics.append(m)
            sigs.append({"fileStamp": stamp, "case": label, **signature(d)})
            ec = envelope_check(d, stamp, env)
            ec.insert(0, "case", label); ec.insert(0, "fileStamp", stamp)
            envrows.append(ec)
        allc = pd.concat(dfs)
        allc.to_csv(RES / f"cdaac_comparison_{stamp}.csv", index=False, float_format="%.8g")
        out[stamp] = allc
        ds.close()
    # pooled over the 5 profiles
    pooled = pd.concat(out.values())
    for label in ("a", "b1", "b2"):
        p = pooled[pooled.case == label]
        for qty in ("dN", "eps"):
            m = band_metrics(p.z_km, p[qty])
            m.insert(0, "quantity", qty); m.insert(0, "case", label); m.insert(0, "fileStamp", "ALL")
            metrics.append(m)
    M = pd.concat(metrics, ignore_index=True)
    M.to_csv(RES / "cdaac_metrics_by_band.csv", index=False, float_format="%.6g")
    F = pd.DataFrame(fits)
    F.to_csv(RES / "cdaac_sensitivity_b_fits.csv", index=False, float_format="%.6g")
    EC = pd.concat(envrows, ignore_index=True)
    EC.to_csv(RES / "cdaac_envelope_check.csv", index=False, float_format="%.4g")
    S = pd.DataFrame(sigs)
    S.to_csv(RES / "cdaac_signature.csv", index=False, float_format="%.4g")
    return {"metrics": M, "fits": F, "env": EC, "sig": S, "profiles": out}


def report(R: dict) -> None:
    M, EC = R["metrics"], R["env"]
    pd.set_option("display.width", 200)
    fmt = {"bias": "{:+.2e}".format, "mae": "{:.2e}".format, "rmse": "{:.2e}".format, "maxabs": "{:.2e}".format}
    for case in ("a", "b1", "b2"):
        print(f"\n===== case {case}: relative error eps = dN/N_CDAAC by band (km MSL) =====")
        sub = M[(M.case == case) & (M.quantity == "eps")]
        print(sub.drop(columns=["case", "quantity"]).to_string(index=False, formatters=fmt))
        print(f"\n----- case {case}: absolute error dN (N-units) by band -----")
        sub = M[(M.case == case) & (M.quantity == "dN")]
        print(sub.drop(columns=["case", "quantity"]).to_string(index=False, formatters=fmt))
    print("\n===== envelope check, case a (max |eps| / E_p; pre-registered z* = 20 km) =====")
    e = EC[EC.case == "a"].pivot(index="band", columns="fileStamp", values="max_ratio_to_E")
    e = e.reindex([f"{lo}-{hi}" for lo, hi in BANDS])
    print(e.to_string(float_format=lambda x: f"{x:.3g}"))
    print("\n===== error signature below z* (0-20 km): constant d(ln n) [from above] vs constant eps [height/radius] =====")
    print(R["sig"].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\n===== option (b) fits over 40-60 km (Bend_ang only) =====")
    print(R["fits"].to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def main(rawdir: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # surface any numerical warning instead of hiding it
        R = run(rawdir)
    report(R)
    print("\nwrote results/cdaac_comparison_<stamp>.csv, cdaac_metrics_by_band.csv, cdaac_envelope_check.csv, "
          "cdaac_signature.csv, cdaac_sensitivity_b_fits.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/cosmic2_nrt_2024_001")
