"""Which reference radius do the COSMIC-2 heights use: rfict or rfict + rgeoid?

Physics. If ``Impact_height`` = a - R and ``MSL_alt`` = z = r - R share one reference radius R, then
at a tangent point (a = n r):

    Impact_height - MSL_alt = a - r = (n - 1) r = (n - 1)(R + z)
    =>  R_hat = (Impact_height - MSL_alt) / (n - 1) - MSL_alt,     n - 1 = Ref * 1e-6.

Every sample therefore gives its own estimate of R. Only samples with Ref > 100 N are used, where
(n - 1) >= 1e-4. Float32 rounding of the heights (half-ulp up to ~4.8e-7 km near 8-10 km) maps to up to
~10 m in a single R_hat sample; the per-profile median over hundreds of samples is far more precise.
This uses CDAAC's own Ref, so it tests the *geometry convention* only, not our inversion.

Second check: our refractive_to_geometric_height(Impact_height, ln(1 + Ref 1e-6), R) must reproduce
MSL_alt for the right R. It is weakly discriminating: a wrong R by u shifts z by only (n-1) u <~ 3 cm.

Usage: ../.venv/bin/python -I src/geometry_check.py data/raw/cosmic2_nrt_2024_001
Writes results/reference_radius_check.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abel_inversion import CONVENTIONS, reference_radius, refractive_to_geometric_height  # noqa: E402
from inspect_data import open_profile  # noqa: E402

N_MIN = 100.0  # N-units, threshold for the R_hat estimate


def check_file(path: Path) -> dict:
    ds = open_profile(path)
    try:
        h_a = ds["Impact_height"].values.astype(np.float64)
        z = ds["MSL_alt"].values.astype(np.float64)
        N = ds["Ref"].values.astype(np.float64)
        attrs = dict(ds.attrs)
    finally:
        ds.close()
    row = {"fileStamp": attrs["fileStamp"], "bad": attrs["bad"], "rfict_km": float(attrs["rfict"]),
           "rgeoid_km": float(attrs["rgeoid"])}
    ok = np.isfinite(h_a) & np.isfinite(z) & np.isfinite(N)
    hi = ok & (N > N_MIN)
    row["n_Rhat"] = int(hi.sum())
    if hi.sum() >= 10:
        Rhat = (h_a[hi] - z[hi]) / (N[hi] * 1e-6) - z[hi]
        row["Rhat_minus_rfict_median_km"] = float(np.median(Rhat) - row["rfict_km"])
        row["Rhat_sd_km"] = float(np.std(Rhat))
    else:
        row["Rhat_minus_rfict_median_km"] = np.nan
        row["Rhat_sd_km"] = np.nan
    lnn = np.log1p(N[ok] * 1e-6)
    for conv in CONVENTIONS:
        R = reference_radius(attrs, conv)
        dz = refractive_to_geometric_height(h_a[ok], lnn, R) - z[ok]
        key = conv.replace("+", "_plus_")
        row[f"Rhat_resid_{key}_m"] = 1e3 * (row["Rhat_minus_rfict_median_km"] + row["rfict_km"] - R)
        row[f"z_maxabs_{key}_m"] = float(1e3 * np.max(np.abs(dz)))
        row[f"z_rms_{key}_m"] = float(1e3 * np.sqrt(np.mean(dz ** 2)))
    return row


def main(rawdir: str) -> pd.DataFrame:
    files = sorted(Path(rawdir).glob("atmPrf_*"))
    df = pd.DataFrame([check_file(f) for f in files])
    out = Path("results/reference_radius_check.csv")
    df.to_csv(out, index=False, float_format="%.6g")
    qc = df[(df["bad"] == "0") & df["Rhat_minus_rfict_median_km"].notna()]
    slope, icpt = np.polyfit(qc["rgeoid_km"], qc["Rhat_minus_rfict_median_km"], 1)
    pd.set_option("display.width", 200)
    print(f"profiles: {len(df)} total, {len(qc)} QC-passed with >= 10 samples of Ref > {N_MIN:g}")
    print(f"rgeoid range (QC-passed): {qc['rgeoid_km'].min():+.4f} .. {qc['rgeoid_km'].max():+.4f} km")
    print(f"regression of median(R_hat) - rfict on rgeoid: slope = {slope:.4f}, intercept = {1e3 * icpt:+.2f} m")
    print(f"median within-profile sd of R_hat: {1e3 * qc['Rhat_sd_km'].median():.2f} m")
    for conv in CONVENTIONS:
        key = conv.replace("+", "_plus_")
        r = qc[f"Rhat_resid_{key}_m"]
        print(f"[{conv:>12}] R_hat - R: median |.| = {r.abs().median():8.3f} m, max |.| = {r.abs().max():8.3f} m;"
              f"  z round trip: median max|dz| = {qc[f'z_maxabs_{key}_m'].median():.4f} m,"
              f" max = {qc[f'z_maxabs_{key}_m'].max():.4f} m")
    worst = qc.sort_values("z_maxabs_rfict_plus_rgeoid_m", ascending=False).head(4)
    print("largest z round-trip residuals (rfict+rgeoid):")
    print(worst[["fileStamp", "rgeoid_km", "Rhat_sd_km", "Rhat_resid_rfict_plus_rgeoid_m",
                 "z_maxabs_rfict_plus_rgeoid_m", "z_rms_rfict_plus_rgeoid_m"]].to_string(index=False))
    print("where are the largest residuals? (samples with |dz| > 0.05 m, rfict+rgeoid)")
    for stamp in worst["fileStamp"].head(2):
        ds = open_profile(next(Path(rawdir).glob(f"atmPrf_{stamp}*")))
        h_a, z = ds["Impact_height"].values.astype(float), ds["MSL_alt"].values.astype(float)
        N, R = ds["Ref"].values.astype(float), reference_radius(ds.attrs, "rfict+rgeoid")
        ds.close()
        ok = np.isfinite(N)
        dz = refractive_to_geometric_height(h_a[ok], np.log1p(N[ok] * 1e-6), R) - z[ok]
        big = np.abs(dz) > 5e-5
        zz = z[ok]
        n_rep = int(np.sum(np.diff(zz) == 0.0))
        print(f"  {stamp}: {big.sum()} samples, MSL_alt = {np.unique(np.round(zz[big], 4))} km,"
              f" dz = {np.round(1e3 * dz[big], 3)} m; repeated consecutive MSL_alt values in profile: {n_rep}")
    print("wrote", out)
    return df


if __name__ == "__main__":
    main(sys.argv[1])
