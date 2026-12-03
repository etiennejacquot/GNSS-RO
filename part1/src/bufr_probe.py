"""Does the CDAAC bfrPrf (WMO BUFR) product carry a different (optimized) bending angle?

Source: bfrPrf_nrt_2024_001.tar.gz (52 059 675 B by HTTP HEAD), first 1 MiB only (src/download_data.py), which
contains all 5 selected occultations. Decoded with ecCodes (pip wheel inside .venv; the C library is bundled).

Everything about the file layout is read from the decoded messages, not assumed:
  * unexpandedDescriptors = 310026; per level, ``meanFrequency`` (Hz) is replicated 3 times (1.5e9, 1.2e9, 0);
    each replication holds ``impactParameter`` (m, absolute), ``bendingAngle`` (rad) and a second
    ``bendingAngle`` qualified by ``firstOrderStatistics`` = 13 (its meaning is from WMO code table 0 08 023,
    not looked up here: UNCONFIRMED, not used). Missing values decode as -1e100.
  * ``earthLocalRadiusOfCurvature`` (m) and ``geoidUndulation`` (m) are compared with atmPrf rfict and rgeoid.

Test: interpolate the atmPrf Bend_ang1/Bend_ang2/Bend_ang (20 m grid, impact parameter a = rfict + rgeoid +
Impact_height) to the BUFR impact parameters and difference them for each BUFR frequency. If the 0 Hz BUFR profile
equals Bend_ang to within the BUFR resolution (scale of bendingAngle), it is the same observational L3 profile.
Then repeat the optimization diagnostic of inspect_data.py on it: alpha <= 0 samples above 65 km impact height.

Decisive test for "optimized or not" (only possible below the BUFR top, 59.9 km): over 45-60 km, compare
RMS(BUFR 0 Hz - Bend_ang) with the observational noise RMS(Bend_ang - smooth exponential fit). CDAAC's optimization
(merge with a fitted first guess over 35-60 km, with climatology over 55-65 km; Sokolovskiy 2021, step 26)
would make the difference comparable to that noise; a copy of the observation makes it ~ the BUFR quantization
(scale 8: 1e-8 rad step, RMS 1e-8/sqrt(12) = 2.9e-9 rad).

Usage: ../.venv/bin/python -I src/bufr_probe.py
Writes results/cdaac_bufr_probe.csv and results/cdaac_bufr_probe.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abel_inversion import reference_radius  # noqa: E402
from inspect_data import open_profile  # noqa: E402
from inventory import load_inventory  # noqa: E402
from validate import _expo, fit_exponential  # noqa: E402

RAW = Path("data/raw/cosmic2_nrt_2024_001")
BUFR = Path("data/raw/cosmic2_nrt_2024_001_bfrPrf")
RES = Path("results")
MISSING = -1e99
BANDS_KM = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 60)]


def read_bufr(path: Path) -> dict:
    """Decode one bfrPrf file (exactly one message expected). Returns per-frequency level arrays."""
    import eccodes as ec
    with path.open("rb") as fh:
        h = ec.codes_bufr_new_from_file(fh)
        if h is None:
            raise ValueError(f"no BUFR message in {path}")
        if ec.codes_bufr_new_from_file(fh) is not None:
            raise ValueError(f"more than one message in {path}")
    try:
        ec.codes_set(h, "unpack", 1)
        desc = list(ec.codes_get_array(h, "unexpandedDescriptors"))
        freq = np.asarray(ec.codes_get_array(h, "meanFrequency"), float)
        a = np.asarray(ec.codes_get_array(h, "impactParameter"), float)
        ba = np.asarray(ec.codes_get_array(h, "bendingAngle"), float)
        units = {k: ec.codes_get(h, f"#1#{k}->units") for k in ("meanFrequency", "impactParameter", "bendingAngle")}
        meta = {k: float(ec.codes_get(h, k)) for k in ("earthLocalRadiusOfCurvature", "geoidUndulation")}
        meta["qc_flags"] = int(ec.codes_get(h, "radioOccultationDataQualityFlags"))
        meta["n_levels"] = int(freq.size // 3)
    finally:
        ec.codes_release(h)
    # observed order per replication: meanFrequency, impactParameter, bendingAngle(value), [stat], bendingAngle(2nd)
    if ba.size != 2 * a.size or freq.size != a.size:
        raise ValueError("unexpected replication structure")
    val = ba[0::2]
    out = {"descriptors": desc, "units": units, **meta}
    for f in np.unique(freq):
        k = freq == f
        aa, vv = a[k], val[k]
        ok = (aa > MISSING) & (vv > MISSING)
        out[f"f{f:.3g}"] = (aa[ok], vv[ok])
    return out


def compare_one(fname: str) -> tuple[list[dict], dict]:
    ds = open_profile(RAW / fname)
    stamp = ds.attrs["fileStamp"]
    R = reference_radius(ds.attrs, "rfict+rgeoid")
    a_atm = (R + ds["Impact_height"].values.astype(float)) * 1e3  # m
    o = np.argsort(a_atm)
    b = read_bufr(BUFR / fname.replace("atmPrf_", "bfrPrf_").replace("_nc", "_bufr"))
    info = {"fileStamp": stamp, "n_levels": b["n_levels"], "qc_flags": b["qc_flags"],
            "rcurv_bufr_minus_rfict_m": b["earthLocalRadiusOfCurvature"] - float(ds.attrs["rfict"]) * 1e3,
            "geoid_bufr_minus_rgeoid_m": b["geoidUndulation"] - float(ds.attrs["rgeoid"]) * 1e3,
            "units": b["units"], "descriptors": b["descriptors"]}
    rows = []
    for fkey in [k for k in b if k.startswith("f")]:
        ab, vb = b[fkey]
        h_b = ab / 1e3 - R  # impact height (km), atmPrf convention
        inside = (ab >= a_atm[o][0]) & (ab <= a_atm[o][-1])
        for var in ("Bend_ang1", "Bend_ang2", "Bend_ang"):
            va = ds[var].values.astype(float)[o]
            ok = np.isfinite(va)
            vi = np.interp(ab, a_atm[o][ok], va[ok], left=np.nan, right=np.nan)
            m = inside & np.isfinite(vi) & (ab >= a_atm[o][ok][0]) & (ab <= a_atm[o][ok][-1])
            d = vb[m] - vi[m]
            rows.append({"fileStamp": stamp, "bufr_freq": fkey, "atmprf_var": var, "n": int(m.sum()),
                         "h_min_km": h_b[m].min() if m.any() else np.nan,
                         "h_max_km": h_b[m].max() if m.any() else np.nan,
                         "max_abs_diff_rad": np.abs(d).max() if m.any() else np.nan,
                         "rms_diff_rad": np.sqrt(np.mean(d ** 2)) if m.any() else np.nan,
                         "max_rel_diff": np.max(np.abs(d) / np.maximum(np.abs(vi[m]), 1e-12)) if m.any() else np.nan})
        hi = h_b > 65.0
        info[f"{fkey}_h_range_km"] = (round(float(h_b.min()), 3), round(float(h_b.max()), 3))
        info[f"{fkey}_n_above65"] = int(hi.sum())
        info[f"{fkey}_nonpositive_above65"] = int(np.sum(vb[hi] <= 0))
        info[f"{fkey}_nonpositive_all"] = int(np.sum(vb <= 0))
    # f0 vs Bend_ang by impact-height band, and the 45-60 km noise comparison
    ab, vb = b["f0"]
    hb = ab / 1e3 - R
    h_at, al = ds["Impact_height"].values.astype(float), ds["Bend_ang"].values.astype(float)
    oh = np.argsort(h_at)
    vi = np.interp(hb, h_at[oh], al[oh])
    for lo, hi in BANDS_KM:
        k = (hb >= lo) & (hb < hi)
        d = vb[k] - vi[k]
        info[f"f0_vs_Bend_ang_{lo}-{hi}km"] = {"n": int(k.sum()), "rms_rad": float(np.sqrt(np.mean(d ** 2))),
                                              "median_abs_rel": float(np.median(np.abs(d / vi[k])))}
    fit = fit_exponential(h_at, al)
    kk = (h_at >= 45) & (h_at <= 60)
    info["obs_noise_45_60_rad"] = float((al[kk] - _expo(h_at[kk], fit["A_rad"], fit["H_km"])).std())
    info["ratio_bufr_diff_to_noise_45_60"] = info["f0_vs_Bend_ang_45-60km"]["rms_rad"] / info["obs_noise_45_60_rad"]
    ds.close()
    return rows, info


def main():
    inv = load_inventory()
    rows, infos = [], []
    for f in inv.file:
        r, i = compare_one(f)
        rows += r
        infos.append(i)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "cdaac_bufr_probe.csv", index=False, float_format="%.4g")
    lines = ["bfrPrf probe (src/bufr_probe.py)", ""]
    for i in infos:
        lines.append(f"{i['fileStamp']}: descriptors {i['descriptors']}, levels {i['n_levels']}, QC flags {i['qc_flags']}, "
                     f"units {i['units']}")
        lines.append(f"   BUFR earthLocalRadiusOfCurvature - rfict = {i['rcurv_bufr_minus_rfict_m']:+.3f} m; "
                     f"geoidUndulation - rgeoid = {i['geoid_bufr_minus_rgeoid_m']:+.4f} m")
        for k, v in i.items():
            if k.startswith(("f", "obs_", "ratio_")) and k != "fileStamp":
                lines.append(f"   {k} = {v}")
    lines += ["", "Differences BUFR minus atmPrf (atmPrf interpolated to the BUFR impact parameters):",
              df.to_string(index=False, float_format=lambda x: f"{x:.3g}")]
    txt = "\n".join(lines)
    (RES / "cdaac_bufr_probe.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
