"""Part 2: evidence for (do 37 pressure levels suffice, or are ERA5 model levels needed?).
No download: uses the ERA5 files, the CDAAC G11 profile and the transcribed L137 table.

E1 Level spacing: the 37 pressure levels in the G11 column (s = 0 of the plane, mid-time) vs the L137 full levels
   in the same column (p_f from a, b and the column's surface pressure, heights from the column's own p(z)), and the
   official L137 table (ICAO standard atmosphere). [results/plane_e1_level_spacing.csv]
E2 ERA5 thickness residual: ln-p thickness predicted with T_v linear in h between adjacent levels vs ERA5's own
   geopotential, per layer, whole domain, 23 and 00 UTC; equivalent layer-mean T_v error.
                                                                                     [results/plane_e2_thickness_residual.csv]
E3 Exact synthetic columns sampled at the 37 levels and at the L137 levels, reconstructed with the same hypsometric
   scheme: errors in N, dN/dz and bending angle (Part 1 forward_alpha). [results/plane_e3_synthetic_levels.csv]
E4 Realistic-structure proxy: CDAAC G11 Ref(z) sampled at the 37-level and L137 heights of the G11 column,
   reconstructed LOG-LINEARLY (no T, q available, so not the production hypsometric scheme): errors in N, dN/dz,
   bending. E3 also reports log-linear reconstructions ("_loglin") so the scheme's own bias can be separated from the
   level spacing. Caveat: the proxy is itself an Abel retrieval (smoothed, and biased low in the lowest km). [results/plane_e4_cdaac_proxy.csv]
E5 Super-refraction (dN/dz < -1e6 n/r) at 37-level resolution: whole domain, G11 column; plus E3's boundary-layer
   column (truth vs reconstructions). [results/plane_e5_superrefraction.csv]
Usage (from part2/): ../.venv/bin/python -I src/levels_evidence.py > results/plane_levels_evidence_stdout.txt
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import atmosphere2d as A  # noqa: E402
import collocate as C  # noqa: E402
import era5_download as dl  # noqa: E402
import era5_refractivity as er  # noqa: E402
import era5_compare as M  # noqa: E402
import plane as P  # noqa: E402
from part1.src.forward_model import forward_alpha  # noqa: E402

RES = Path("results")
ERA5_DIR = Path("data/raw/era5_plev")
L137 = Path("the project notes")
LAT_REF = -17.4089
R_REF = 6366.2196
SP_BANDS = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 45)]
BANDS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 40)]
HA = np.round(np.arange(3.0, 40.01, 0.5), 10)   # impact heights a - R; below ~2.5 km the tangent point is underground


def l137_full_levels(ps_hpa):
    t = pd.read_csv(L137, comment="#")
    ph = t.a_Pa.values / 100.0 + t.b.values * ps_hpa
    return 0.5 * (ph[1:] + ph[:-1])                       # n = 1..137, top -> bottom


def spacing_by_band(z, bands):
    z = np.sort(z)
    mid, dz = 0.5 * (z[1:] + z[:-1]), np.diff(z)
    return [np.median(dz[(mid >= lo) & (mid < hi)]) if np.any((mid >= lo) & (mid < hi)) else np.nan for lo, hi in bands]


# ----------------------------------------------------------------------------------------- E1
def e1(ds, F, g, t_s):
    lat, lon = P.column_positions(g, np.array([0.0]))
    H = A.horizontal_columns(ds, F, lat, lon, t_s, "bicubic")
    v = H["valid"][:, 0]
    z37 = C.to_geometric(H["h"][v, 0], lat[0], "ropp")
    zf = np.round(np.arange(0.0, 80.0, 0.005), 10)
    p, T, q, _ = A.column_state(H["h"][:, 0], H["T"][:, 0], H["q"][:, 0], F["p"], v, H["hs"][0], H["ps"][0],
                                H["Ts"][0], H["qs"][0], A.column_heights(zf, lat[0]))
    ok = np.isfinite(p)
    pf = l137_full_levels(H["ps"][0])
    zl = np.interp(-np.log(pf), -np.log(p[ok]), zf[ok], left=np.nan, right=np.nan)
    above_era5 = pf < 1.0
    t = pd.read_csv(L137, comment="#")
    zicao = t.geometric_altitude_m.values[1:] / 1000.0
    rows = []
    for (lo, hi), a, b, c in zip(SP_BANDS, spacing_by_band(z37, SP_BANDS), spacing_by_band(zl[np.isfinite(zl)], SP_BANDS),
                                 spacing_by_band(zicao, SP_BANDS)):
        rows.append({"band_km": f"{lo}-{hi}", "median_dz_37PL_G11_m": 1e3 * a, "median_dz_L137_G11_m": 1e3 * b,
                     "median_dz_L137_ICAO_table_m": 1e3 * c, "ratio_37_over_L137": a / b,
                     "n_37PL": int(((z37 >= lo) & (z37 < hi)).sum()), "n_L137": int(((zl >= lo) & (zl < hi)).sum())})
    d = xr.open_dataset(P.atmprf_path(M.STAMP))
    trh = float(d.attrs["trhcp"])
    below, abovez = z37[z37 < trh].max(), z37[z37 > trh].min()
    lev = {"z37_km": z37, "zL137_km": zl, "p37_hPa": F["p"][v], "pL137_hPa": pf, "L137_above_1hPa": int(above_era5.sum()), "cold_point_km": trh,
           "cold_point_T_C": float(d.attrs["trtcp"]), "PL_gap_around_cold_point_km": (below, abovez),
           "L137_in_gap": int(((zl > below) & (zl < abovez)).sum())}
    return pd.DataFrame(rows), lev


# ----------------------------------------------------------------------------------------- E2
def e2(F):
    rows = []
    for it, lab in ((1, "23UTC"), (2, "00UTC")):
        res, pl, pu = A.thickness_residual_pct(F, it)
        o = np.argsort(-F["p"])
        Tv = er.virtual_temperature(F["T"][it][o], F["q"][it][o])
        Tm = 0.5 * (Tv[1:] + Tv[:-1])
        for k in range(res.shape[0]):
            r = res[k]
            m = np.isfinite(r)
            if not m.any():
                continue
            rows.append({"hour": lab, "p_lower_hPa": pl[k], "p_upper_hPa": pu[k], "n": int(m.sum()),
                         "median_abs_pct": np.median(np.abs(r[m])), "p95_abs_pct": np.percentile(np.abs(r[m]), 95),
                         "max_abs_pct": np.abs(r[m]).max(), "median_signed_pct": np.median(r[m]),
                         "median_abs_Tv_equiv_K": np.median(np.abs(r[m]) / 100.0 * Tm[k][m])})
    df = pd.DataFrame(rows)
    allr = np.concatenate([A.thickness_residual_pct(F, it)[0].ravel() for it in (1, 2)])
    allr = np.abs(allr[np.isfinite(allr)])
    return df, {"median_abs_pct": float(np.median(allr)), "p99_abs_pct": float(np.percentile(allr, 99)),
                "max_abs_pct": float(allr.max())}


# ----------------------------------------------------------------------------------------- E3
def exact_column(Tfun, qfun, htop=60.0, dh=0.0025):
    """Exact moist hydrostatic column in geopotential height h [km] (cumulative trapezoid on a 2.5 m grid)."""
    from scipy.integrate import cumulative_trapezoid
    h = np.arange(0.0, htop + dh / 2, dh)
    T, q = Tfun(h), qfun(h)
    lnp = np.log(1013.25) - er.G0 / er.R_D * 1000.0 * cumulative_trapezoid(1.0 / er.virtual_temperature(T, q), h,
                                                                           initial=0.0)
    return h, T, q, lnp


def kinked_T(h):
    return np.where(h < 17, 300 - 6.5 * h, np.where(h < 32, 189.5 + 1.5 * (h - 17), 212 + 2.8 * (h - 32)))


def softplus(x, w):
    return w * np.log1p(np.exp(x / w))


COLUMNS = {
    "kinked_dry": (kinked_T, lambda h: np.zeros_like(h)),
    "smoothed_dry": (lambda h: 300 - 6.5 * h + 8.0 * softplus(h - 17, 0.5) + 1.3 * softplus(h - 32, 0.5),
                     lambda h: np.zeros_like(h)),
    "kinked_moist_layer": (kinked_T, lambda h: 0.016 * np.exp(-h / 2.2) * (1 + 0.6 * np.exp(-0.5 * ((h - 3.0) / 0.6) ** 2))
                           + 3e-6),
    # boundary-layer top: humidity drops by 0.002 kg/kg over ~0.2 km at 0.9 km with a 2 K temperature inversion;
    # sized to stay sub-critical (min dN/dz > -157 N/km) so the spherical forward model is valid. A first version
    # (0.003 kg/kg over 0.1 km) reached -272 N/km (super-refractive) and was replaced.
    "bl_top_inversion": (lambda h: kinked_T(h) + 1.0 * (1 + np.tanh((h - 0.9) / 0.1)),
                         lambda h: (0.017 - 0.001 * (1 + np.tanh((h - 0.9) / 0.1))) * np.exp(-np.maximum(h - 0.9, 0) / 2.2)
                         + 3e-6),
}


def sample_and_reconstruct(h, T, q, lnp, p_lev, hout):
    """Sample the exact column at pressure levels p_lev (hPa), reconstruct with the hypsometric scheme at hout."""
    lev = p_lev[(p_lev < 1013.25) & (p_lev > np.exp(lnp[-1]))]
    hk = np.interp(-np.log(lev), -lnp, h)
    Tk, qk = np.interp(hk, h, T), np.interp(hk, h, q)
    p, Tr, qr, _ = A.column_state(hk, Tk, qk, lev, np.ones(lev.size, bool), 0.0, 1013.25, T[0], q[0], hout,
                                  background=False)
    return er.refractivity(p, Tr, er.vapour_pressure(q=qr, p_hpa=p)), hk


def model_from(z, N, z_splice=45.0, N_truth=None):
    """TabulatedN on z [km] with truth spliced above z_splice and an exponential tail above the grid."""
    NN = N.copy()
    if N_truth is not None:
        NN[z > z_splice] = N_truth[z > z_splice]
    sl = (np.log(NN[-1]) - np.log(NN[-2])) / (z[-1] - z[-2])
    tail = lambda zz: (float(NN[-1] * np.exp(sl * (zz - z[-1]))), float(NN[-1] * sl * np.exp(sl * (zz - z[-1]))))  # noqa: E731
    return A.TabulatedN(z, NN, tail=tail)


QUAD_WARNINGS = []


def alpha(model, ha):
    """Part 1 forward_alpha; quadrature warnings are counted (reported per comparison), not hidden."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = forward_alpha(model, ha, R=R_REF)
    QUAD_WARNINGS.append(len(w))
    return a


def compare_profiles(z, N_true, recon, ha):
    """recon: dict name -> N on z. Rows per band: N and dN/dz errors binned by height z, alpha errors binned by
    impact height a - R (same band limits). Also returns the alpha arrays."""
    dz_true = np.gradient(N_true, z)
    a_true = alpha(model_from(z, N_true), ha)
    w_true = QUAD_WARNINGS[-1]
    out, al = [], {"truth": a_true}
    for name, Nr in recon.items():
        a = alpha(model_from(z, Nr, N_truth=N_true), ha)
        w_r = QUAD_WARNINGS[-1]
        al[name] = a
        dz_r = np.gradient(Nr, z)
        r = 100.0 * (Nr / N_true - 1.0)
        ra = 100.0 * (a / a_true - 1.0)
        for lo, hi in BANDS:
            m = (z >= lo) & (z < hi) & np.isfinite(Nr)
            mh = (ha >= lo) & (ha < hi)
            out.append({"levels": name, "band_km": f"{lo}-{hi}", "N_mean_err_pct": r[m].mean(),
                        "N_max_abs_err_pct": np.abs(r[m]).max(),
                        "dNdz_rms_err_N_per_km": np.sqrt(np.mean((dz_r[m] - dz_true[m]) ** 2)),
                        "dNdz_min_true": dz_true[m].min(), "dNdz_min_recon": dz_r[m].min(),
                        "alpha_rms_err_pct": np.sqrt(np.mean(ra[mh] ** 2)) if mh.any() else np.nan,
                        "alpha_max_abs_err_pct": np.abs(ra[mh]).max() if mh.any() else np.nan,
                        "quad_warnings_truth_recon": f"{w_true}/{w_r}"})
    return out, al


def e3():
    p37 = np.array([float(x) for x in dl.LEVELS])
    pL = l137_full_levels(1013.25)
    z = np.round(np.arange(0.0, 60.0, 0.01), 10)
    rows, alphas = [], {}
    for name, (Tf, qf) in COLUMNS.items():
        h, T, q, lnp = exact_column(Tf, qf)
        hz = er.geopotential_from_geometric_ropp(z, LAT_REF)
        pt = np.exp(np.interp(hz, h, lnp))
        Tt, qt = np.interp(hz, h, T), np.interp(hz, h, q)
        N_true = er.refractivity(pt, Tt, er.vapour_pressure(qt, pt))
        recon = {lab: sample_and_reconstruct(h, T, q, lnp, pl_, hz)[0] for lab, pl_ in (("37PL", p37), ("L137", pL))}
        # log-linear-in-z reconstruction of the same samples (the scheme E4 must use): measures the scheme's own bias
        for lab, pl_ in (("37PL", p37), ("L137", pL)):
            lev = pl_[(pl_ < 1013.25) & (pl_ > np.exp(lnp[-1]))]
            hk = np.interp(-np.log(lev), -lnp, h)
            Nk = er.refractivity(lev, np.interp(hk, h, T), er.vapour_pressure(np.interp(hk, h, q), lev))
            zk = er.geometric_height_ropp(np.r_[0.0, hk], LAT_REF)
            lnNk = np.log(np.r_[N_true[0], Nk])
            o = np.argsort(zk)
            recon[f"{lab}_loglin"] = np.where(z <= zk.max(), np.exp(np.interp(z, zk[o], lnNk[o])), np.nan)
        m = z <= 45.0
        for lab in recon:                                # above 45 km: truth (both), so the comparison is 0-45 km
            recon[lab] = np.where(m, recon[lab], N_true)
        rr, al = compare_profiles(z, N_true, recon, HA)
        rows += [{"column": name, **r} for r in rr]
        alphas[name] = al
    return pd.DataFrame(rows), alphas


# ----------------------------------------------------------------------------------------- E4
def e4(lev):
    d = xr.open_dataset(P.atmprf_path(M.STAMP))
    z = d.MSL_alt.values.astype(float)
    N = d.Ref.values.astype(float)
    ok = np.isfinite(z) & np.isfinite(N)
    o = np.argsort(z[ok])
    z, N = z[ok][o], N[ok][o]
    keep = np.r_[True, np.diff(z) > 1e-6]
    z, N = z[keep], N[keep]
    zg = np.round(np.arange(np.ceil(z[0] * 100) / 100, 59.9, 0.01), 10)
    N_true = np.exp(np.interp(zg, z, np.log(N)))                      # CDAAC profile on a 10 m grid (log-linear)
    recon = {}
    for lab, zk in (("37PL", lev["z37_km"]), ("L137", lev["zL137_km"])):
        zk = np.sort(zk[np.isfinite(zk) & (zk >= zg[0]) & (zk <= zg[-1])])
        zk = np.unique(np.r_[zg[0], zk])                                 # lowest CDAAC point as the surface node
        Nk = np.exp(np.interp(zk, zg, np.log(N_true)))
        r = np.exp(np.interp(zg, zk, np.log(Nk)))
        recon[lab] = np.where(zg <= min(45.0, zk[-1]), r, N_true)
    ha = HA[HA >= 3.0]
    rows, al = compare_profiles(zg, N_true, recon, ha)
    return pd.DataFrame(rows), {"ha": ha, **al}, (float(zg[0]), float(np.median(np.diff(z[z < 10]))))


# ----------------------------------------------------------------------------------------- E5
def e5(ds, F, g, t_s, e3df):
    rows = []
    for it, lab in ((1, "23UTC"), (2, "00UTC")):
        o = np.argsort(-F["p"])
        lat = ds.latitude.values[:, None] * np.ones((1, ds.longitude.size))
        z = C.to_geometric(F["h"][it][o], lat[None], "ropp")
        N = F["N"][it][o]
        valid = (F["p"][o][:, None, None] < F["ps"][it][None])
        m = valid[1:] & valid[:-1]
        gr = np.where(m, (N[1:] - N[:-1]) / (z[1:] - z[:-1]), np.nan)
        zm, Nm = 0.5 * (z[1:] + z[:-1]), 0.5 * (N[1:] + N[:-1])
        crit = A.critical_gradient(Nm, zm, R_REF)
        low = m & (z[:-1] < 3.0)
        k = np.nanargmin(np.where(low, gr, np.inf))
        kk, ii, jj = np.unravel_index(k, gr.shape)
        rows.append({"what": f"ERA5 37PL layers, whole domain, {lab}", "n_layer_columns_below_3km": int(low.sum()),
                     "n_below_critical": int((gr[low] < crit[low]).sum()),
                     "frac_below_critical": float((gr[low] < crit[low]).mean()),
                     "frac_below_minus100": float((gr[low] < -100).mean()), "min_dNdz": float(gr[kk, ii, jj]),
                     "where": f"lat {ds.latitude.values[ii]:.2f} lon {ds.longitude.values[jj]:.2f} "
                              f"layer {F['p'][o][kk]:.0f}-{F['p'][o][kk + 1]:.0f} hPa, "
                              f"lsm {float(ds.lsm.values[0, ii, jj]):.2f}"})
    lat0, lon0 = P.column_positions(g, np.array([0.0]))
    H = A.horizontal_columns(ds, F, lat0, lon0, t_s, "bicubic")
    v = H["valid"][:, 0]
    o = np.argsort(-F["p"][v])
    zc = C.to_geometric(H["h"][v, 0][o], lat0[0], "ropp")
    pc = F["p"][v][o]
    Nc = er.refractivity(pc, H["T"][v, 0][o], er.vapour_pressure(H["q"][v, 0][o], pc))
    gc = np.diff(Nc) / np.diff(zc)
    k = int(np.argmin(gc[zc[:-1] < 3.0]))
    rows.append({"what": "G11 column (s = 0, mid-time), 37PL layers below 3 km", "n_layer_columns_below_3km": int((zc[:-1] < 3).sum()),
                 "n_below_critical": int((gc[zc[:-1] < 3] < A.critical_gradient(Nc[:-1], zc[:-1], R_REF)[zc[:-1] < 3]).sum()),
                 "frac_below_critical": np.nan, "frac_below_minus100": np.nan, "min_dNdz": float(gc[k]),
                 "where": f"layer {pc[k]:.0f}-{pc[k + 1]:.0f} hPa ({zc[k]:.2f}-{zc[k + 1]:.2f} km)"})
    bl = e3df[(e3df.column == "bl_top_inversion") & (e3df.band_km == "0-2") & e3df.levels.isin(["37PL", "L137"])]
    for _, r in bl.iterrows():
        rows.append({"what": f"E3 bl_top_inversion column, 0-2 km, {r.levels}", "n_layer_columns_below_3km": np.nan,
                     "n_below_critical": np.nan, "frac_below_critical": np.nan, "frac_below_minus100": np.nan,
                     "min_dNdz": r.dNdz_min_recon, "where": f"truth min dN/dz {r.dNdz_min_true:.1f} N/km"})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 80)
    ds = C.load_era5(ERA5_DIR)
    F = C.derived_fields(ds)
    obs, meta = M.load_obs()
    t_s = float(M.gps_to_era5_seconds(meta["t_mid_gps"], ds))
    g = P.load_geometry(M.STAMP)

    d1, lev = e1(ds, F, g, t_s)
    d1.to_csv(RES / "plane_e1_level_spacing.csv", index=False, float_format="%.6g")
    pd.DataFrame({"z_km": np.r_[lev["z37_km"], lev["zL137_km"]], "p_hPa": np.r_[lev["p37_hPa"], lev["pL137_hPa"]],
                  "levels": ["37PL"] * lev["z37_km"].size + ["L137"] * lev["zL137_km"].size}).to_csv(
        RES / "plane_e1_level_heights_G11.csv", index=False, float_format="%.6g")
    print("E1 level spacing (median, m) in the G11 column (s = 0) and in the official L137 table:\n"
          + d1.round(1).to_string(index=False))
    gap = lev["PL_gap_around_cold_point_km"]
    print(f"CDAAC cold point {lev['cold_point_km']:.2f} km ({lev['cold_point_T_C']:.1f} C) lies between pressure "
          f"levels at {gap[0]:.2f} and {gap[1]:.2f} km (gap {gap[1] - gap[0]:.2f} km); L137 levels in that gap: "
          f"{lev['L137_in_gap']}. L137 levels above 1 hPa (no ERA5 PL data): {lev['L137_above_1hPa']}")

    d2, s2 = e2(F)
    d2.to_csv(RES / "plane_e2_thickness_residual.csv", index=False, float_format="%.6g")
    print(f"\nE2 thickness residual, whole domain, 23 and 00 UTC: median |r| {s2['median_abs_pct']:.4f} %, "
          f"p99 {s2['p99_abs_pct']:.3f} %, max {s2['max_abs_pct']:.3f} %")
    print(d2[d2.hour == "00UTC"].round(4).to_string(index=False))

    d3, al3 = e3()
    d3.to_csv(RES / "plane_e3_synthetic_levels.csv", index=False, float_format="%.6g")
    print("\nE3 synthetic columns sampled at 37PL / L137 (hypsometric reconstruction):\n" + d3.round(4).to_string(index=False))

    d4, al4, info4 = e4(lev)
    d4.to_csv(RES / "plane_e4_cdaac_proxy.csv", index=False, float_format="%.6g")
    pd.DataFrame({"impact_height_km": al4["ha"], **{f"alpha_{k}_rad": v for k, v in al4.items() if k != "ha"}}).to_csv(
        RES / "plane_e4_alpha.csv", index=False, float_format="%.8g")
    print(f"\nE4 CDAAC G11 proxy (lowest point {info4[0]:.3f} km, native spacing below 10 km {1e3 * info4[1]:.1f} m; "
          f"log-linear reconstruction):\n" + d4.round(4).to_string(index=False))

    d5 = e5(ds, F, g, t_s, d3)
    d5.to_csv(RES / "plane_e5_superrefraction.csv", index=False, float_format="%.6g")
    print("\nE5 super-refraction (critical dN/dz = -1e6 n / r ~ -157 N/km):\n" + d5.to_string(index=False))


if __name__ == "__main__":
    main()
