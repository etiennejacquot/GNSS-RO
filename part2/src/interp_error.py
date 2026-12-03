"""Part 2: how large are the interpolation errors of the 2D field?

(a) Analytic 2D field: error of the continuous ln N(s, z) representation (bicubic spline / bilinear) vs grid
    spacing, observed order, and the error at the production grid (5 km x 20 m). [results/plane_interp_analytic.csv]
(b) Leave-out test on the real ERA5 fields (event mid-time): drop every second grid node (0.5 deg), interpolate
    horizontally back to the dropped nodes, run the same vertical scheme, compare N with the value built from the
    node itself. Reported as measured at 0.5 deg and scaled to 0.25 deg by the method's order (/4 bilinear, /16
    bicubic), which assumes the asymptotic regime (an assumption, stated). [results/plane_interp_leaveout.csv]
(c) Grid halving of the real plane: bicubic spline of ln N on the coarse plane (10 km x 40 m) evaluated at the
    production nodes that are new in both s and z; errors near ERA5 level heights (within 80 m) and away from them, by band.
    Physics: with T linear between levels, dN/dz has a kink at every level, which a spline smooths locally.
                                                                                      [results/plane_interp_halving.csv]
(d) Bilinear vs bicubic plane: relative N difference and difference of the relative horizontal
    gradient, by band. [results/plane_interp_bilinear_vs_bicubic.csv]
Usage (from part2/): ../.venv/bin/python -I src/interp_error.py > results/plane_interp_error_stdout.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atmosphere2d as A  # noqa: E402
import collocate as C  # noqa: E402
from era5_refractivity import refractivity, vapour_pressure  # noqa: E402
import era5_compare as M  # noqa: E402
import plane as P  # noqa: E402

RES = Path("results")
ERA5_DIR = Path("data/raw/era5_plev")
BANDS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 45)]


def analytic_lnN(s, z):
    H = 7.0 + 0.5 * np.sin(2 * np.pi * s / 1500.0)
    return np.log(300.0) - z / H + 0.05 * np.exp(-((s - 100.0) / 150.0) ** 2 - ((z - 3.0) / 1.5) ** 2)


def part_a():
    rng = np.random.default_rng(0)
    pts = (rng.uniform(-500, 500, 3000), rng.uniform(1.0, 19.0, 3000))
    rows = []
    for kind in ("cubic", "linear"):
        for d_s, d_z in ((40.0, 0.4), (20.0, 0.2), (10.0, 0.1), (5.0, 0.05), (5.0, 0.02)):
            s = np.arange(-600.0, 600.0 + 0.5 * d_s, d_s)
            z = np.arange(0.0, 20.0 + 0.5 * d_z, d_z)
            S_, Z_ = np.meshgrid(s, z, indexing="ij")
            f = A.lnN_interpolator(s, z, analytic_lnN(S_, Z_), kind)
            err = np.abs(np.expm1(f(*pts) - analytic_lnN(*pts)))
            rows.append({"kind": kind, "ds_km": d_s, "dz_km": d_z, "max_rel_err": err.max(), "rms_rel_err": np.sqrt((err ** 2).mean())})
    df = pd.DataFrame(rows)
    for kind in ("cubic", "linear"):
        e = df[(df.kind == kind) & (df.dz_km == df.ds_km / 100.0)].max_rel_err.values
        df.loc[(df.kind == kind) & (df.dz_km == df.ds_km / 100.0), "order_vs_previous"] = np.r_[np.nan, np.log2(e[:-1] / e[1:])]
    return df


def columns_from(F, la, lo, lat, lon, t_s, tg, hmethod):
    """Horizontal + time interpolation from an arbitrary (sub)grid; same steps as atmosphere2d.horizontal_columns."""
    t = np.full(lat.size, t_s)
    at = lambda k: C.in_time(C.horizontal(F[k], la, lo, lat, lon, hmethod), tg, t, "linear")  # noqa: E731
    out = {k: at(k) for k in ("h", "T", "q", "ps", "hs", "Ts", "qs")}
    out["valid"] = F["p"][:, None] < out["ps"][None, :]
    return out


def N_columns(Hc, F, lat, z):
    N = np.full((lat.size, z.size), np.nan)
    for j in range(lat.size):
        p, T, q, _ = A.column_state(Hc["h"][:, j], Hc["T"][:, j], Hc["q"][:, j], F["p"], Hc["valid"][:, j],
                                    Hc["hs"][j], Hc["ps"][j], Hc["Ts"][j], Hc["qs"][j],
                                    A.column_heights(z, lat[j]), background=False)
        N[j] = refractivity(p, T, vapour_pressure(np.clip(q, 0, None), p))
    return N


def part_b(ds, F, t_s):
    la, lo = ds.latitude.values, ds.longitude.values
    tg = (ds.valid_time.values - ds.valid_time.values[0]).astype("timedelta64[s]").astype(float)
    Fd = {k: (v[..., ::2, ::2] if isinstance(v, np.ndarray) and v.ndim >= 3 else v) for k, v in F.items()}
    lad, lod = la[::2], lo[::2]
    I, J = np.meshgrid(np.arange(la.size), np.arange(lo.size), indexing="ij")
    drop = ((I % 2 == 1) | (J % 2 == 1)) & (la[I] > lad[0]) & (la[I] < lad[-1]) & (lo[J] > lod[0]) & (lo[J] < lod[-1])
    lat, lon = la[I[drop]], lo[J[drop]]
    z = np.round(np.arange(0.5, 45.01, 0.5), 10)
    truth = N_columns(columns_from(F, la, lo, lat, lon, t_s, tg, "bilinear"), F, lat, z)   # at nodes: node values
    rows = []
    for kind, order in (("bilinear", 2), ("bicubic", 4)):
        Nd = N_columns(columns_from(Fd, lad, lod, lat, lon, t_s, tg, kind), F, lat, z)
        r = 100.0 * (Nd / truth - 1.0)
        for lo_, hi in BANDS:
            m = (z >= lo_) & (z < hi)
            rr = r[:, m][np.isfinite(r[:, m])]
            rows.append({"method": kind, "band_km": f"{lo_}-{hi}", "n": rr.size, "rms_pct_at_0p5deg": np.sqrt(np.mean(rr ** 2)),
                         "max_abs_pct_at_0p5deg": np.abs(rr).max(), "p95_abs_pct_at_0p5deg": np.percentile(np.abs(rr), 95),
                         "rms_pct_scaled_0p25deg": np.sqrt(np.mean(rr ** 2)) / 2 ** order})
    return pd.DataFrame(rows), int(drop.sum())


def part_c(ds, F, g, t_s, fine):
    coarse = A.build_plane(ds, F, g, t_s, s=np.arange(-A.S_MAX_KM, A.S_MAX_KM + 1, 2 * A.DS_KM),
                           z=np.round(np.arange(0.0, A.Z_GRID_TOP_KM + 1e-9, 2 * A.DZ_KM), 10))
    zmin = np.ceil((float(fine.z_surface.max()) + 0.1) / 0.04) * 0.04
    kc = coarse.z.values >= zmin - 1e-9
    f = A.lnN_interpolator(coarse.s.values, coarse.z.values[kc], np.log(coarse.N.values[:, kc]), "cubic")
    zf, sf = fine.z.values, fine.s.values
    # only fine nodes that are new in both directions (odd indices): coinciding nodes have zero error and nodes new
    # in one direction only see a 1D error
    kf = (zf >= zmin + 0.04) & (zf <= 47.5) & (np.arange(zf.size) % 2 == 1)
    jf = np.arange(sf.size) % 2 == 1
    sf = sf[jf]
    S_, Z_ = np.meshgrid(sf, zf[kf], indexing="ij")
    err = 100.0 * np.expm1(f(S_, Z_) - np.log(fine.N.values[jf][:, kf]))
    # ERA5 level heights per fine column (geometric), for the near-level classification
    lat, lon = fine.lat.values[jf], fine.lon.values[jf]
    H = A.horizontal_columns(ds, F, lat, lon, t_s, "bicubic")
    zl = C.to_geometric(H["h"], lat[None, :], "ropp")                    # [level, s]
    dist = np.min(np.abs(Z_[None, :, :] - zl[:, :, None]), axis=0)        # [s, z]
    near = dist <= 0.08
    rows = []
    for lo_, hi in BANDS:
        m = (Z_ >= lo_) & (Z_ < hi)
        for lab, sel in (("near_level", m & near), ("away_from_level", m & ~near)):
            e = err[sel]
            rows.append({"band_km": f"{lo_}-{hi}", "where": lab, "n": e.size, "rms_pct": np.sqrt(np.mean(e ** 2)),
                         "max_abs_pct": np.abs(e).max()})
    return pd.DataFrame(rows)


def part_d(ds, F, g, t_s, bic):
    bil = A.build_plane(ds, F, g, t_s, hmethod="bilinear")
    z, s = bic.z.values, bic.s.values
    r = 100.0 * (bil.N.values / bic.N.values - 1.0)
    gb = 1e4 * np.gradient(bic.N.values, s, axis=0) / bic.N.values
    gl = 1e4 * np.gradient(bil.N.values, s, axis=0) / bil.N.values
    near = np.abs(s) <= 400.0
    rows = []
    for lo_, hi in BANDS:
        m = np.ix_(near, (z >= lo_) & (z < hi))
        ok = np.isfinite(r[m]) & np.isfinite(gb[m]) & np.isfinite(gl[m])
        rows.append({"band_km": f"{lo_}-{hi}", "N_rms_diff_pct": np.sqrt(np.mean(r[m][ok] ** 2)),
                     "N_max_abs_diff_pct": np.abs(r[m][ok]).max(),
                     "grad_rms_diff_pct_per_100km": np.sqrt(np.mean((gl[m] - gb[m])[ok] ** 2)),
                     "grad_rms_bicubic_pct_per_100km": np.sqrt(np.mean(gb[m][ok] ** 2))})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 200)
    a = part_a()
    a.to_csv(RES / "plane_interp_analytic.csv", index=False, float_format="%.6g")
    print("(a) Analytic field, representation error of ln N(s, z):\n" + a.to_string(index=False))

    ds = C.load_era5(ERA5_DIR)
    F = C.derived_fields(ds)
    obs, meta = M.load_obs()
    t_s = float(M.gps_to_era5_seconds(meta["t_mid_gps"], ds))
    g = P.load_geometry(M.STAMP)
    b, n = part_b(ds, F, t_s)
    b.to_csv(RES / "plane_interp_leaveout.csv", index=False, float_format="%.6g")
    print(f"\n(b) Leave-out test, {n} dropped ERA5 nodes (N relative error, %):\n" + b.round(5).to_string(index=False))

    fine = A.build_plane(ds, F, g, t_s)
    c = part_c(ds, F, g, t_s, fine)
    c.to_csv(RES / "plane_interp_halving.csv", index=False, float_format="%.6g")
    print("\n(c) Grid halving (coarse 10 km x 40 m spline vs production nodes), N relative error %:\n"
          + c.round(6).to_string(index=False))

    d = part_d(ds, F, g, t_s, fine)
    d.to_csv(RES / "plane_interp_bilinear_vs_bicubic.csv", index=False, float_format="%.6g")
    print("\n(d) Bilinear vs bicubic plane (|s| <= 400 km):\n" + d.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
