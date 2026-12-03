"""Part 2 figures. Reads data/processed/plane_G11.nc (src/build_plane.py), results/plane_*.csv and,
for the map, the raw ERA5 land-sea mask and the atmPrf tangent track (read-only).

  plane_fig01_geography ERA5 box, land-sea mask, occultation plane, tangent track, reference point
  plane_fig02_field N(s, z) and its deviation from the plane-mean profile
  plane_fig03_profiles N(z) at s = 0, +/-200, +/-400, +/-800 km and relative to s = 0
  plane_fig04_horizontal_grad dN/ds and (1/N) dN/ds
  plane_fig05_vertical_grad dN/dz in the lowest 5 km with the critical (super-refraction) contour; profiles
  plane_fig06_decomposition RMS contributions of p, T (dry, wet) and e to dN/ds and dN/dz, by band
  plane_fig07_gradient_metrics horizontal gradient, constant-N slope, symmetric/antisymmetric parts vs height
  plane_fig08_levels evidence: level spacing, ERA5 thickness residual, bending errors 37PL vs L137
  plane_fig09_validation T5 synthetic errors, interpolation convergence, leave-out test, background sensitivity
Style as era5_compare_plots (copied constants). Usage (from part2/): ../.venv/bin/python -I src/plane_plots.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import era5_compare_plots as S1  # noqa: E402  (style helpers only)
import plane as P  # noqa: E402

RES = Path("results")
PLANE = Path("data/processed/plane_G11.nc")
INK = S1.INK
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00", "purple": "#CC79A7",
      "sky": "#56B4E9", "yellow": "#F0E442", "black": "#222222"}
ZLAB = S1.ZLABEL
SLAB = r"distance along the plane $s$ (km)"


def load():
    pl = xr.open_dataset(PLANE)
    return pl.load()


def fig01(pl):
    import json
    geo = json.loads((RES / "plane_geometry.json").read_text())
    ds = xr.open_dataset(sorted(Path("data/raw/era5_plev").glob("era5_sl_*.nc"))[0])
    lsm = ds.lsm.isel(valid_time=0)
    g = P.load_geometry(geo["stamp"])
    t = g["track"]
    m = t["z"] <= 60
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.contourf(lsm.longitude, lsm.latitude, lsm, levels=[0.5, 1.1], colors=["#e6e6e6"])
    ax.contour(lsm.longitude, lsm.latitude, lsm, levels=[0.5], colors=["#888888"], linewidths=0.6)
    ax.plot(pl.lon, pl.lat, color=OI["blue"], lw=1.4, label="occultation plane")
    for sv in (-1000, -500, 500, 1000):
        j = int(np.argmin(np.abs(pl.s.values - sv)))
        ax.plot(pl.lon[j], pl.lat[j], "|", color=OI["blue"], ms=8)
        ax.annotate(f"{sv:+d} km", (pl.lon[j], pl.lat[j]), textcoords="offset points", xytext=(4, 4), fontsize=7,
                    color=OI["blue"])
    sc = ax.scatter(t["lon"][m], t["lat"][m], c=t["z"][m], s=4, cmap="viridis", vmin=0, vmax=60, zorder=3)
    ax.plot(g["lon0"], g["lat0"], "*", color=OI["verm"], ms=11, mec="white", mew=0.6, zorder=4, label="reference point")
    ax.annotate("s > 0: toward GNSS", (pl.lon.values[-60], pl.lat.values[-60]), textcoords="offset points",
                xytext=(-30, -16), fontsize=7, color=OI["blue"])
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label(r"tangent-point height $z$ (km)")
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    ax.set_xlim(float(ds.longitude.min()), float(ds.longitude.max()))
    ax.set_ylim(float(ds.latitude.min()), float(ds.latitude.max()))
    ax.set_aspect(1.0 / np.cos(np.radians(-17.4)))
    ax.legend(loc="lower left")
    return S1.save(fig, "plane_fig01_geography")


def _mask_field(pl, a, zmax=45.0):
    k = pl.z.values <= zmax
    return pl.s.values, pl.z.values[k], a[:, k]


def fig02(pl):
    s, z, N = _mask_field(pl, pl.N.values)
    Nbar = np.nanmean(N, axis=0)
    dev = 100.0 * (N / Nbar[None, :] - 1.0)
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 7.0), sharex=True)
    im = axs[0].pcolormesh(s, z, N.T, norm=mcolors.LogNorm(vmin=0.4, vmax=400), cmap="viridis", shading="auto",
                           rasterized=True)
    fig.colorbar(im, ax=axs[0]).set_label(r"$N$ (N-units)")
    lim = 6.0
    im2 = axs[1].pcolormesh(s, z, dev.T, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto", rasterized=True)
    fig.colorbar(im2, ax=axs[1], extend="both").set_label(r"$100\,(N/\bar N(z) - 1)$ (%)")
    sig = np.sqrt(pl.attrs["R_ref_km"] * 7.0)
    for ax, lab in zip(axs, ("(a) refractivity", "(b) deviation from the plane-mean profile")):
        ax.axvline(-sig, color=INK, lw=0.6, ls="--")
        ax.axvline(sig, color=INK, lw=0.6, ls="--")
        ax.set_ylabel(ZLAB)
        ax.set_title(lab, loc="left")
        ax.grid(False)
    axs[1].set_xlabel(SLAB)
    axs[0].text(sig + 15, 41, r"$\pm\sigma=\sqrt{R H}$", fontsize=7, color=INK)
    return S1.save(fig, "plane_fig02_field")


def fig03(pl):
    z = pl.z.values
    k = z <= 45
    j0 = int(np.argmin(np.abs(pl.s.values)))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 5.0), sharey=True)
    styles = [(0, OI["black"], "-"), (-200, OI["blue"], "-"), (200, OI["blue"], "--"), (-400, OI["green"], "-"),
              (400, OI["green"], "--"), (-800, OI["verm"], "-"), (800, OI["verm"], "--")]
    for sv, c, ls in styles:
        j = int(np.argmin(np.abs(pl.s.values - sv)))
        Nj = pl.N.values[j][k]
        axs[0].plot(Nj, z[k], color=c, ls=ls, lw=1.0, label=f"$s={sv:+d}$ km")
        if sv != 0:
            axs[1].plot(100 * (Nj / pl.N.values[j0][k] - 1), z[k], color=c, ls=ls, lw=1.0)
    axs[0].set_xscale("log")
    axs[0].set_xlabel(r"$N$ (N-units)")
    axs[1].set_xlabel(r"$100\,(N(s)/N(0) - 1)$ (%)")
    axs[1].axvline(0, color=INK, lw=0.6)
    axs[0].set_ylabel(ZLAB)
    axs[0].legend(loc="upper right")
    axs[0].set_title("(a)", loc="left")
    axs[1].set_title("(b)", loc="left")
    axs[0].set_ylim(0, 45)
    return S1.save(fig, "plane_fig03_profiles")


def fig04(pl):
    s, z = pl.s.values, pl.z.values
    dN = np.gradient(pl.N.values, s, axis=0) * 100.0                     # N per 100 km
    rel = 1e4 * np.gradient(pl.N.values, s, axis=0) / pl.N.values        # % per 100 km
    k = z <= 45
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 7.0), sharex=True)
    im = axs[0].pcolormesh(s, z[k], dN[:, k].T, cmap="RdBu_r", norm=mcolors.SymLogNorm(0.1, vmin=-20, vmax=20),
                           shading="auto", rasterized=True)
    fig.colorbar(im, ax=axs[0], extend="both").set_label(r"$\partial N/\partial s$ (N-units per 100 km)")
    im2 = axs[1].pcolormesh(s, z[k], rel[:, k].T, cmap="RdBu_r", vmin=-3, vmax=3, shading="auto", rasterized=True)
    fig.colorbar(im2, ax=axs[1], extend="both").set_label(r"$N^{-1}\partial N/\partial s$ (% per 100 km)")
    for ax, lab in zip(axs, ("(a) horizontal gradient", "(b) relative horizontal gradient")):
        ax.set_ylabel(ZLAB)
        ax.set_title(lab, loc="left")
        ax.grid(False)
    axs[1].set_xlabel(SLAB)
    return S1.save(fig, "plane_fig04_horizontal_grad")


def fig05(pl):
    s, z = pl.s.values, pl.z.values
    g = np.gradient(pl.N.values, z, axis=1)
    crit = -(1e6 + pl.N.values) / (pl.attrs["R_ref_km"] + z[None, :])
    k = z <= 5
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 4.4), gridspec_kw={"width_ratios": [2.3, 1]}, sharey=True)
    im = axs[0].pcolormesh(s, z[k], g[:, k].T, cmap="viridis_r", vmin=-160, vmax=0, shading="auto", rasterized=True)
    axs[0].contour(s, z[k], (g - crit)[:, k].T, levels=[0.0], colors=[OI["verm"]], linewidths=0.9)
    fig.colorbar(im, ax=axs[0], extend="min").set_label(r"$\partial N/\partial z$ (N-units km$^{-1}$)")
    axs[0].set_xlabel(SLAB)
    axs[0].set_ylabel(ZLAB)
    axs[0].set_title(r"(a) red contour: $\partial N/\partial z = -10^6 n/r$", loc="left")
    axs[0].grid(False)
    j0 = int(np.argmin(np.abs(s)))
    axs[1].plot(g[j0, k], z[k], color=OI["black"], label="$s=0$")
    axs[1].plot(np.nanmin(g[:, k], axis=0), z[k], color=OI["blue"], lw=0.9, label="minimum over the plane")
    axs[1].plot(crit[j0, k], z[k], color=OI["verm"], ls="--", lw=0.9, label="critical")
    axs[1].set_xlabel(r"$\partial N/\partial z$ (N km$^{-1}$)")
    axs[1].set_title("(b)", loc="left")
    axs[1].legend(loc="lower left", fontsize=7)
    axs[1].set_xlim(-340, 10)
    return S1.save(fig, "plane_fig05_vertical_grad")


def fig06():
    d = pd.read_csv(RES / "plane_decomposition_by_band.csv")
    terms = [("rms_p", "$p$", OI["blue"]), ("rms_T_dry", "$T$ (dry term)", OI["orange"]),
             ("rms_T_wet", "$T$ (wet term)", OI["purple"]), ("rms_e", "$e$", OI["green"]), ("rms_total", "total", OI["black"])]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8))
    for ax, der, lab in zip(axs, ("dN/ds", "dN/dz"), (r"(a) $\partial N/\partial s$, RMS (N-units per 100 km)",
                                                      r"(b) $\partial N/\partial z$, RMS (N-units km$^{-1}$)")):
        dd = d[d.derivative == der].reset_index(drop=True)
        x = np.arange(len(dd))
        w = 0.16
        for i, (c, l, col) in enumerate(terms):
            ax.bar(x + (i - 2) * w, dd[c], w, color=col, label=l)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(dd.band_km)
        ax.set_xlabel(r"height band (km), $|s| \leq 400$ km")
        ax.set_title(lab, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04), fontsize=8)
    return S1.save(fig, "plane_fig06_decomposition")


def fig07():
    p = pd.read_csv(RES / "plane_gradient_profile.csv")
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 4.6), sharey=True)
    axs[0].plot(p.grad_rel_rms_sigma_pct_per_100km, p.z_km, color=OI["blue"], label=r"RMS, $|s|\leq\sigma$")
    axs[0].plot(p.grad_rel_s0_pct_per_100km, p.z_km, color=OI["black"], lw=0.9, label="$s=0$")
    axs[0].set_xlabel(r"$N^{-1}\partial N/\partial s$ (% per 100 km)")
    axs[1].plot(p.isoN_slope_rms_sigma_m_per_km, p.z_km, color=OI["blue"], label=r"RMS, $|s|\leq\sigma$")
    axs[1].plot(p.isoN_slope_s0_m_per_km, p.z_km, color=OI["black"], lw=0.9, label="$s=0$")
    axs[1].set_xlabel("slope of constant-$N$ surfaces (m km$^{-1}$)")
    axs[2].plot(p.sym_path_weighted_minus_s0_pct, p.z_km, color=OI["verm"], label="symmetric part")
    axs[2].plot(p.anti_path_weighted_rms_pct, p.z_km, color=OI["green"], label="antisymmetric part (RMS)")
    axs[2].set_xlabel("path-weighted, % of $N(0)$")
    for ax, t in zip(axs, ("(a)", "(b)", "(c)")):
        ax.axvline(0, color=INK, lw=0.5)
        ax.set_title(t, loc="left")
        ax.legend(loc="upper right", fontsize=7)
    axs[0].set_ylabel(ZLAB)
    axs[0].set_ylim(0, 45)
    return S1.save(fig, "plane_fig07_gradient_metrics")


def fig08():
    lev = pd.read_csv(RES / "plane_e1_level_heights_G11.csv")
    e2 = pd.read_csv(RES / "plane_e2_thickness_residual.csv")
    e3 = pd.read_csv(RES / "plane_e3_synthetic_levels.csv")
    e4 = pd.read_csv(RES / "plane_e4_cdaac_proxy.csv")
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 4.6))
    for name, col in (("37PL", OI["verm"]), ("L137", OI["blue"])):
        z = np.sort(lev[lev.levels == name].z_km.dropna().values)
        z = z[z <= 48.5]
        axs[0].step(1e3 * np.diff(z), 0.5 * (z[1:] + z[:-1]), where="mid", color=col,
                    label="37 pressure levels" if name == "37PL" else "L137 model levels")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("level spacing (m), G11 column")
    axs[0].set_ylabel(ZLAB)
    axs[0].set_ylim(0, 48)
    axs[0].legend(loc="upper left", fontsize=7)
    z37 = lev[lev.levels == "37PL"].set_index("p_hPa").z_km
    d = e2[e2.hour == "00UTC"]
    zm = 0.5 * (z37.reindex(d.p_lower_hPa).values + z37.reindex(d.p_upper_hPa).values)
    axs[1].plot(d.median_abs_pct, zm, "o-", color=OI["black"], ms=3, label="median")
    axs[1].plot(d.max_abs_pct, zm, "s--", color=OI["orange"], ms=3, label="maximum")
    axs[1].set_xlabel(r"thickness residual (%), $T_v$ linear in $h$")
    axs[1].set_ylim(0, 48)
    axs[1].legend(loc="lower right", fontsize=7)
    bands = ["2-5", "5-10", "10-20", "20-30", "30-40"]
    x = np.arange(len(bands))
    for i, (src, lab, name, col, hatch) in enumerate([(e4, "CDAAC proxy", "37PL", OI["verm"], None),
                                                       (e4, "CDAAC proxy", "L137", OI["blue"], None),
                                                       (e3[e3.column == "kinked_moist_layer"], "synthetic", "37PL", OI["verm"], "//"),
                                                       (e3[e3.column == "kinked_moist_layer"], "synthetic", "L137", OI["blue"], "//")]):
        v = src[src.levels == name].set_index("band_km").reindex(bands).alpha_rms_err_pct.values
        axs[2].bar(x + (i - 1.5) * 0.2, v, 0.2, color="white" if hatch else col, edgecolor=col, hatch=hatch,
                   label=f"{lab}, {name}")
    axs[2].set_yscale("log")
    axs[2].set_xticks(x)
    axs[2].set_xticklabels(bands)
    axs[2].set_xlabel(r"impact-height band $a-R$ (km)")
    axs[2].set_ylabel(r"RMS bending-angle error (%)")
    axs[2].legend(loc="upper right", fontsize=6.5)
    for ax, t in zip(axs, ("(a) E1", "(b) E2", "(c) E3/E4")):
        ax.set_title(t, loc="left")
    fig.tight_layout(w_pad=1.5)
    return S1.save(fig, "plane_fig08_levels")


def fig09():
    t5 = pd.read_csv(RES / "plane_synthetic_t5.csv")
    a = pd.read_csv(RES / "plane_interp_analytic.csv")
    lo = pd.read_csv(RES / "plane_interp_leaveout.csv")
    bg = pd.read_csv(RES / "plane_background.csv")
    fig, axs = plt.subplots(2, 2, figsize=(8.0, 6.6))
    x = np.arange(len(t5))
    axs[0, 0].bar(x - 0.2, t5.mean_N_err_pct.abs(), 0.4, color=OI["blue"], label="|mean|")
    axs[0, 0].bar(x + 0.2, t5.max_abs_N_err_pct, 0.4, color=OI["orange"], label="max")
    axs[0, 0].set_yscale("log")
    axs[0, 0].set_xticks(x)
    axs[0, 0].set_xticklabels(t5.band_km)
    axs[0, 0].set_ylabel("N error (%)")
    axs[0, 0].set_xlabel("height band (km)")
    axs[0, 0].set_title("(a) T5: synthetic 3D atmosphere", loc="left")
    axs[0, 0].legend(fontsize=7)
    for kind, col in (("cubic", OI["blue"]), ("linear", OI["verm"])):
        d = a[(a.kind == kind) & np.isclose(a.dz_km, a.ds_km / 100.0)]
        axs[0, 1].loglog(d.ds_km, d.max_rel_err, "o-", color=col, label="bicubic spline" if kind == "cubic" else "bilinear")
    axs[0, 1].set_xticks([5, 10, 20, 40])
    axs[0, 1].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axs[0, 1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0, 1].set_xlabel(r"grid spacing $\Delta s$ (km), $\Delta z = \Delta s/100$")
    axs[0, 1].set_ylabel("max relative error")
    axs[0, 1].set_title("(b) T6: analytic field", loc="left")
    axs[0, 1].legend(fontsize=7)
    for kind, col in (("bilinear", OI["verm"]), ("bicubic", OI["blue"])):
        d = lo[lo.method == kind]
        axs[1, 0].plot(np.arange(len(d)), d.rms_pct_at_0p5deg, "o-", color=col, label=f"{kind}, measured at 0.5°")
    axs[1, 0].set_yscale("log")
    axs[1, 0].set_xticks(np.arange(len(d)))
    axs[1, 0].set_xticklabels(d.band_km)
    axs[1, 0].set_xlabel("height band (km)")
    axs[1, 0].set_ylabel("RMS N error (%)")
    axs[1, 0].set_title("(c) leave-out test, real ERA5", loc="left")
    axs[1, 0].legend(fontsize=7)
    for c, lab, col, ls in (("rel_T_top_plus20K_pct", r"$T_{top}+20$ K", OI["verm"], "-"),
                            ("rel_T_top_minus20K_pct", r"$T_{top}-20$ K", OI["blue"], "-"),
                            ("rel_top140_pct", "model top 140 km", OI["green"], "--")):
        axs[1, 1].plot(np.abs(bg[c]), bg.impact_height_km, color=col, ls=ls, label=lab)
    axs[1, 1].set_xscale("log")
    axs[1, 1].set_xlabel(r"$|\Delta\alpha/\alpha|$ (%), $s=0$ column")
    axs[1, 1].set_ylabel(r"impact height $a-R$ (km)")
    axs[1, 1].set_title("(d) background above 1 hPa", loc="left")
    axs[1, 1].legend(fontsize=7)
    fig.tight_layout()
    return S1.save(fig, "plane_fig09_validation")


def main():
    S1.setup_style()
    pl = load()
    out = []
    out += fig01(pl)
    out += fig02(pl)
    out += fig03(pl)
    out += fig04(pl)
    out += fig05(pl)
    out += fig06()
    out += fig07()
    out += fig08()
    out += fig09()
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
