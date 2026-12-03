"""Part 2 figures. Reads only results/compare_*.csv (written by src/era5_compare.py) and the raw ERA5 land-sea mask.

  compare_fig01_geography ERA5 domain, coastline (land-sea mask 0.5), tangent track coloured by height,
                              occultation plane at 5 km
  compare_fig02_era5_thermo ERA5 T, p, q, e at the occultation point (pressure levels), with CDAAC dry T, p
  compare_fig03_refractivity N profiles: ERA5 (baseline), CDAAC Ref, Part 1 retrieval
  compare_fig04_difference (a) dN, (b) 100 dN/N_ERA5 with the collocation envelope and the constant-g0 shift
  compare_fig05_maps ERA5 N at 2, 5, 10 km geometric height above the geoid
  compare_fig06_sensitivity max |N_variant/N_baseline - 1| per band, every variant
  compare_fig07_plane ERA5 N along the occultation plane relative to the tangent point

Style follows part1/src/plotting.py (copied constants, not imported: the shared-code rule contract).
Usage (from part2/): ../.venv/bin/python -I src/era5_compare_plots.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

FIGDIR = Path("figures")
RES = Path("results")
COLORS = {"era5": "#222222", "cdaac": "#0072B2", "part1": "#D55E00", "alt": "#009E73", "env": "#bbbbbb"}
INK = "#222222"
Z_MAX = 45.0
BANDS = ["0-5", "5-10", "10-20", "20-30", "30-45"]
BAND_STYLE = [("#0072B2", "o"), ("#D55E00", "s"), ("#009E73", "^"), ("#CC79A7", "D"), ("#E69F00", "v")]


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#dddddd",
        "grid.linewidth": 0.5, "lines.linewidth": 1.2, "legend.frameon": False,
        "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42})


def save(fig, name):
    FIGDIR.mkdir(exist_ok=True)
    out = [FIGDIR / f"{name}.pdf", FIGDIR / f"{name}.png"]
    fig.savefig(out[0], bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out[1], dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


ZLABEL = r"geometric height above geoid $z$ (km)"


def lsm():
    d = xr.open_dataset(sorted(Path("data/raw/era5_plev").glob("era5_sl_*.nc"))[0]).sortby("latitude")
    return d.longitude.values, d.latitude.values, d.lsm.values[0]


def fig01(prof):
    lo, la, m = lsm()
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.contour(lo, la, m, levels=[0.5], colors=INK, linewidths=0.8)
    p = prof[prof.z <= Z_MAX]
    sc = ax.scatter(p.lon, p.lat, c=p.z, s=6, cmap="viridis", vmin=0, vmax=Z_MAX, zorder=3)
    P = pd.read_csv(RES / "compare_plane_N.csv")
    g = P[P.z_km == 5.0]
    ax.plot(g.lon, g.lat, color=COLORS["part1"], ls="--", lw=1.0, label="occultation plane at 5 km (±400 km)")
    ax.set_xlim(lo.min(), lo.max())
    ax.set_ylim(la.min(), la.max())
    ax.set_aspect(1.0 / np.cos(np.radians(la.mean())))
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    ax.set_title("ERA5 domain (full axes), coastline, and G11 tangent-point track", fontsize=9)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label(r"tangent-point $z$ (km)")
    ax.legend(loc="lower left")
    return save(fig, "compare_fig01_geography")


def fig02(prof):
    c = pd.read_csv(RES / "compare_era5_column_reference.csv")
    c = c[c.above_ground & (c.z_km <= Z_MAX + 3)]
    p = prof[prof.z <= Z_MAX]
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 4.6), sharey=True)
    axs[0].plot(c.T_K, c.z_km, "o-", ms=3, color=COLORS["era5"], label="ERA5 $T$")
    axs[0].plot(p.T_dry_C + 273.15, p.z, "--", color=COLORS["cdaac"], label="CDAAC dry $T$")
    axs[0].set_xlabel(r"temperature (K)")
    axs[1].semilogx(c.p_hPa, c.z_km, "o-", ms=3, color=COLORS["era5"], label="ERA5 $p$ (levels)")
    axs[1].semilogx(p.P_dry_hPa, p.z, "--", color=COLORS["cdaac"], label="CDAAC dry $p$")
    axs[1].set_xlabel(r"pressure (hPa)")
    axs[2].semilogx(c.e_hPa, c.z_km, "o-", ms=3, color=COLORS["era5"], label="ERA5 $e$ (hPa)")
    axs[2].semilogx(c.q_kgkg * 1e3, c.z_km, "s:", ms=3, color=COLORS["alt"], label=r"ERA5 $q$ (g kg$^{-1}$)")
    axs[2].set_xlabel(r"$e$ (hPa), $q$ (g kg$^{-1}$)")
    axs[0].set_ylabel(ZLABEL)
    for a, loc in zip(axs, ("center right", "upper right", "lower left")):
        a.set_ylim(0, Z_MAX)
        a.legend(loc=loc)
    fig.suptitle("ERA5 column at the occultation point (17.4°S, 148.4°E), 1 Jan 2024 ~00 UTC", fontsize=9)
    return save(fig, "compare_fig02_era5_thermo")


def fig03(prof):
    p = prof[prof.z <= Z_MAX]
    fig, ax = plt.subplots(figsize=(4.6, 5.2))
    ax.semilogx(p.N_era5_base, p.z, "-", color=COLORS["era5"], lw=2.0, label="ERA5 (collocated)")
    ax.semilogx(p.N_cdaac, p.z, "--", color=COLORS["cdaac"], label="COSMIC-2 CDAAC Ref")
    ax.semilogx(p.N_ours, p.z, ":", color=COLORS["part1"], label="Part 1 Abel retrieval")
    ax.set_xlabel(r"refractivity $N$ (N-units)")
    ax.set_ylabel(ZLABEL)
    ax.set_ylim(0, Z_MAX)
    ax.legend(loc="upper right")
    return save(fig, "compare_fig03_refractivity")


def fig04(prof):
    p = prof[prof.z <= Z_MAX]
    b = p.N_era5_base
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 5.2), sharey=True)
    axs[0].axvline(0, color=INK, lw=0.6)
    axs[0].plot(p.N_cdaac - b, p.z, "-", color=COLORS["cdaac"], lw=0.9, label="CDAAC − ERA5")
    axs[0].plot(p.N_ours - b, p.z, ":", color=COLORS["part1"], lw=0.9, label="Part 1 − ERA5")
    axs[0].set_xlabel(r"$\Delta N$ (N-units)")
    axs[0].set_ylabel(ZLABEL)
    axs[0].legend(loc="upper right")
    a = axs[1]
    a.fill_betweenx(p.z, 100 * (p.N_era5_env_min / b - 1), 100 * (p.N_era5_env_max / b - 1),
                    color=COLORS["env"], lw=0, label="collocation envelope")
    a.axvline(0, color=INK, lw=0.6)
    a.plot(100 * (p.N_cdaac / b - 1), p.z, "-", color=COLORS["cdaac"], lw=0.9, label="CDAAC − ERA5")
    a.plot(100 * (p.N_ours / b - 1), p.z, ":", color=COLORS["part1"], lw=0.9, label="Part 1 − ERA5")
    a.plot(100 * (p.N_era5_S5_constant_g0 / b - 1), p.z, "-.", color=COLORS["alt"], lw=1.2,
           label="ERA5 shift with constant $g_0$ heights (S5)")
    a.set_xlabel(r"$100\,\Delta N / N_\mathrm{ERA5}$ (%)")
    a.set_xlim(-8, 8)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.62, -0.10))
    axs[0].set_ylim(0, Z_MAX)
    axs[0].set_title("(a)", loc="left")
    a.set_title("(b)", loc="left")
    return save(fig, "compare_fig04_difference")


def fig05(prof):
    M = pd.read_csv(RES / "compare_maps_N.csv")
    lo, la, m = lsm()
    hs = sorted(M.z_km.unique())
    fig, axs = plt.subplots(1, len(hs), figsize=(11.0, 3.8), constrained_layout=True)
    for a, h in zip(axs, hs):
        g = M[M.z_km == h]
        lat_u, lon_u = np.unique(g.lat), np.unique(g.lon)
        Z = g.set_index(["lat", "lon"]).N.unstack().loc[lat_u, lon_u].values
        im = a.pcolormesh(lon_u, lat_u, Z, cmap="viridis", shading="nearest")
        a.contour(lo, la, m, levels=[0.5], colors="white", linewidths=0.7)
        tp = prof.iloc[(prof.z - h).abs().argmin()]
        a.plot(prof[prof.z <= Z_MAX].lon, prof[prof.z <= Z_MAX].lat, color="white", lw=0.6)
        a.plot(tp.lon, tp.lat, "o", mfc="none", mec="white", ms=7)
        a.set_aspect(1.0 / np.cos(np.radians(la.mean())))
        a.set_title(f"$z$ = {h:g} km", fontsize=9)
        a.set_xlabel("longitude (°E)")
        a.grid(False)
        cb = fig.colorbar(im, ax=a, shrink=0.75)
        cb.set_label(r"$N$ (N-units)")
    axs[0].set_ylabel("latitude (°N)")
    return save(fig, "compare_fig05_maps")


def fig06():
    S = pd.read_csv(RES / "compare_sensitivity_by_band.csv")
    V = pd.read_csv(RES / "compare_variants.csv")
    names = [v for v in V.variant if v != "base"]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for k, (band, (col, mk)) in enumerate(zip(BANDS, BAND_STYLE)):
        s = S[S.band_km == band].set_index("variant").loc[names]
        y = np.arange(len(names)) + (k - 2) * 0.12
        ax.semilogx(s.max_abs_rel_pct.clip(lower=1e-4), y, mk, color=col, ms=4, ls="none", label=f"{band} km")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels([n + ("" if V.set_index("variant").loc[n, "in_envelope"] else " †") for n in names],
                       fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r"max $|N_\mathrm{variant}/N_\mathrm{baseline} - 1|$ in band (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), title="band")
    ax.set_title("† not in the collocation envelope (error demo, ±1 h bound, or convention)", fontsize=8)
    return save(fig, "compare_fig06_sensitivity")


def fig07():
    P = pd.read_csv(RES / "compare_plane_N.csv")
    s_u, z_u = np.unique(P.s_km), np.unique(P.z_km)
    Z = P.set_index(["z_km", "s_km"]).N.unstack().loc[z_u, s_u].values
    R = 100.0 * (Z / Z[:, [np.argmin(np.abs(s_u))]] - 1.0)
    lim = np.nanpercentile(np.abs(R), 99)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.pcolormesh(s_u, z_u, R, cmap="PuOr_r", vmin=-lim, vmax=lim, shading="nearest")
    sig = np.sqrt(6371.229 * 7.0)
    for x in (-sig, sig):
        ax.axvline(x, color=INK, ls="--", lw=0.8)
    ax.set_xlabel(r"distance along occultation plane $s$ (km)")
    ax.set_ylabel(ZLABEL)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(r"$100\,[N(s,z)/N(0,z) - 1]$ (%)")
    ax.set_title(r"ERA5 horizontal structure sampled by the rays (dashed: $\pm\sqrt{RH}$, $H$ = 7 km)", fontsize=9)
    return save(fig, "compare_fig07_plane")


def main():
    setup_style()
    prof = pd.read_csv(RES / "compare_profiles_G11.csv")
    out = fig01(prof) + fig02(prof) + fig03(prof) + fig04(prof) + fig05(prof) + fig06() + fig07()
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
