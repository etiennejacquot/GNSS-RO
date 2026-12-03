"""Part 2 figures. Reads data/processed/plane_G11.nc (37PL, src/build_plane.py) and
data/processed/plane_G11_L137.nc (L137, src/build_plane_l137.py), and results/plane_l137_*.csv.

  plane_l137_fig01_profiles s = 0 column: N(L137)/N(37PL) - 1 (0-45 km); dN/dz in the lowest 3 km for both level sources with
                       the critical gradient; bending angle L137 vs 37PL at the background-table impact heights
  plane_l137_fig02_ducting dN/dz in the lowest 2 km on the plane, 37PL and L137, with the critical (super-refraction) contour
Style as plane_plots (era5_compare_plots helpers). Usage (from part2/): ../.venv/bin/python -I src/plane_l137_plots.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import era5_compare_plots as S1  # noqa: E402  (style helpers only)
import plane_plots as S2  # noqa: E402  (colours, labels)

RES = Path("results")
OI, ZLAB, SLAB = S2.OI, S1.ZLABEL, S2.SLAB


def load():
    return (xr.open_dataset("data/processed/plane_G11.nc").load(),
            xr.open_dataset("data/processed/plane_G11_L137.nc").load())


def dNdz(pl):
    z = pl.z.values
    g = np.gradient(pl.N.values, z, axis=1)
    crit = -(1e6 + pl.N.values) / (pl.attrs["R_ref_km"] + z[None, :])
    return g, crit


def fig01(p37, pml):
    j37, jml = int(np.argmin(np.abs(p37.s.values))), int(np.argmin(np.abs(pml.s.values)))
    z37 = p37.z.values
    Nml = pml.N.isel(s=jml).interp(z=z37).values
    fig, axs = plt.subplots(1, 3, figsize=(10.0, 4.4), gridspec_kw={"width_ratios": [1, 1, 1]})
    k = z37 <= 45
    axs[0].plot(100 * (Nml[k] / p37.N.values[j37, k] - 1), z37[k], color=OI["black"], lw=0.8)
    axs[0].axvline(0, color="#999999", lw=0.6)
    axs[0].set_xlabel(r"$N_{\rm L137}/N_{\rm 37PL}-1$ (%)")
    axs[0].set_ylabel(ZLAB)
    axs[0].set_title("(a) $s=0$", loc="left")
    for pl, lab, c in ((p37, "37 pressure levels", OI["blue"]), (pml, "L137 model levels", OI["orange"])):
        g, crit = dNdz(pl)
        j = int(np.argmin(np.abs(pl.s.values)))
        m = pl.z.values <= 3
        axs[1].plot(g[j, m], pl.z.values[m], color=c, lw=0.9, label=lab)
    axs[1].plot(crit[jml, pml.z.values <= 3], pml.z.values[pml.z.values <= 3], color=OI["verm"], ls="--", lw=0.9,
                label="critical $-10^6 n/r$")
    axs[1].set_xlabel(r"$\partial N/\partial z$ (N-units km$^{-1}$)")
    axs[1].set_ylabel(ZLAB)
    axs[1].set_xlim(-460, 10)
    axs[1].legend(loc="upper left", fontsize=7)
    axs[1].set_title("(b) $s=0$, lowest 3 km", loc="left")
    bg = pd.read_csv(RES / "plane_l137_background.csv")
    axs[2].plot(bg.rel_alpha_L137_vs_37PL_pct, bg.impact_height_km, "o-", color=OI["black"], ms=4, lw=0.8)
    axs[2].axvline(0, color="#999999", lw=0.6)
    axs[2].set_xlabel(r"$\alpha_{\rm L137}/\alpha_{\rm 37PL}-1$ (%)")
    axs[2].set_ylabel(r"impact height $a-R$ (km)")
    axs[2].set_title("(c) bending, $s=0$ column", loc="left")
    return S1.save(fig, "plane_l137_fig01_profiles")


def fig02(p37, pml):
    fig, axs = plt.subplots(2, 1, figsize=(8.0, 6.4), sharex=True)
    for ax, pl, lab in ((axs[0], p37, "(a) 37 pressure levels"), (axs[1], pml, "(b) L137 model levels")):
        g, crit = dNdz(pl)
        s, z = pl.s.values, pl.z.values
        k = z <= 2
        im = ax.pcolormesh(s, z[k], g[:, k].T, cmap="viridis_r", vmin=-200, vmax=0, shading="auto", rasterized=True)
        ax.contour(s, z[k], (g - crit)[:, k].T, levels=[0.0], colors=[OI["verm"]], linewidths=0.8)
        ax.set_ylabel(ZLAB)
        ax.set_title(lab + r"; red contour: $\partial N/\partial z = -10^6 n/r$", loc="left")
        ax.grid(False)
    axs[1].set_xlabel(SLAB)
    fig.colorbar(im, ax=axs, extend="min").set_label(r"$\partial N/\partial z$ (N-units km$^{-1}$)")
    return S1.save(fig, "plane_l137_fig02_ducting")


def main():
    S1.setup_style()
    p37, pml = load()
    for o in fig01(p37, pml) + fig02(p37, pml):
        print(o)


if __name__ == "__main__":
    main()
