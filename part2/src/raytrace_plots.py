"""Part 2 figure (reads only results/raytrace_*.csv written by src/raytrace_validate.py).
  raytrace_fig01_validation (a) |relative bending difference| vs tangent height: 2D tracer vs Part 1 forward model in the
                       spherical L137 s = 0 column (T18b) and step halving 0.25 -> 0.125 km on the real L137 plane (T21);
                       (b) asymptotic impact parameters minus the tangent-point index, a_T - a_t (GNSS end), a_R - a_t
                       (LEO end) and their mean, on the L137 plane.
Usage (from part2/): ../.venv/bin/python -I src/raytrace_plots.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import era5_compare_plots as S1  # noqa: E402
import plane_plots as S2  # noqa: E402

RES = Path("results")
OI = S2.OI
TLAB = r"tangent height $z_t$ above geoid at $s=0$ (km)"


def main():
    S1.setup_style()
    sph = pd.read_csv(RES / "raytrace_spherical.csv")
    conv = pd.read_csv(RES / "raytrace_convergence.csv")
    rays = pd.read_csv(RES / "raytrace_rays_G11_L137.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.4))
    ax = axs[0]
    k = (conv.z_t_km >= 1.0) & np.isfinite(conv.rel_diff)
    ax.semilogx(np.maximum(np.abs(conv.rel_diff[k]), 1e-12), conv.z_t_km[k], ".", ms=2.5, color=OI["blue"],
                label=r"step $0.25$ vs $0.125$ km (T21)")
    ax.semilogx(np.maximum(np.abs(sph.rel_diff), 1e-12), sph.z_t_km, "o", ms=3.0, mfc="none", color=OI["verm"],
                label="spherical column vs Part 1 (T18b)")
    ax.axvline(2e-5, color="#555555", ls="--", lw=0.8, label=r"criterion $2\times10^{-5}$")
    ax.set_xlabel(r"$|\alpha/\alpha_{\rm ref}-1|$")
    ax.set_ylabel(TLAB)
    ax.set_xlim(1e-10, 1e-4)
    ax.set_ylim(0, 60)
    ax.set_title("(a) numerical accuracy, L137", loc="left")
    ax.legend(loc="upper right", framealpha=0.9, frameon=True)
    ax = axs[1]
    k = (rays.z_t_km <= 20.0) & (rays["flags"] == 0)
    for col, lab, c in (("h_aT_km", r"$a_T-a_t$ (GNSS end)", OI["blue"]), ("h_aR_km", r"$a_R-a_t$ (LEO end)", OI["orange"]),
                        ("h_amean_km", r"$\bar a-a_t$", OI["black"])):
        ax.plot(1e3 * (rays[col][k] - rays.h_at_km[k]), rays.z_t_km[k], color=c, lw=0.9, label=lab)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.axhline(1.0, color=OI["verm"], ls="--", lw=0.8, label=r"$z_{\min}=1$ km")
    ax.set_xlabel("impact-parameter difference (m)")
    ax.set_ylabel(TLAB)
    ax.set_ylim(0, 20)
    ax.set_title("(b) ray index in 2D, L137 plane", loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    for o in S1.save(fig, "raytrace_fig01_validation"):
        print(o)


if __name__ == "__main__":
    main()
