"""Part 2 slide figures (read only results/symmetry_*.csv written by src/symmetry_experiment.py).
  symmetry_fig_a_error_vs_height relative N error (Abel retrieval vs R0, index a_t) vs geometric height for each lambda,
                              plus the 37-level plane at lambda = 1
  symmetry_fig_b_error_vs_lambda delta eps(lambda) at 2, 5 and 10 km with the linear prediction lambda * delta eps(1)
  symmetry_fig_c_bending_2d_vs_1d (alpha_2D - alpha_1D) / alpha_1D vs impact height a_t - R for each lambda
  symmetry_fig_d_index_component eps(a_mean) - eps(a_t) vs height: full field, symmetric-only, antisymmetric-only
  symmetry_fig_e_hsym delta eps for the full, symmetric-only and antisymmetric-only fields (H-sym)
A5: N_lambda is a kinematic sensitivity field, not hydrostatically consistent.
Usage (from part2/): ../.venv/bin/python -I src/symmetry_plots.py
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
ZLAB = r"geometric height above geoid $z$ (km)"
LAM_COL = {0.0: OI["black"], 0.25: OI["sky"], 0.5: OI["blue"], 0.75: OI["orange"], 1.0: OI["verm"]}
YT = [1, 2, 5, 10, 20, 45]


def slide_style():
    S1.setup_style()
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16, "legend.fontsize": 12.5,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "lines.linewidth": 2.0})


def logz(ax, top=45):
    ax.set_yscale("log")
    ax.set_ylim(1, top)
    ax.set_yticks(YT)
    ax.set_yticklabels([str(t) for t in YT])
    ax.minorticks_off()


def main():
    slide_style()
    P = pd.read_csv(RES / "symmetry_profiles.csv")
    B = pd.read_csv(RES / "symmetry_bending.csv")
    L = P[P.plane == "L137"]

    def prof(run, col, plane="L137"):
        x = P[(P.plane == plane) & (P.run == run)]
        return x.z_km.values, x[col].values

    # (a) relative N error vs height
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    for lam, c in LAM_COL.items():
        z, e = prof(f"lam={lam}", "eps_a_t_R0")
        ax.plot(100 * e, z, color=c, label=rf"$\lambda={lam:g}$")
    z, e = prof("lam=1.0", "eps_a_t_R0", "37PL")
    ax.plot(100 * e, z, color="#777777", ls="--", lw=1.5, label=r"$\lambda=1$, 37 levels")
    ax.axvline(0, color="#999999", lw=0.8)
    logz(ax)
    ax.set_xlabel(r"retrieval error $N_{\rm Abel}/N_0-1$ (%)")
    ax.set_ylabel(ZLAB)
    ax.set_title("Abel error from horizontal structure (G11)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    S1.save(fig, "symmetry_fig_a_error_vs_height")

    # (b) error vs lambda at 3 heights
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    lams = np.array([0, 0.25, 0.5, 0.75, 1.0])
    e0 = prof("lam=0.0", "eps_a_t_R0")[1]
    for zk, c, mk in ((2.0, OI["verm"], "o"), (5.0, OI["blue"], "s"), (10.0, OI["green"], "^")):
        i = int(np.argmin(np.abs(L.z_km.unique() - zk)))
        d = np.array([prof(f"lam={x}", "eps_a_t_R0")[1][i] - e0[i] for x in lams])
        ax.plot(lams, 100 * d, mk, color=c, ms=9, label=rf"$z={zk:g}$ km")
        ax.plot(lams, 100 * lams * d[-1], color=c, lw=1.2, ls="--")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.plot([], [], color="#555555", ls="--", lw=1.2, label=r"linear: $\lambda\,\delta\epsilon(1)$")
    ax.set_xlabel(r"horizontal-structure scale $\lambda$")
    ax.set_ylabel(r"$\delta\epsilon(\lambda)=\epsilon(\lambda)-\epsilon(0)$ (%)")
    ax.set_title(r"Retrieval error vs gradient scale $\lambda$", loc="left")
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    S1.save(fig, "symmetry_fig_b_error_vs_lambda")

    # (c) 2D minus 1D bending angle
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    for lam, c in list(LAM_COL.items())[1:]:
        x = B[(B.plane == "L137") & (B.run == f"lam={lam}") & (B.z_t_km >= 1.0)]
        ax.plot(100 * x.dalpha_rel_at, x.h_at_km, color=c, lw=1.4, label=rf"$\lambda={lam:g}$")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(2, 45)
    ax.set_yticks([2, 5, 10, 20, 45])
    ax.set_yticklabels(["2", "5", "10", "20", "45"])
    ax.minorticks_off()
    ax.set_xlabel(r"$(\alpha_{\rm 2D}-\alpha_{\rm 1D})/\alpha_{\rm 1D}$ (%)")
    ax.set_ylabel(r"impact height $a_t-R$ (km)")
    ax.set_title("Bending angle: 2D vs spherical", loc="left")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    S1.save(fig, "symmetry_fig_c_bending_2d_vs_1d")

    # (d) index component
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    for run, c, lab in (("lam=1.0", OI["verm"], r"full field ($\lambda=1$)"), ("sym", OI["blue"], "symmetric part only"),
                        ("anti", OI["orange"], "antisymmetric part only")):
        z, ea = prof(run, "eps_a_mean_R0")
        _, et = prof(run, "eps_a_t_R0")
        ax.plot(100 * (ea - et), z, color=c, lw=2.0 if run != "sym" else 1.4, ls="-" if run != "sym" else "--",
                label=lab)
    ax.axvline(0, color="#999999", lw=0.8)
    logz(ax, 20)
    ax.set_xlabel(r"$\epsilon(\bar a)-\epsilon(a_t)$ (%)")
    ax.set_ylabel(ZLAB)
    ax.set_title(r"Impact-parameter component, $\bar a=(a_T+a_R)/2$", loc="left")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    S1.save(fig, "symmetry_fig_d_index_component")

    # (e) H-sym
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    for run, c, lab, ls in (("lam=1.0", OI["verm"], "full field", "-"), ("sym", OI["blue"], "symmetric part only", "--"),
                            ("anti", OI["orange"], "antisymmetric part only", "-")):
        z, e = prof(run, "eps_a_t_R0")
        ax.plot(100 * (e - e0), z, color=c, ls=ls, lw=2.0 if ls == "-" else 1.6, label=lab)
    ax.axvline(0, color="#999999", lw=0.8)
    logz(ax)
    ax.set_xlabel(r"$\delta\epsilon$ (%), index $a_t$")
    ax.set_ylabel(ZLAB)
    ax.set_title("Symmetric part drives the error (1-10 km)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    S1.save(fig, "symmetry_fig_e_hsym")
    print("wrote symmetry_fig_a..e (PDF + PNG)")


if __name__ == "__main__":
    main()
