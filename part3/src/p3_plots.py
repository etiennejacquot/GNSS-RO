"""Part 3 slide figures (read only stored files; run after src/p3_july.py).

  fig01 eps(z) across all planes: median and 10-90 % band, training day and July, G11 marked
  fig02 per-case RMS eps at 1-2 km vs plane azimuth (orientation effect), lines join planes through one tangent point
  fig03 model comparison: RMS at 1-2 and 2-5 km with 95 % cluster-bootstrap intervals, CV vs July
  fig04 ablation: feature sets and background variants (ridge, HistGB, MLP; physical correction backgrounds)

Usage (from part3/): ../.venv/bin/python -I src/p3_plots.py > results/p3_plots_stdout.txt
Index a_t; eps vs R0. Okabe-Ito colours; every series also has its own marker.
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
import p3_common as K  # noqa: E402
import p3_models as Mo  # noqa: E402

FIG = K.PART3 / "figures"
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}
ZLAB = r"geometric height above geoid $z$ (km)"
EPS = r"$\varepsilon = N_{\rm Abel}/N_{R0} - 1$ (%)"
YT = [1, 2, 5, 10, 20, 45]
SET_STYLE = {"CV": (OI["blue"], "o", "training day, spatial-block CV"), "July": (OI["verm"], "s", "July (final test, once)")}
LABEL = {"none": "no correction", "const": "constant bias", "height": "mean by height", "ridge:A": "ridge (A)",
         "ridge:AB10_own": "ridge (A+B)", "phys:own": r"physical $\delta\alpha_{\rm lin}$ (no fit)",
         "histgb:A": "HistGB (A)", "histgb:AB_own": "HistGB (A+B)", "mlp:A": "MLP (A)", "mlp:AB_own": "MLP (A+B)"}


def style():
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16, "legend.fontsize": 12.5,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "lines.linewidth": 2.0,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "svg.hashsalt": "p3", "path.simplify": False})


def save(fig, name):
    for ext in ("pdf", "png"):
        md = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight", metadata=md)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf/.png")


def logz(ax):
    ax.set_yscale("log")
    ax.set_ylim(1, 45)
    ax.set_yticks(YT)
    ax.set_yticklabels([str(t) for t in YT])
    ax.minorticks_off()


def fig01(tr, te):
    g11 = pd.read_csv(K.PART2 / "results/symmetry_profiles.csv")
    g11 = g11[(g11.plane == "L137") & (g11.run == "lam=1.0")]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for d, (col, mk, lab), off in ((tr, SET_STYLE["CV"], 0), (te, SET_STYLE["July"], 1)):
        name = "training day" if off == 0 else "July"
        p = d.pivot(index="xa_z", columns="case_id", values="y_eps_at") * 100
        q10, q50, q90 = (p.quantile(q, axis=1) for q in (0.1, 0.5, 0.9))
        z = p.index.values
        ax.fill_betweenx(z, q10, q90, color=col, alpha=0.22 if off == 0 else 0.18, lw=0)
        ax.plot(q50, z, color=col, ls="-" if off == 0 else "--",
                label=f"{name}: median, 10–90 % ({p.shape[1]} cases)")
    ax.plot(g11.eps_a_t_R0 * 100, g11.z_km, color=OI["black"], lw=1.6, ls=":", label="G11")
    ax.axvline(0, color="0.5", lw=0.8)
    logz(ax)
    ax.set_xlabel(EPS)
    ax.set_ylabel(ZLAB)
    ax.set_title("Spherical-symmetry error of the Abel retrieval")
    ax.legend(loc="upper left", frameon=False, fontsize=11.5)
    save(fig, "p3_fig01_eps_vs_height")


def fig02(tr, te):
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    for d, key in ((tr, "CV"), (te, "July")):
        col, mk, _ = SET_STYLE[key]
        m = (d.xa_z >= 1 - 1e-9) & (d.xa_z < 2 - 1e-9)
        r = d[m].groupby(["case_id", "ref_point", "azim_deg"]).y_eps_at.apply(lambda x: 100 * np.sqrt(np.nanmean(x ** 2)))
        r = r.reset_index().groupby(["ref_point", "azim_deg"]).y_eps_at.mean().reset_index()   # mean of 2 hours
        gq = r.dropna().groupby("ref_point").y_eps_at.agg(["min", "max", "count"])
        gq = gq[gq["count"] >= 3]
        q = gq["max"] / gq["min"]
        print(f"fig02 {key}: tangent points with >= 3 azimuths: {len(gq)}; max/min RMS eps(1-2 km) across azimuths: "
              f"median {q.median():.2f}, range {q.min():.2f}-{q.max():.2f}")
        for _, g in r.groupby("ref_point"):
            if len(g) > 1:
                g = g.sort_values("azim_deg")
                ax.plot(g.azim_deg, g.y_eps_at, color=col, lw=0.9, alpha=0.6)
        jit = -2.0 if key == "CV" else 2.0
        ax.plot(r.azim_deg + jit, r.y_eps_at, ls="none", marker=mk, color=col, ms=7,
                mfc=col if key == "CV" else "white",
                label=("training day" if key == "CV" else "July") + f" ({len(r)} planes)")
    ax.set_xticks(range(0, 180, 30))
    ax.set_xlabel(r"plane azimuth $A$ (deg; $A \equiv A + 180°$)")
    ax.set_ylabel(r"RMS $\varepsilon$ at $z$ = 1–2 km (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("Orientation effect (lines join planes through one tangent point)", fontsize=13.5)
    ax.legend(frameon=False)
    save(fig, "p3_fig02_eps_vs_azimuth")


def dotwhisker(ax, rows, models, band, labels):
    y = np.arange(len(models))[::-1]
    for (key, met), dy in zip(rows.items(), (0.17, -0.17)):
        col, mk, lab = SET_STYLE[key]
        mb = met[(met.idx == "at") & (met.band == band)].set_index("model").loc[models]
        ax.errorbar(100 * mb.rms, y + dy, xerr=[100 * (mb.rms - mb.rms_lo), 100 * (mb.rms_hi - mb.rms)], fmt=mk,
                    color=col, ms=6.5, capsize=3, lw=1.4, label=lab)
        r0 = 100 * mb.loc["none", "rms"] if "none" in mb.index else None
        if r0 is not None:
            ax.axvline(r0, color=col, lw=0.9, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(m, m) for m in models])
    ax.set_xlim(left=0)
    ax.set_title(f"$z$ = {band} km")
    ax.set_xlabel(r"RMS of corrected $\varepsilon$ (%)")


def fig03(cv, jl):
    models = list(LABEL)
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.4), sharey=True)
    for ax, b in zip(axs, ("1-2", "2-5")):
        dotwhisker(ax, {"CV": cv, "July": jl}, models, b, LABEL)
    axs[0].legend(loc="lower right", frameon=False, fontsize=11)
    fig.suptitle("Corrections compared (95 % bootstrap over tangent points; dotted: no correction)", fontsize=14.5)
    fig.tight_layout()
    save(fig, "p3_fig03_model_comparison")


def fig04(cv, jl):
    lab = {"none": "no correction"}
    models = ["none"]
    for fam, ab, name in (("ridge", "AB10", "ridge"), ("histgb", "AB", "HistGB"), ("mlp", "AB", "MLP")):
        for fs, t in (("A", "A only"), ("B_own", "B only"), (f"{ab}_own", "A+B"), ("B_oth", "B, 1 h old"),
                      ("B_smo", "B, smoothed"), ("B_shuf", "B, shuffled"), ("B_h7", r"B, $\sigma$ from 7 km")):
            models.append(f"{fam}:{fs}")
            lab[f"{fam}:{fs}"] = f"{name}: {t}"
    for v, t in (("own", "own"), ("oth", "1 h old"), ("smo", "smoothed")):
        models.append(f"phys:{v}")
        lab[f"phys:{v}"] = f"physical: bg {t}"
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 11.5), sharey=True)
    for ax, b in zip(axs, ("1-2", "2-5")):
        dotwhisker(ax, {"CV": cv, "July": jl}, models, b, lab)
        for yy in (len(models) - 1.5, len(models) - 8.5, len(models) - 15.5, len(models) - 22.5):
            ax.axhline(yy, color="0.85", lw=0.8)
    axs[0].legend(loc="lower right", frameon=False, fontsize=11)
    fig.suptitle("Ablation: A = observation only, B = background horizontal structure (upper bound)", fontsize=14.5)
    fig.tight_layout()
    save(fig, "p3_fig04_ablation")


def main():
    style()
    FIG.mkdir(exist_ok=True)
    tr, _ = Mo.load("train")
    te, _ = Mo.load("test")
    cv = pd.read_csv(K.RES / "p3_cv_metrics.csv")
    jl = pd.read_csv(K.RES / "p3_july_metrics.csv")
    fig01(tr, te)
    fig02(tr, te)
    fig03(cv, jl)
    fig04(cv, jl)
    return 0


if __name__ == "__main__":
    sys.exit(main())
