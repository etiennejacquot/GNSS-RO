"""Publication-quality figures (Matplotlib mathtext, white background, PDF + PNG in figures/).

Observation figures (observations only, no inversion):
  fig01_bending_angle_vs_impact_height   alpha (L3, ``Bend_ang``) vs impact height, 5 profiles
  fig02_cdaac_refractivity               CDAAC ``Ref`` vs ``MSL_alt``, 5 profiles
  fig03_bending_angle_L1_L2_L3            L1/L2/L3 bending angles, ionospheric correction, and the L3 residual
                                         from a smooth fit (stands in for a raw-vs-optimized
                                         figure: the files contain no optimized bending angle)
Synthetic validation figures ( read results/synthetic_*.csv from src/synthetic_validation.py):
  fig04_synthetic_validation            truth vs Abel retrieval and relative error (pairs A and B)
  fig05_convergence                      max relative error vs grid spacing (order-2 reference)
  fig06_upper_boundary                   truncation / tail error and propagated upper-air noise vs height

Comparison figures (COSMIC-2 vs CDAAC; read results/cdaac_*.csv from src/validate.py and src/high_altitude_prediction.py):
  fig07_retrieval_vs_cdaac               our Abel retrieval (case a) vs CDAAC Ref, 5 profiles
  fig08_error_vs_altitude                (a) dN, (b) |dN/N| with the pre-registered envelope E_p and z*
  fig09_upper_boundary_sensitivity       |dN/N| for cases a, b1, b2, one panel per profile
Height conversion:
  fig10_height_conversion_residual       height-conversion residual (dz_row with the d(ln n) part removed),
                                         binned max per profile, vs the float32 rounding budget of the
                                         stored inputs (writes results/height_residual_budget.csv)

Colours: Okabe & Ito (2008), a colour-vision-deficiency-safe set. Every series also has its own line
style, so identity never depends on colour alone.
PDFs are written without a CreationDate, so reruns give byte-identical files (reproducibility check).
Usage: ../.venv/bin/python -I src/plotting.py data/raw/cosmic2_nrt_2024_001   (figs 1-3)
       ../.venv/bin/python -I src/plotting.py synthetic                       (figs 4-6)
       ../.venv/bin/python -I src/plotting.py cosmic                          (figs 7-10)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Keep Matplotlib's font cache inside the project (its default, ~/.matplotlib, is outside it).
# Must be set before matplotlib is imported.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_data import _expo, open_profile  # noqa: E402
from inventory import load_inventory  # noqa: E402

FIGDIR = Path("figures")
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]
INK, MUTED = "#222222", "#666666"
EXAMPLE = "C2E1.2024.001.00.01.G11"  # Fig 3 profile: the selected profile reaching lowest (Ref to 0.02 km MSL)


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#dddddd",
        "grid.linewidth": 0.5, "lines.linewidth": 1.2, "legend.frameon": False,
        "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": True, "axes.spines.right": True,
        "pdf.fonttype": 42,  # embed TrueType fonts (journal requirement), not Type 3
    })


def save(fig, name: str, figdir: Path | None = None) -> list[Path]:
    figdir = FIGDIR if figdir is None else Path(figdir)
    figdir.mkdir(exist_ok=True)
    out = [figdir / f"{name}.pdf", figdir / f"{name}.png"]
    fig.savefig(out[0], bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out[1], dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _label(row) -> str:
    lat = row["lat"]
    return f"{row['fileStamp'][:4]} {row['gnss']}  {abs(lat):.1f}°{'N' if lat >= 0 else 'S'}, {row['setting_or_rising']}"


def fig01(rawdir: Path, sel) -> list[Path]:
    fig, ax = plt.subplots(figsize=(4.6, 5.2))
    n_omit = 0
    for i, (_, row) in enumerate(sel.iterrows()):
        with open_profile(rawdir / row["file"]) as ds:
            h = ds["Impact_height"].values.astype(float)
            a = ds["Bend_ang"].values.astype(float)
        pos = a > 0
        n_omit += int((np.isfinite(a) & ~pos).sum())
        ax.plot(np.where(pos, a, np.nan), h, color=COLORS[i], ls=STYLES[i], lw=1.0, label=_label(row))
    ax.set_xscale("log")
    ax.set_xlim(1e-7, 5e-2)  # below ~1e-7 rad the log axis only magnifies noise dips toward zero
    ax.set_xlabel(r"bending angle $\alpha$ (rad)")
    ax.set_ylabel(r"impact height $a - r_{\mathrm{ref}}$ (km)")
    ax.set_ylim(0, 80)
    ax.legend(loc="upper right")
    ax.set_title(r"COSMIC-2 ionosphere-corrected bending angle (Bend_ang)", fontsize=9)
    print(f"fig01: {n_omit} samples with alpha <= 0 cannot be shown on the log axis (all above 20 km)")
    return save(fig, "fig01_bending_angle_vs_impact_height")


def fig02(rawdir: Path, sel) -> list[Path]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 5.0))
    for i, (_, row) in enumerate(sel.iterrows()):
        with open_profile(rawdir / row["file"]) as ds:
            z = ds["MSL_alt"].values.astype(float)
            N = ds["Ref"].values.astype(float)
        for ax in (ax1, ax2):
            ax.plot(N, z, color=COLORS[i], ls=STYLES[i], lw=1.0, label=_label(row))
    ax1.set_xscale("log"); ax1.set_ylim(0, 60)
    ax1.set_xlabel(r"refractivity $N$ (N-units)"); ax1.set_ylabel(r"altitude above MSL $z$ (km)")
    ax1.set_title("(a) full profile, logarithmic $N$", fontsize=9)
    ax2.set_ylim(0, 20); ax2.set_xlim(0, None)
    ax2.set_xlabel(r"refractivity $N$ (N-units)")
    ax2.set_title("(b) lowest 20 km, linear $N$", fontsize=9)
    ax2.legend(loc="upper right")
    fig.suptitle(r"CDAAC refractivity $N = (n-1)\times 10^{6}$ (Ref), COSMIC-2, 2024-01-01", fontsize=10)
    fig.tight_layout()
    return save(fig, "fig02_cdaac_refractivity")


def fig03(rawdir: Path, sel) -> list[Path]:
    row = sel[sel["fileStamp"] == EXAMPLE].iloc[0]
    with open_profile(rawdir / row["file"]) as ds:
        h = ds["Impact_height"].values.astype(float)
        a1, a2, a3 = (ds[v].values.astype(float) for v in ("Bend_ang1", "Bend_ang2", "Bend_ang"))
        stdv = float(ds.attrs["stdv"])
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.0, 5.0), sharey=True)
    for x, lab, c, s in ((a1, r"$\alpha_1$ (L1, Bend_ang1)", COLORS[0], "-"),
                         (a2, r"$\alpha_2$ (L2, Bend_ang2)", COLORS[1], "--"),
                         (a3, r"$\alpha_3$ (iono-corrected, Bend_ang)", INK, "-")):
        ax1.plot(np.where(x > 0, x, np.nan), h, color=c, ls=s, lw=1.0 if c != INK else 0.8, label=lab)
    ax1.set_xscale("log"); ax1.set_ylim(0, 80); ax1.set_xlim(1e-7, 5e-2)
    ax1.set_xlabel(r"bending angle (rad)"); ax1.set_ylabel(r"impact height $a - r_{\mathrm{ref}}$ (km)")
    ax1.set_title(r"(a) L1, L2 and corrected $\alpha$", fontsize=9); ax1.legend(loc="lower left")

    ax2.plot((a1 - a3) * 1e6, h, color=COLORS[2], lw=1.0)
    ax2.axvline(0, color=MUTED, lw=0.6)
    ax2.axhline(20, color=MUTED, lw=0.6, ls=":")
    ax2.text(0.04, 20.6, "L2 available\nabove 20 km", ha="left", va="bottom", fontsize=7.5, color=MUTED,
             transform=ax2.get_yaxis_transform())
    ax2.set_xlabel(r"$\alpha_1 - \alpha_3$ ($\mu$rad)")
    ax2.set_title("(b) applied ionospheric correction", fontsize=9)

    m = (h >= 40) & np.isfinite(a3)
    hm, am = h[m], a3[m]
    from scipy.optimize import curve_fit
    pos = am > 0
    p = np.polyfit(hm[pos], np.log(am[pos]), 1)
    popt, _ = curve_fit(_expo, hm, am, p0=(p[1], -1 / p[0]), maxfev=20000)
    res = (am - _expo(hm, *popt)) * 1e6
    ax3.axvspan(-stdv * 1e6, stdv * 1e6, color="#e8e8e8", lw=0, label=r"$\pm$ stdv attribute (CDAAC, 60–80 km)")
    ax3.plot(res, hm, color=INK, lw=0.8, label=r"$\alpha_3 - A\,e^{-h/H}$")
    ax3.axhline(65, color=MUTED, lw=0.6, ls=":")
    ax3.text(0.04, 36.0, "dotted line, 65 km: above it,\nCDAAC's optimized profile =\nclimatology (smooth, > 0)",
             ha="left", va="top", fontsize=7.5, color=MUTED, transform=ax3.get_yaxis_transform(),
             bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax3.axvline(0, color=MUTED, lw=0.6)
    ax3.set_xlabel(r"residual from smooth fit ($\mu$rad)")
    ax3.set_title(f"(c) residual, fit over 40–80 km ($H$ = {popt[1]:.1f} km)", fontsize=9)
    ax3.legend(loc="lower right")
    fig.suptitle(f"{row['fileStamp']}  ({_label(row)})", fontsize=10)
    fig.tight_layout()
    return save(fig, "fig03_bending_angle_L1_L2_L3")


RES = Path("results")


def fig04() -> list[Path]:
    import pandas as pd
    A = pd.read_csv(RES / "synthetic_accuracy_pairA.csv")
    B = pd.read_csv(RES / "synthetic_accuracy_pairB.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True)
    ax1.plot(B.N_true, B.z_km, color=INK, lw=2.4, alpha=0.35, label=r"truth $N_0\,e^{-z/H}$")
    ax1.plot(B.N_ret[::150], B.z_km[::150], "o", ms=3.5, mfc="none", color=COLORS[0],
             label="Abel retrieval")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"refractivity $N$ (N-units)")
    ax1.set_ylabel(r"geometric height $z$ (km)")
    ax1.set_title(r"(a) pair B: $N_0=300$, $H=7$ km", fontsize=9)
    ax1.legend(loc="upper right")
    ax2.plot(1e6 * A.rel_err, A.z_km, color=COLORS[0], ls=STYLES[0], label="A: analytic Bessel pair")
    ax2.plot(1e6 * B.rel_err, B.z_km, color=COLORS[1], ls=STYLES[1], label="B: numerical forward model")
    ax2.axvline(0, color=MUTED, lw=0.6)
    ax2.set_xlabel(r"$(N_{\mathrm{ret}}-N_{\mathrm{true}})/N_{\mathrm{true}}$  ($10^{-6}$)")
    ax2.set_title(r"(b) relative error, $\Delta a = 20$ m", fontsize=9)
    ax2.set_xlim(-0.6, 1.45)
    ax2.legend(loc="upper left", fontsize=7)
    ax1.set_ylim(0, 60)
    fig.tight_layout()
    return save(fig, "fig04_synthetic_validation")


def fig05() -> list[Path]:
    import pandas as pd
    C = pd.read_csv(RES / "synthetic_convergence.csv")
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    da = C.da_m.to_numpy(float)
    ax.loglog(da, C.max_rel_err_pairA, "o-", color=COLORS[0], label="A: analytic Bessel pair")
    ax.loglog(da, C.max_rel_err_pairB, "s--", color=COLORS[1], mfc="none", label="B: numerical forward model")
    ref = C.max_rel_err_pairA[C.da_m == 100].iloc[0] * (da / 100.0) ** 2
    ax.loglog(da, ref, ":", color=MUTED, label=r"$\propto \Delta a^{2}$")
    ax.axvline(20, color=MUTED, lw=0.8, ls="-.")
    ax.text(21, 3e-4, "COSMIC-2\ngrid (20 m)", fontsize=8, color=MUTED)
    ax.set_xlabel(r"impact-height spacing $\Delta a$ (m)")
    ax.set_ylabel(r"max $|\Delta N/N|$ at $h_x = x - R$ = 0–60 km")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return save(fig, "fig05_convergence")


def fig06() -> list[Path]:
    import pandas as pd
    P = pd.read_csv(RES / "synthetic_tail_profiles.csv")
    Nz = pd.read_csv(RES / "synthetic_noise.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.8), sharey=True)
    tops = sorted(P.top_km.unique())
    for i, top in enumerate(tops):
        d = P[(P.top_km == top) & (P.case == "truncation")]
        ax1.plot(np.abs(d.rel_err), d.z_km, color=COLORS[i % 5], ls=STYLES[i % 5], label=f"top {top:.0f} km")
    d = P[(P.top_km == 80) & (P.case == "exp_tail")]
    ax1.plot(np.abs(d.rel_err).clip(1e-12), d.z_km, color=INK, lw=0.8, label="top 80 km + exp. tail")
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.axvline(1e-3, color=MUTED, lw=0.6, ls=":")
        ax.axvline(1e-4, color=MUTED, lw=0.6, ls=":")
        ax.set_xlim(1e-9, 2)
    ax1.set_ylim(0, 150)
    ax1.set_xlabel(r"$|\Delta N/N|$ relative to a 200 km top")
    ax1.set_ylabel(r"geometric height $z$ (km)")
    ax1.set_title("(a) upper-boundary truncation (pair B)", fontsize=9)
    ax1.legend(loc="upper left", fontsize=7)
    tr = P[(P.top_km == 80) & (P.case == "truncation")]
    ax2.plot(np.abs(tr.rel_err), tr.z_km, color=COLORS[2], ls=STYLES[2], label="truncation at 80 km")
    ax2.plot(Nz.rms_rel, Nz.z_km, color=COLORS[1], ls=STYLES[0], label="noise: RMS")
    ax2.plot(Nz.p95_abs_rel, Nz.z_km, color=COLORS[1], ls=STYLES[1], label="noise: 95th percentile")
    ax2.axhline(50, color=MUTED, lw=0.6)
    ax2.text(2e-9, 51, "noise added above 50 km", fontsize=7, color=MUTED)
    ax2.set_xlabel(r"$|\Delta N/N|$")
    ax2.set_title(r"(b) 1 $\mu$rad correlated noise, top 80 km", fontsize=9)
    ax2.legend(loc="center left", fontsize=7)
    fig.tight_layout()
    return save(fig, "fig06_upper_boundary")


Z_STAR = 20.0  # pre-registered (results/high_altitude_prediction.md)


def _comparisons(sel):
    import pandas as pd
    return {r["fileStamp"]: pd.read_csv(RES / f"cdaac_comparison_{r['fileStamp']}.csv") for _, r in sel.iterrows()}


def fig07(sel) -> list[Path]:
    D = _comparisons(sel)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 5.0))
    for i, (_, row) in enumerate(sel.iterrows()):
        d = D[row["fileStamp"]]
        d = d[d.case == "a"]
        for ax in (ax1, ax2):
            ax.plot(d.N_cdaac, d.z_km, color=COLORS[i], lw=2.6, alpha=0.35)
            ax.plot(d.N_ours, d.z_km, color=COLORS[i], ls=STYLES[i], lw=0.9, label=_label(row))
    ax1.set_xscale("log"); ax1.set_ylim(0, 60)
    ax1.set_xlabel(r"refractivity $N$ (N-units)"); ax1.set_ylabel(r"altitude above MSL $z$ (km)")
    ax1.set_title("(a) full profile, logarithmic $N$", fontsize=9)
    ax2.set_ylim(0, 20); ax2.set_xlim(0, None)
    ax2.set_xlabel(r"refractivity $N$ (N-units)")
    ax2.set_title("(b) lowest 20 km, linear $N$", fontsize=9)
    ax2.plot([], [], color=MUTED, lw=2.6, alpha=0.35, label=r"$N_{\mathrm{CDAAC}}$ (Ref), wide pale")
    ax2.plot([], [], color=MUTED, lw=0.9, label=r"$N_{\mathrm{ours}}$, thin")
    ax2.legend(loc="upper right", fontsize=7)
    fig.suptitle(r"Abel inversion of Bend_ang (truncated at 80 km) vs CDAAC refractivity", fontsize=10)
    fig.tight_layout()
    return save(fig, "fig07_retrieval_vs_cdaac")


def fig08(sel) -> list[Path]:
    import pandas as pd
    D = _comparisons(sel)
    env = pd.read_csv(RES / "cdaac_envelope.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 5.4), sharey=True)
    for i, (_, row) in enumerate(sel.iterrows()):
        st = row["fileStamp"]
        d = D[st]
        d = d[d.case == "a"]
        ax1.plot(d.dN, d.z_km, color=COLORS[i], ls=STYLES[i], lw=0.8, label=_label(row))
        ax2.plot(np.abs(d.eps), d.z_km, color=COLORS[i], ls=STYLES[i], lw=0.8)
        ax2.plot(env[f"E50_{st}"], env.z_km, color=COLORS[i], lw=2.2, alpha=0.3)
    ax1.set_xscale("symlog", linthresh=1e-3, linscale=0.6)
    ax1.set_xlim(-0.6, 0.6)
    ax1.set_xlabel(r"$\Delta N = N_{\mathrm{ours}} - N_{\mathrm{CDAAC}}$ (N-units)")
    ax1.set_ylabel(r"altitude above MSL $z$ (km)")
    ax1.set_title("(a) absolute difference (symlog, linear within $\\pm10^{-3}$)", fontsize=9)
    ax2.set_xscale("log"); ax2.set_xlim(1e-8, 1)
    ax2.set_xlabel(r"$|\epsilon| = |\Delta N| / N_{\mathrm{CDAAC}}$")
    ax2.set_title(r"(b) relative difference; pale: envelope $E_p(z)$", fontsize=9)
    ax2.axvline(1.3e-6, color=MUTED, lw=0.6, ls=":")
    ax2.text(1.5e-6, 47, "numerical\nfloor", fontsize=7, color=MUTED, va="top")
    for ax in (ax1, ax2):
        ax.axhline(Z_STAR, color=INK, lw=0.7, ls="--")
    ax1.text(0.98, Z_STAR + 0.6, "$z^{*}$ = 20 km\n(pre-registered)", fontsize=7.5, color=INK, ha="right",
             va="bottom", transform=ax1.get_yaxis_transform())
    ax1.set_ylim(0, 60)
    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save(fig, "fig08_error_vs_altitude")


def quantization_budget_mm(impact_height_km, msl_alt_km, ref_n) -> np.ndarray:
    """Float32 rounding budget (mm) of the height-conversion residual dz_geom at one row.

    Our z is computed (float64) from the stored float32 ``Impact_height`` and ``Ref``; it is compared
    with the stored float32 ``MSL_alt``. Rounding to the nearest float32 is at most half a spacing (ulp), so
    |dz_geom| <= 1/2 ulp(h) + 1/2 ulp(MSL_alt) + 1/2 ulp(Ref) * 1e-6 * (R + z),
    the last term because dz = -(R+z) * d(ln n) and d(ln n) = 1e-6 dN. R + z is taken as 6371 km + z: the
    term is <= 0.15 mm, so the choice of R does not matter at the precision of this budget.
    """
    u = lambda x: np.spacing(np.abs(np.asarray(x, dtype=np.float32))).astype(float)  # noqa: E731
    z = np.asarray(msl_alt_km, dtype=float)
    return 0.5e6 * u(impact_height_km) + 0.5e6 * u(msl_alt_km) + 0.5 * u(ref_n) * 1e-6 * (6371.0 + z) * 1e6


def fig10(sel) -> list[Path]:
    import pandas as pd
    D = _comparisons(sel)
    bins = np.arange(0.0, 61.0, 1.0)
    rows = []
    fig, ax = plt.subplots(figsize=(5.0, 5.4))
    bud_max = np.full(len(bins) - 1, np.nan)
    for i, (_, row) in enumerate(sel.iterrows()):
        d = D[row["fileStamp"]]
        d = d[(d.case == "a") & np.isfinite(d.dz_geom_m)]
        res = np.abs(d.dz_geom_m.values) * 1e3
        bud = quantization_budget_mm(d.impact_height_km.values, d.z_km.values, d.N_cdaac.values)
        ratio = res / bud
        rows.append({"fileStamp": row["fileStamp"], "n_rows": len(d), "max_abs_dz_geom_mm": res.max(),
                     "max_ratio_to_budget": ratio.max(), "z_km_at_max_ratio": d.z_km.values[np.argmax(ratio)],
                     "n_rows_ratio_gt_1": int((ratio > 1).sum())})
        k = np.clip(np.digitize(d.z_km.values, bins) - 1, 0, len(bins) - 2)  # z = 60.0 exactly -> last bin
        zc, mx = [], []
        for j in range(len(bins) - 1):
            m = k == j
            if m.any():
                zc.append(0.5 * (bins[j] + bins[j + 1])); mx.append(res[m].max())
                bud_max[j] = np.nanmax([bud_max[j], bud[m].max()])
        ax.plot(mx, zc, color=COLORS[i], ls=STYLES[i], lw=1.0, marker="o", ms=2.2, label=_label(row))
    # shade each full 1 km bin (edges, step='post'), not only between bin centres
    ax.fill_betweenx(bins, 0, np.append(bud_max, bud_max[-1]), step="post", color="#e8e8e8", lw=0,
                     label="float32 rounding budget of the\nstored inputs (max per bin)")
    ax.set_xlim(0, None); ax.set_ylim(0, 60)
    ax.set_xlabel(r"max $|\delta z_{\mathrm{row}} + (R+h)\,\delta\ln n|$ per 1 km bin (mm)")
    ax.set_ylabel(r"altitude above MSL $z$ (km)")
    ax.set_title("Height-conversion formula applied to CDAAC's stored\n"
                 r"Impact_height and Ref vs MSL_alt ($\delta\ln n$ part removed)", fontsize=9)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    tab = pd.DataFrame(rows)
    out = RES / "height_residual_budget.csv"
    tab.to_csv(out, index=False, float_format="%.6g")
    print(tab.to_string(index=False))
    print("wrote", out)
    return save(fig, "fig10_height_conversion_residual")


def fig09(sel) -> list[Path]:
    import pandas as pd
    D = _comparisons(sel)
    env = pd.read_csv(RES / "cdaac_envelope.csv")
    fig, axes = plt.subplots(1, len(sel), figsize=(11.0, 4.8), sharey=True, sharex=True)
    names = {"a": "(a) truncation at 80 km", "b1": "(b1) obs. to 60 km + exp. fit", "b2": "(b2) obs. to 80 km + exp. fit"}
    for ax, (_, row) in zip(axes, sel.iterrows()):
        d = D[row["fileStamp"]]
        for j, c in enumerate(("a", "b1", "b2")):
            e = d[d.case == c]
            ax.plot(np.abs(e.eps), e.z_km, color=[INK, COLORS[1], COLORS[0]][j], ls=STYLES[j], lw=0.8, label=names[c])
        ax.plot(env[f"E50_{row['fileStamp']}"], env.z_km, color=MUTED, lw=2.2, alpha=0.3, label=r"envelope $E_p$ (built for case a)")
        ax.axhline(Z_STAR, color=INK, lw=0.7, ls="--")
        ax.set_xscale("log"); ax.set_xlim(1e-8, 1)
        ax.set_title(_label(row), fontsize=7.5)
        ax.set_xlabel(r"$|\epsilon|$")
    axes[0].set_ylabel(r"altitude above MSL $z$ (km)"); axes[0].set_ylim(0, 60)
    h, lab = axes[-1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Upper-boundary sensitivity: exponential fitted to each profile's own Bend_ang over 40–60 km "
                 "(nothing fitted to Ref)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, "fig09_upper_boundary_sensitivity")


def main(rawdir: str) -> None:
    setup_style()
    if rawdir == "cosmic":
        sel = load_inventory().sort_values("lat")
        for f in (fig07, fig08, fig09, fig10):
            for p in f(sel):
                print("wrote", p)
        return
    if rawdir == "synthetic":
        for f in (fig04, fig05, fig06):
            for p in f():
                print("wrote", p)
        return
    rawdir = Path(rawdir)
    sel = load_inventory().sort_values("lat")
    for f in (fig01, fig02, fig03):
        for p in f(rawdir, sel):
            print("wrote", p)


if __name__ == "__main__":
    main(sys.argv[1])
