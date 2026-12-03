"""Part 3: model selection by spatial-block CV on the training day only; freeze the configuration.

Every choice that the July evaluation uses is made here, from the training day, and written to
results/p3_frozen_config.json (committed before src/p3_july.py may run):
  - hyperparameters of ridge, HistGB, MLP per feature set and index: argmin of the pooled CV RMS over 1-10 km;
  - the pre-registered "ML adds nothing" test: per band (1-2, 2-5 km), the best non-ML model and the best ML
    model by CV RMS; the pair is frozen and the same pair is tested on July.
July is never read here.

Usage (from part3/): ../.venv/bin/python -I src/p3_cv.py > results/p3_cv_stdout.txt
Outputs: results/p3_cv_selection.csv, results/p3_cv_metrics.csv, results/p3_cv_criterion.csv,
         results/p3_physcorr_check.csv, results/p3_physcorr_failures.csv, results/p3_frozen_config.json
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402
import p3_models as Mo  # noqa: E402

ML_FAMILIES = ("histgb", "mlp")
CORE_SETS = {"ridge": ("A", "B_own", "AB10_own"), "histgb": ("A", "B_own", "AB_own"), "mlp": ("A", "B_own", "AB_own")}
ABL_VARIANTS = ("oth", "smo", "shuf", "h7")
CRIT_BANDS = ("1-2", "2-5")


def specs(k):
    out = [{"name": "none", "family": "none"}, {"name": "const", "family": "const"},
           {"name": "height", "family": "height"}]
    for fam, sets in CORE_SETS.items():
        allsets = list(sets)
        if k == "at":                                           # ablations on the primary index only
            allsets += [f"{p}_{v}" for v in ABL_VARIANTS for p in ("B", "AB10" if fam == "ridge" else "AB")]
        for fs in allsets:
            out.append({"name": f"{fam}:{fs}", "family": fam, "fset": fs})
    for v in Mo.PHYS_VARIANTS:
        out.append({"name": f"phys:{v}", "family": "phys", "variant": v})
    return out


def select(df, spec, k, sel_rows):
    """Hyperparameters by CV RMS (1-10 km); returns (spec with hp, CV corrected error)."""
    fam = spec["family"]
    if fam not in Mo.GRIDS:
        e = Mo.corrected_error(df, spec, Mo.cv_predict(df, spec, k), k)
        return dict(spec), e
    best = None
    for hp in Mo.GRIDS[fam]:
        s = {**spec, "hp": hp}
        e = Mo.corrected_error(df, s, Mo.cv_predict(df, s, k), k)
        r = Mo.rms_1_10(df, e, k)
        sel_rows.append({"model": spec["name"], "idx": k, **{f"hp_{a}": b for a, b in hp.items()}, "cv_rms_1_10": r})
        if best is None or r < best[0]:
            best = (r, s, e)
    return best[1], best[2]


def physcheck():
    tags = ("00-13", "13-26", "26-38")
    ch = pd.concat([pd.read_csv(K.CHUNKS / f"phys_train_{t}_checks.csv.gz", keep_default_na=False) for t in tags])
    b = ch[ch.band != "n_no_correction"].copy()
    for c in ("rms_dalpha_2d", "rms_dalpha_lin_minus_2d", "corr"):
        b[c] = b[c].astype(float)
    b["rel_err"] = b.rms_dalpha_lin_minus_2d / b.rms_dalpha_2d
    t = b.groupby(["pairing", "band"]).agg(n_cases=("case_id", "nunique"), median_rms_dalpha_2d=("rms_dalpha_2d", "median"),
                                           median_rel_err=("rel_err", "median"), p90_rel_err=("rel_err", lambda x: x.quantile(0.9)),
                                           median_corr=("corr", "median")).reset_index()
    order = {f"{lo:g}-{hi:g}": i for i, (lo, hi) in enumerate(K.BANDS)}
    return t.sort_values(["pairing", "band"], key=lambda s: s.map(order) if s.name == "band" else s)


def failures(day):
    tags = ("00-13", "13-26", "26-38")
    ch = pd.concat([pd.read_csv(K.CHUNKS / f"phys_{day}_{t}_checks.csv.gz", keep_default_na=False) for t in tags])
    f = ch[ch.band == "n_no_correction"]
    rows = []
    for v in Mo.PHYS_VARIANTS:
        for k in K.INDEX:
            col = f[f"fail_{v}_{k}"].astype(str)
            rows.append({"day": day, "variant": v, "index": k, "n_cases": len(f), "n_failed": int((col != "").sum()),
                         "n_rays_without_correction": int(f[f"{v}_{k}"].astype(float).sum())})
    return pd.DataFrame(rows)


def input_hashes():
    """Every file the July evaluation reads, except the frozen config itself and the CV outputs (hashed after they
    are written, in main)."""
    files = [K.PROC / f"p3_{d}_{kind}.csv.gz" for d in ("train", "test") for kind in ("profiles", "rays")]
    files += sorted(K.CHUNKS.glob("phys_*.csv.gz")) + [K.RES / "p3_independence.json", K.RES / "p3_folds.csv"]
    return {str(p.relative_to(K.PART3)): K.sha256_file(p) for p in files}


def main():
    T0 = time.perf_counter()
    df, _ = Mo.load("train")
    print(f"train: {df.case_id.nunique()} cases, {df.ref_point.nunique()} reference points, {len(df)} rows; "
          f"fit rows (1-10 km every 0.25 km): {len(Mo.fit_rows(df))}")
    sel_rows, met, frozen = [], [], {"models": {}, "criterion": {}}
    errs_all = {}
    for k in K.INDEX:
        errs = {}
        for sp in specs(k):
            s, e = select(df, sp, k, sel_rows)
            errs[sp["name"]] = e
            frozen["models"][f"{sp['name']}|{k}"] = {kk: vv for kk, vv in s.items() if kk != "name"} | {"index": k}
            print(f"{k} {sp['name']:<16} CV RMS 1-10 km {100 * Mo.rms_1_10(df, e, k):.4f} %"
                  + (f"  hp {s['hp']}" if "hp" in s else ""), flush=True)
        met.append(Mo.metrics(df, errs, k))
        errs_all[k] = errs
    met = pd.concat(met, ignore_index=True)
    floor = {k: Mo.floor_rms(df, k) for k in K.INDEX}
    met["floor_median_rms"] = [floor[r.idx].get(r.band, np.nan) for r in met.itertuples()]

    # criterion: frozen pair per band (primary index a_t)
    crit = []
    for b in CRIT_BANDS:
        mb = met[(met.idx == "at") & (met.band == b)].set_index("model")
        core_non = ["const", "height"] + [f"ridge:{s}" for s in CORE_SETS["ridge"]] + ["phys:own"]
        core_ml = [f"{f}:{s}" for f in ML_FAMILIES for s in CORE_SETS[f]]
        bn, bm = mb.loc[core_non, "rms"].idxmin(), mb.loc[core_ml, "rms"].idxmin()
        g, lo, hi = Mo.paired_gain(df, errs_all["at"][bn], errs_all["at"][bm], b)
        _, blo, bhi = Mo.paired_gain(df, errs_all["at"][bn], errs_all["at"][bm], b, cluster="block")
        fl = floor["at"][b]
        crit.append({"set": "CV", "band": b, "best_non_ml": bn, "best_ml": bm, "gain_ml_over_non_ml": g,
                     "gain_lo": lo, "gain_hi": hi, "gain_lo_block": blo, "gain_hi_block": bhi,
                     "floor_median_rms": fl, "pass": bool(lo > 0 and g > fl)})
        frozen["criterion"][b] = {"best_non_ml": bn, "best_ml": bm}
    crit = pd.DataFrame(crit)
    frozen.update({"index_primary": "at", "fit_range_km": [Mo.FIT_LO, Mo.FIT_HI], "thin_km": Mo.THIN_KM,
                   "seed_bootstrap": Mo.SEED, "n_boot": Mo.N_BOOT, "seed_shuffle": Mo.SHUFFLE_SEED,
                   "criterion_rule": "ML adds something only if, in 1-2 or 2-5 km, the paired RMS gain of the frozen "
                                     "best ML over the frozen best non-ML has a 95% cluster-bootstrap lower bound > 0 "
                                     "in CV AND in July, and the gain exceeds the median per-case floor RMS",
                   "train_profiles_sha256": K.sha256_file(K.PROC / "p3_train_profiles.csv.gz"),
                   "input_sha256": input_hashes(),
                   "code_sha256": {p.name: K.sha256_file(p) for p in sorted((K.PART3 / "src").glob("p3_*.py"))},
                   "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                "pandas": pd.__version__, "sklearn": sklearn.__version__}})
    pd.DataFrame(sel_rows).to_csv(K.RES / "p3_cv_selection.csv", index=False, float_format="%.6e")
    met.to_csv(K.RES / "p3_cv_metrics.csv", index=False, float_format="%.6e")
    crit.to_csv(K.RES / "p3_cv_criterion.csv", index=False, float_format="%.6e")
    pc = physcheck()
    pc.to_csv(K.RES / "p3_physcorr_check.csv", index=False, float_format="%.4e")
    fails = failures("train")
    fails.to_csv(K.RES / "p3_physcorr_failures.csv", index=False)
    for p in ("p3_cv_metrics.csv", "p3_cv_criterion.csv"):
        frozen["input_sha256"][f"results/{p}"] = K.sha256_file(K.RES / p)
    Mo.write_json(Mo.FROZEN, frozen)
    pd.set_option("display.width", 200)
    print("\nphysical correction: d alpha_lin vs 2D (training day, own background)\n" + pc.to_string(index=False))
    print("\nfailed corrected retrievals (training day)\n" + fails.to_string(index=False))
    show = met[(met.idx == "at") & met.band.isin(["1-2", "2-5", "5-10"])]
    print("\nCV metrics, a_t (eps in %)\n" + show.assign(
        **{c: 100 * show[c] for c in ("bias", "rms", "mae", "rms_lo", "rms_hi", "gain", "gain_lo", "gain_hi",
                                       "floor_median_rms")}).round(4).drop(columns=["idx", "n_ref_points"]).to_string(index=False))
    print("\ncriterion (CV)\n" + crit.to_string(index=False))
    print(f"\nfrozen config: {Mo.FROZEN.name} sha256 {K.sha256_file(Mo.FROZEN)}; wall {time.perf_counter() - T0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
