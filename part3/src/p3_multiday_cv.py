"""Part 3: model selection by block x day CV on the 17 training days; freeze the configuration.

Every choice the test evaluation uses is made here and written to results/p3_multiday_frozen_config.json, which is
committed before src/p3_multiday_test.py may run: hyperparameters (argmin of the pooled CV RMS over 1-10 km, a_t), and per
band (1-2, 2-5 km) the best non-ML and best ML model by CV RMS. The test days and July are never
read here (their file hashes are frozen, not their contents).

Parallel: (model, hyperparameter) tasks on 4 spawned workers, one thread each.
Usage (from part3/): ../.venv/bin/python -I src/p3_multiday_cv.py > results/p3_multiday_cv_stdout.txt
Outputs: results/p3_multiday_cv_{selection,metrics,criterion,secondary}.csv, results/p3_multiday_independence.json,
         results/p3_multiday_frozen_config.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402
import p3_multiday_models as MD  # noqa: E402
import p3_models as Mo  # noqa: E402

POOL_PKL = MD.MD_PROC / "cv_train_pool.pkl"
CRIT_BANDS = ("1-2", "2-5")
SECONDARY = [("phys:own", "hybrid_ridge:B_own"), ("phys:own", "hybrid_histgb:B_own")]
_W = {}


def _init():
    _W["df"] = pd.read_pickle(POOL_PKL)
    _W["folds"] = MD.block_day_folds(_W["df"])
    _W["fr"] = Mo.in_fit_range(_W["df"])


def _task(spec):
    df, fr = _W["df"], _W["fr"]
    pred = MD.cv_pred(df, spec, _W["folds"])
    e = MD.corrected_error(df, spec, pred)
    return spec, Mo.rms_1_10(df, e), pred[fr]


def main():
    T0 = time.perf_counter()
    df = MD.pool("train")
    folds = MD.block_day_folds(df)
    print(f"train pool: {df.day.nunique()} days, {df.case_id.nunique()} cases, {df.ref_point.nunique()} reference "
          f"points, {len(df)} rows; fit rows {len(Mo.fit_rows(df))}; folds {len(folds)} (5 blocks x 5 day-groups)")
    print("day-groups:", json.dumps(MD.day_groups()))
    vs = [int(v.sum()) for _, v in folds.values()]
    ts = [int(t.sum()) for t, _ in folds.values()]
    print(f"fold sizes (rows): validation {min(vs)}-{max(vs)}, training {min(ts)}-{max(ts)}", flush=True)
    df.to_pickle(POOL_PKL)
    fr = Mo.in_fit_range(df)

    tasks = []
    for sp in MD.specs():
        if sp["family"] in Mo.GRIDS:
            tasks += [{**sp, "hp": hp} for hp in Mo.GRIDS[sp["family"]]]
        else:
            tasks.append(dict(sp))
    print(f"{len(tasks)} (model, hyperparameter) tasks on 4 workers", flush=True)
    with mp.get_context("spawn").Pool(4, initializer=_init) as pool:
        out = list(pool.imap_unordered(_task, tasks))
    sel_rows, best = [], {}
    for spec, r, p in out:
        sel_rows.append({"model": spec["name"], **{f"hp_{a}": b for a, b in spec.get("hp", {}).items()},
                         "cv_rms_1_10": r})
        if spec["name"] not in best or r < best[spec["name"]][0]:
            best[spec["name"]] = (r, spec, p)
    errs, frozen_models = {}, {}
    for sp in MD.specs():
        r, spec, p = best[sp["name"]]
        pred = np.zeros(len(df))
        pred[fr] = p
        errs[sp["name"]] = MD.corrected_error(df, spec, pred)
        frozen_models[sp["name"]] = {k: v for k, v in spec.items() if k != "name"}
        print(f"{sp['name']:<22} CV RMS 1-10 km {100 * r:.4f} %" + (f"  hp {spec['hp']}" if "hp" in spec else ""))
    met = MD.metrics(df, errs)
    floor = Mo.floor_rms(df)
    met["floor_median_rms"] = [floor.get(b, np.nan) for b in met.band]

    crit, frozen_crit = [], {}
    for b in CRIT_BANDS:
        mb = met[met.band == b].set_index("model")
        bn, bm = mb.loc[MD.NON_ML, "rms"].idxmin(), mb.loc[MD.ML, "rms"].idxmin()
        g, lo, hi = MD.gain(df, errs[bn], errs[bm], b)
        _, dlo, dhi = MD.gain(df, errs[bn], errs[bm], b, cluster="day")
        crit.append({"set": "CV", "band": b, "best_non_ml": bn, "best_ml": bm, "gain_ml_over_non_ml": g,
                     "gain_lo": lo, "gain_hi": hi, "gain_lo_day": dlo, "gain_hi_day": dhi,
                     "floor_median_rms": floor[b], "pass": bool(lo > 0 and g > floor[b])})
        frozen_crit[b] = {"best_non_ml": bn, "best_ml": bm}
    crit = pd.DataFrame(crit)
    picks = {}                    # slide fig10 bars, frozen here: best pure ML and best hybrid by CV RMS per band
    for b in ("1-2", "2-5", "5-10"):
        mb = met[met.band == b].set_index("model")
        picks[b] = {"learned": mb.loc[[m for m in MD.ML if not m.startswith("hybrid")], "rms"].idxmin(),
                    "hybrid": mb.loc[["hybrid_ridge:B_own", "hybrid_histgb:B_own"], "rms"].idxmin()}
    sec = []
    for ref, new in SECONDARY:
        for b in ("1-2", "2-5", "5-10"):
            g, lo, hi = MD.gain(df, errs[ref], errs[new], b)
            sec.append({"set": "CV", "band": b, "reference": ref, "model": new, "gain": g, "gain_lo": lo,
                        "gain_hi": hi})
    sec = pd.DataFrame(sec)
    indep = {"n_days": int(df.day.nunique()), "n_independent_footprints_per_field": 8,
             "n_eff_days_x_footprints": int(df.day.nunique()) * 8, "n_eff_by_day": MD.n_eff_by_day(df),
             "n_cases": int(df.case_id.nunique()), "n_clusters_day_block": int(df.cluster.nunique())}
    indep["n_eff_corr_sum"] = float(sum(v["n_eff"] for v in indep["n_eff_by_day"].values()))
    for name, d in (("selection", pd.DataFrame(sel_rows).sort_values(["model", "cv_rms_1_10"])), ("metrics", met),
                    ("criterion", crit), ("secondary", sec)):
        d.to_csv(K.RES / f"p3_multiday_cv_{name}.csv", index=False, float_format="%.6e")
    Mo.write_json(K.RES / "p3_multiday_independence.json", indep)
    import sklearn
    frozen = {"models": frozen_models, "criterion": frozen_crit, "figure_picks": picks, "index": "at",
              "day_groups": MD.day_groups(),
              "fit_range_km": [Mo.FIT_LO, Mo.FIT_HI], "thin_km": Mo.THIN_KM, "seed_bootstrap": Mo.SEED,
              "n_boot": Mo.N_BOOT, "clusters": "day|block",
              "criterion_rule": "ML adds something only if, in 1-2 or 2-5 km, the paired RMS gain of the frozen best ML "
                                "over the frozen best non-ML has a 95% (day, block) cluster-bootstrap lower bound > 0 in "
                                "CV AND on the 2022 test days, and the gain exceeds the median per-case floor RMS "
                                "",
              "input_sha256": {str(p.relative_to(K.PART3)): K.sha256_file(p)
                               for kind in ("train", "test", "july") for p in MD.input_files(kind)},
              "code_sha256": {p.name: K.sha256_file(p) for p in sorted((K.PART3 / "src").glob("p3_*.py"))},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                           "sklearn": sklearn.__version__}}
    for n in ("metrics", "criterion"):
        frozen["input_sha256"][f"results/p3_multiday_cv_{n}.csv"] = K.sha256_file(K.RES / f"p3_multiday_cv_{n}.csv")
    Mo.write_json(MD.FROZEN, frozen)
    POOL_PKL.unlink()
    pd.set_option("display.width", 220)
    show = met[met.band.isin(["1-2", "2-5", "5-10"])]
    pc = ("bias", "rms", "mae", "rms_lo", "rms_hi", "gain", "gain_lo", "gain_hi", "floor_median_rms")
    print("\nCV metrics, a_t (eps in %)\n" + show.assign(**{c: 100 * show[c] for c in pc}).round(4)
          .drop(columns=["idx", "n_ref_points"]).to_string(index=False))
    print("\ncriterion (CV)\n" + crit.to_string(index=False))
    print("\nSecondary: hybrid vs physical (CV)\n" + sec.to_string(index=False))
    print("\nindependence\n" + json.dumps({k: v for k, v in indep.items() if k != "n_eff_by_day"}))
    print(f"\nfrozen config {MD.FROZEN.name} sha256 {K.sha256_file(MD.FROZEN)}; wall {time.perf_counter() - T0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
