"""Part 3 POST HOC analysis.

Question: is the physical correction's weak 1-2 km result on the 2022 test days driven by the cases where the
corrected retrieval failed? For every frozen model, the 1-2 km RMS is computed on
  (a) all cases (as reported) and (b) only cases whose physical correction did not fail (a_t),
in CV (the frozen hyperparameters, the same 25 block x day folds, recomputed deterministically) and on the 2022 test
days (frozen models refitted on the full training pool, exactly as src/p3_multiday_test.py). Also: the share of the error
removed vs no correction, 1 - RMS(model)/RMS(none), per band on the 2022 test days (all cases).
Nothing here changes the frozen configuration or the pre-registered verdict.

Usage (from part3/): ../.venv/bin/python -I src/p3_multiday_posthoc.py > results/p3_multiday_posthoc_stdout.txt
Outputs: results/p3_multiday_posthoc_1-2km.csv, results/p3_multiday_posthoc_share_removed.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402
import p3_multiday_models as MD  # noqa: E402
import p3_multiday_test as T  # noqa: E402
import p3_models as Mo  # noqa: E402

PKL = MD.MD_PROC / "posthoc_train_pool.pkl"
_W = {}


def failed_cases():
    """Case ids whose physical correction failed (a_t): new days from the cases tables, 2024-01-01 from 's checks."""
    out = set()
    for f in sorted(MD.MD_PROC.glob("2*_cases.csv.gz")):
        c = pd.read_csv(f, keep_default_na=False)
        out |= set(c.case_id[c.phys_fail_own_at.astype(str) != ""])
    _, fails = Mo.load("train")
    out |= set(fails.index[fails["fail_own_at"].astype(str) != ""])
    return out


def _init():
    _W["df"] = pd.read_pickle(PKL)
    _W["folds"] = MD.block_day_folds(_W["df"])


def _cv(item):
    name, spec = item
    df = _W["df"]
    return name, MD.corrected_error(df, spec, MD.cv_pred(df, spec, _W["folds"]))


def rms_rows(setname, df, errs, ok):
    rows = []
    for subset, mask in (("all cases", np.ones(len(df), bool)), ("physical correction did not fail", ok)):
        d = df[mask].reset_index(drop=True)
        met = MD.metrics(d, {n: e[mask] for n, e in errs.items()})
        met = met[met.band == "1-2"]
        for r in met.itertuples():
            rows.append({"set": setname, "subset": subset, "model": r.model, "n_cases": r.n_cases,
                         "n_clusters": r.n_ref_points, "rms": r.rms, "rms_lo": r.rms_lo, "rms_hi": r.rms_hi})
    return rows


def main():
    T0 = time.perf_counter()
    fz = json.loads(MD.FROZEN.read_text())
    fails = failed_cases()
    tr, te = MD.pool("train"), MD.pool("test")
    # CV, frozen hyperparameters
    tr.to_pickle(PKL)
    with mp.get_context("spawn").Pool(4, initializer=_init) as pool:
        cv_errs = dict(pool.imap_unordered(_cv, list(fz["models"].items())))
    PKL.unlink()
    cv_frozen = pd.read_csv(K.RES / "p3_multiday_cv_metrics.csv").set_index(["model", "band"])
    for n, e in cv_errs.items():            # reproduces the frozen CV run
        r = float(np.sqrt(np.mean(e[(MD.Mo.band_of(tr.xa_z.values) == "1-2") & np.isfinite(tr.y_eps_at.values)] ** 2)))
        if not np.isclose(r, cv_frozen.loc[(n, "1-2"), "rms"], rtol=1e-5):
            raise AssertionError(f"{n}: CV 1-2 km RMS {r} differs from the frozen run")
    # test, refit on the full training pool (as p3_multiday_test.evaluate)
    te_errs = T.evaluate(fz, tr, {"test": te})["test"]
    test_frozen = pd.read_csv(K.RES / "p3_multiday_test_metrics.csv").set_index(["model", "band"])
    rows = rms_rows("CV (17 days)", tr, cv_errs, ~tr.case_id.isin(fails).values) + \
        rms_rows("test 2022 (4 days)", te, te_errs, ~te.case_id.isin(fails).values)
    out = pd.DataFrame(rows)
    chk = out[(out.set.str.startswith("test")) & (out.subset == "all cases")].set_index("model")
    for n in chk.index:
        if not np.isclose(chk.loc[n, "rms"], test_frozen.loc[(n, "1-2"), "rms"], rtol=1e-5):
            raise AssertionError(f"{n}: test 1-2 km RMS differs from the stored single evaluation")
    out.to_csv(K.RES / "p3_multiday_posthoc_1-2km.csv", index=False, float_format="%.6e")
    sh = test_frozen.reset_index()
    sh = sh[sh.band.isin(["1-2", "2-5", "5-10"])]
    none = sh[sh.model == "none"].set_index("band").rms
    sh = sh.assign(share_removed=1.0 - sh.rms / sh.band.map(none))[["model", "band", "rms", "share_removed"]]
    sh.to_csv(K.RES / "p3_multiday_posthoc_share_removed.csv", index=False, float_format="%.6e")
    pd.set_option("display.width", 200)
    piv = out.assign(rms_pct=100 * out.rms).pivot_table(index="model", columns=["set", "subset"], values="rms_pct")
    print("POST HOC. 1-2 km RMS (%), a_t; failed physical corrections: "
          f"CV {int(tr.case_id[tr.case_id.isin(fails)].nunique())} of {tr.case_id.nunique()} cases, "
          f"test {int(te.case_id[te.case_id.isin(fails)].nunique())} of {te.case_id.nunique()}")
    print(piv.round(3).to_string())
    print("\nn cases with 1-2 km rows:\n" + out.pivot_table(index="set", columns="subset", values="n_cases",
                                                              aggfunc="first").to_string())
    print("\nshare of error removed vs no correction, 2022 test (all cases)\n"
          + sh.pivot(index="model", columns="band", values="share_removed").round(3).to_string())
    print(f"\nreproduction checks passed (CV and test 1-2 km RMS equal the stored runs); wall {time.perf_counter() - T0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
