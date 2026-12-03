"""Part 3: the ONE evaluation on the July final-test day, with the frozen configuration.

Guards (refuses to run otherwise):
  1. results/p3_frozen_config.json and src/p3_*.py are committed and unmodified (git status --porcelain empty);
  2. the code hashes in the frozen config equal the current files, and the training-profile hash matches;
  3. results/p3_july_metrics.csv does not exist yet (one evaluation only).
Every frozen model is refitted on all training-day cases (deterministic: fixed seeds, no early stopping), saved to
models/ (not committed), applied to July, and scored. The criterion is evaluated for the frozen pairs.

Usage (from part3/): ../.venv/bin/python -I src/p3_july.py > results/p3_july_stdout.txt
Outputs: results/p3_july_metrics.csv, results/p3_july_criterion.csv, results/p3_physcorr_failures_july.csv,
         results/p3_summary.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402
import p3_cv as CV  # noqa: E402
import p3_models as Mo  # noqa: E402

OUT = K.RES / "p3_july_metrics.csv"
GUARDED = ("p3_common.py", "p3_models.py", "p3_physcorr.py", "p3_cv.py", "p3_july.py")


def guard():
    if OUT.exists():
        raise SystemExit("REFUSED: July has already been evaluated (results/p3_july_metrics.csv exists)")
    if not Mo.FROZEN.exists():
        raise SystemExit("REFUSED: no frozen configuration")
    paths = [str(Mo.FROZEN.relative_to(K.PART3))] + [f"src/{n}" for n in GUARDED]
    st = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=K.PART3, capture_output=True, text=True,
                        check=True).stdout
    if st.strip():
        raise SystemExit(f"REFUSED: frozen config or code not committed / modified:\n{st}")
    fz = json.loads(Mo.FROZEN.read_text())
    for n in GUARDED:
        if fz["code_sha256"].get(n) != K.sha256_file(K.PART3 / "src" / n):
            raise SystemExit(f"REFUSED: src/{n} differs from the frozen hash")
    if fz["train_profiles_sha256"] != K.sha256_file(K.PROC / "p3_train_profiles.csv.gz"):
        raise SystemExit("REFUSED: training profiles differ from the frozen hash")
    for rel, h in fz["input_sha256"].items():
        if K.sha256_file(K.PART3 / rel) != h:
            raise SystemExit(f"REFUSED: input {rel} differs from the frozen hash")
    done = subprocess.run(["git", "log", "--format=%H", "--", str(OUT.relative_to(K.PART3))], cwd=K.PART3,
                          capture_output=True, text=True, check=True).stdout.strip()
    if done:
        raise SystemExit("REFUSED: July results already committed (one evaluation only)")
    commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(Mo.FROZEN.relative_to(K.PART3))],
                            cwd=K.PART3, capture_output=True, text=True, check=True).stdout.strip()
    return fz, commit


def main():
    fz, commit = guard()
    T0 = time.perf_counter()
    tr, _ = Mo.load("train")
    te, _ = Mo.load("test")
    print(f"frozen config commit {commit}; train {tr.case_id.nunique()} cases; July {te.case_id.nunique()} cases, "
          f"{te.ref_point.nunique()} reference points")
    import joblib
    (K.PART3 / "models").mkdir(exist_ok=True)
    errs = {k: {} for k in K.INDEX}
    for key, spec in fz["models"].items():
        name, k = key.split("|")
        pred = Mo.fit_predict(spec, tr, te, k) if spec["family"] not in ("none", "phys") else np.zeros(len(te))
        errs[k][name] = Mo.corrected_error(te, spec, pred, k)
        if spec["family"] in Mo.GRIDS:
            est = Mo.estimator(spec["family"], spec["hp"])
            ftr = Mo.fit_rows(tr, k)
            est.fit(ftr[Mo.features(spec["fset"], k)].values, ftr[f"y_eps_{k}"].values)
            joblib.dump(est, K.PART3 / "models" / f"p3_{name.replace(':', '_')}_{k}.joblib")
    met = pd.concat([Mo.metrics(te, errs[k], k) for k in K.INDEX], ignore_index=True)
    floor = {k: Mo.floor_rms(te, k) for k in K.INDEX}
    met["floor_median_rms"] = [floor[r.idx].get(r.band, np.nan) for r in met.itertuples()]
    cv = pd.read_csv(K.RES / "p3_cv_criterion.csv")
    crit = []
    for b, pair in fz["criterion"].items():
        g, lo, hi = Mo.paired_gain(te, errs["at"][pair["best_non_ml"]], errs["at"][pair["best_ml"]], b)
        _, blo, bhi = Mo.paired_gain(te, errs["at"][pair["best_non_ml"]], errs["at"][pair["best_ml"]], b,
                                     cluster="block")
        c = cv[cv.band == b].iloc[0]
        crit.append({"set": "July", "band": b, **pair, "gain_ml_over_non_ml": g, "gain_lo": lo, "gain_hi": hi,
                     "gain_lo_block": blo, "gain_hi_block": bhi,
                     "floor_median_rms": floor["at"][b], "pass_july": bool(lo > 0 and g > floor["at"][b]),
                     "pass_cv": bool(c["pass"])})
    crit = pd.DataFrame(crit)
    crit["ml_adds_something"] = crit.pass_july & crit.pass_cv
    met.to_csv(OUT, index=False, float_format="%.6e")
    crit.to_csv(K.RES / "p3_july_criterion.csv", index=False, float_format="%.6e")
    fails = CV.failures("test")
    fails.to_csv(K.RES / "p3_physcorr_failures_july.csv", index=False)

    # headline numbers (a_t), CV and July
    cvm = pd.read_csv(K.RES / "p3_cv_metrics.csv")
    head = ["none", "const", "height", "ridge:A", "ridge:AB10_own", "phys:own", "histgb:A", "histgb:AB_own",
            "mlp:A", "mlp:AB_own"]
    summ = {"frozen_config_commit": commit, "index": "a_t", "units": "eps as a fraction (multiply by 100 for %)",
            "n_cases": {"train": int(tr.case_id.nunique()), "july": int(te.case_id.nunique())},
            "n_ref_points": {"train": int(tr.ref_point.nunique()), "july": int(te.ref_point.nunique())},
            "n_eff_train": {h: json.loads((K.RES / "p3_independence.json").read_text())[h]["n_eff"]
                            for h in K.DAYS["train"]["hours"]},
            "ml_adds_something": bool(crit.ml_adds_something.any()),
            "criterion": crit.to_dict(orient="records"),
            "physcorr_failures": {"train": pd.read_csv(K.RES / "p3_physcorr_failures.csv").to_dict(orient="records"),
                                  "july": fails.to_dict(orient="records")}}
    for setname, m in (("cv", cvm), ("july", met)):
        mm = m[(m.idx == "at") & m.model.isin(head) & m.band.isin(["1-2", "2-5", "5-10"])]
        summ[setname] = {f"{r.model}|{r.band}": {"rms": r.rms, "rms_ci": [r.rms_lo, r.rms_hi], "bias": r.bias,
                                                  "gain": r.gain, "gain_ci": [r.gain_lo, r.gain_hi]}
                         for r in mm.itertuples()}
    Mo.write_json(K.RES / "p3_summary.json", summ)
    pd.set_option("display.width", 200)
    show = met[(met.idx == "at") & met.band.isin(["1-2", "2-5", "5-10"])]
    print("\nJuly metrics, a_t (eps in %)\n" + show.assign(
        **{c: 100 * show[c] for c in ("bias", "rms", "mae", "rms_lo", "rms_hi", "gain", "gain_lo", "gain_hi",
                                       "floor_median_rms")}).round(4).drop(columns=["idx", "n_ref_points"]).to_string(index=False))
    print("\ncriterion\n" + crit.to_string(index=False))
    print("\nfailed corrected retrievals (July)\n" + fails.to_string(index=False))
    print(f"\nwall {time.perf_counter() - T0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
