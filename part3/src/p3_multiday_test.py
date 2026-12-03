"""Part 3: the ONE evaluation on the 4 held-out days of 2022, with the frozen configuration.

Guards (refuses to run otherwise):
  1. results/p3_multiday_frozen_config.json and every src/p3_*.py are committed and unmodified;
  2. code and input SHA-256 equal the frozen ones (training pool, test files, July files, CV results);
  3. results/p3_multiday_test_metrics.csv does not exist and has never been committed (one evaluation only).
Each frozen model is refitted on the whole training pool (17 days; fixed seeds, no early stopping), applied to the
test days and, as a secondary already-seen test, to July 2024-07-01 00 UTC, and scored with (day, block) clusters.

Usage (from part3/): ../.venv/bin/python -I src/p3_multiday_test.py > results/p3_multiday_test_stdout.txt
Outputs: results/p3_multiday_test_{metrics,criterion,secondary}.csv, results/p3_multiday_july_metrics.csv,
         results/p3_multiday_summary.json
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
import p3_multiday_cv as CV  # noqa: E402
import p3_multiday_models as MD  # noqa: E402
import p3_models as Mo  # noqa: E402

OUT = K.RES / "p3_multiday_test_metrics.csv"


def guard():
    if OUT.exists():
        raise SystemExit("REFUSED: the test days have already been evaluated (results/p3_multiday_test_metrics.csv exists)")
    hist = subprocess.run(["git", "log", "--all", "--oneline", "--", "results/p3_multiday_test_metrics.csv"], cwd=K.PART3,
                          capture_output=True, text=True, check=True).stdout
    if hist.strip():
        raise SystemExit("REFUSED: test results are in git history")
    if not MD.FROZEN.exists():
        raise SystemExit("REFUSED: no frozen configuration")
    st = subprocess.run(["git", "status", "--porcelain", "--", str(MD.FROZEN.relative_to(K.PART3)), "src"],
                        cwd=K.PART3, capture_output=True, text=True, check=True).stdout
    if st.strip():
        raise SystemExit(f"REFUSED: frozen config or code not committed / modified:\n{st}")
    fz = json.loads(MD.FROZEN.read_text())
    for p in sorted((K.PART3 / "src").glob("p3_*.py")):
        if fz["code_sha256"].get(p.name) != K.sha256_file(p):
            raise SystemExit(f"REFUSED: src/{p.name} differs from the frozen hash")
    for rel, h in fz["input_sha256"].items():
        if K.sha256_file(K.PART3 / rel) != h:
            raise SystemExit(f"REFUSED: {rel} differs from the frozen hash")
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(MD.FROZEN.relative_to(K.PART3))],
                            cwd=K.PART3, capture_output=True, text=True, check=True).stdout.strip()
    return fz, commit


def evaluate(fz, tr, sets):
    errs = {n: {} for n in sets}
    for name, spec in fz["models"].items():
        model = MD.fit(spec, tr) if spec["family"] not in ("none", "phys") else None
        for n, d in sets.items():
            pred = MD.predict(spec, model, d) if model is not None else np.zeros(len(d))
            errs[n][name] = MD.corrected_error(d, spec, pred)
    return errs


def main():
    fz, commit = guard()
    T0 = time.perf_counter()
    tr, te, ju = MD.pool("train"), MD.pool("test"), MD.pool("july")
    print(f"frozen config commit {commit}; train {tr.day.nunique()} days / {tr.case_id.nunique()} cases; test "
          f"{te.day.nunique()} days / {te.case_id.nunique()} cases / {te.cluster.nunique()} (day, block) clusters; "
          f"July (secondary, already seen) {ju.case_id.nunique()} cases")
    errs = evaluate(fz, tr, {"test": te, "july": ju})
    out = {}
    for n, d in (("test", te), ("july", ju)):
        met = MD.metrics(d, errs[n])
        fl = Mo.floor_rms(d)
        met["floor_median_rms"] = [fl.get(b, np.nan) for b in met.band]
        out[n] = (met, fl)
    met, floor = out["test"]
    cv = pd.read_csv(K.RES / "p3_multiday_cv_criterion.csv")
    crit = []
    for b, pair in fz["criterion"].items():
        e0, e1 = errs["test"][pair["best_non_ml"]], errs["test"][pair["best_ml"]]
        g, lo, hi = MD.gain(te, e0, e1, b)
        _, dlo, dhi = MD.gain(te, e0, e1, b, cluster="day")
        c = cv[cv.band == b].iloc[0]
        crit.append({"set": "test2022", "band": b, **pair, "gain_ml_over_non_ml": g, "gain_lo": lo, "gain_hi": hi,
                     "gain_lo_day": dlo, "gain_hi_day": dhi, "floor_median_rms": floor[b],
                     "pass_test": bool(lo > 0 and g > floor[b]), "pass_cv": bool(c["pass"])})
    crit = pd.DataFrame(crit)
    crit["ml_adds_something"] = crit.pass_test & crit.pass_cv
    sec = []
    for n, d in (("test2022", te), ("july", ju)):
        for ref, new in CV.SECONDARY:
            for b in ("1-2", "2-5", "5-10"):
                g, lo, hi = MD.gain(d, errs["test" if n == "test2022" else "july"][ref],
                                    errs["test" if n == "test2022" else "july"][new], b)
                sec.append({"set": n, "band": b, "reference": ref, "model": new, "gain": g, "gain_lo": lo,
                            "gain_hi": hi})
    sec = pd.DataFrame(sec)
    met.to_csv(OUT, index=False, float_format="%.6e")
    out["july"][0].to_csv(K.RES / "p3_multiday_july_metrics.csv", index=False, float_format="%.6e")
    crit.to_csv(K.RES / "p3_multiday_test_criterion.csv", index=False, float_format="%.6e")
    sec.to_csv(K.RES / "p3_multiday_test_secondary.csv", index=False, float_format="%.6e")
    te_cases = pd.concat([pd.read_csv(MD.MD_PROC / f"{d.replace('-', '')}_cases.csv.gz") for d in
                          sorted(te.day.unique())], ignore_index=True)
    summ = {"frozen_config_commit": commit, "index": "a_t", "units": "eps as a fraction",
            "n_days": {"train": int(tr.day.nunique()), "test": int(te.day.nunique())},
            "n_cases": {"train": int(tr.case_id.nunique()), "test": int(te.case_id.nunique()),
                        "july": int(ju.case_id.nunique())},
            "test_planes_excluded": int((~te_cases.meta_include).sum()),
            "test_phys_failed_at": int((te_cases.phys_fail_own_at.fillna("") != "").sum()),
            "n_eff_days_x_footprints": {"train": int(tr.day.nunique()) * 8, "test": int(te.day.nunique()) * 8},
            "n_eff_by_test_day": MD.n_eff_by_day(te),
            "ml_adds_something": bool(crit.ml_adds_something.any()), "criterion": crit.to_dict(orient="records")}
    Mo.write_json(K.RES / "p3_multiday_summary.json", summ)
    pd.set_option("display.width", 220)
    pc = ("bias", "rms", "mae", "rms_lo", "rms_hi", "gain", "gain_lo", "gain_hi", "floor_median_rms")
    for n in ("test", "july"):
        show = out[n][0][out[n][0].band.isin(["1-2", "2-5", "5-10"])]
        print(f"\n{n} metrics, a_t (eps in %)\n" + show.assign(**{c: 100 * show[c] for c in pc}).round(4)
              .drop(columns=["idx", "n_ref_points"]).to_string(index=False))
    print("\ncriterion\n" + crit.to_string(index=False))
    print("\nSecondary: hybrid vs physical\n" + sec.to_string(index=False))
    print("\n" + json.dumps({k: v for k, v in summ.items() if k != "criterion"}, indent=1))
    print(f"\nwall {time.perf_counter() - T0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
