"""Part 3: merge the chunks, validate the dataset, write provenance and hashes; training-day diagnostics only.

Blind rule: for the July (test) day only integrity checks are run and reported (counts, flags, inclusion,
floor-gate pass/fail, hashes); no target statistic is computed or printed.

Usage (from part3/): ../.venv/bin/python -I src/p3_merge_validate.py > results/p3_merge_validate_stdout.txt
Outputs: data/processed/p3_{train,test}_{profiles,rays,floor}.csv.gz (not committed),
         results/p3_cases_{train,test}.csv, results/p3_dataset_validation.csv, results/p3_dataset_manifest.json,
         results/p3_floor_train.csv, results/p3_target_summary_train.csv, results/p3_independence.json
Exit 1 if any validation check fails.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402

CHUNK_TAGS = ("00-08", "08-16", "16-24", "24-32", "32-38")


def load(day, kind):
    return pd.concat([pd.read_csv(K.CHUNKS / f"{day}_{t}_{kind}.csv.gz") for t in CHUNK_TAGS], ignore_index=True)


def check(rows, name, ok, detail):
    rows.append({"check": name, "pass": bool(ok), "detail": detail})


def validate_day(day, geo, rows):
    cases = load(day, "cases")
    if "build_error" not in cases:
        cases["build_error"] = ""
    cases["build_error"] = cases["build_error"].fillna("")
    prof, rays, floor = load(day, "profiles"), load(day, "rays"), load(day, "floor")
    built = cases[cases.build_error == ""]
    pre = f"{day}:"
    check(rows, pre + "geometries", set(cases.geometry_id) == set(geo.geometry_id) and len(cases) == 2 * len(geo),
          f"{cases.geometry_id.nunique()} geometries, {len(cases)} cases")
    check(rows, pre + "case_id unique", cases.case_id.is_unique, f"{len(cases)}")
    check(rows, pre + "profile ids", set(prof.case_id) == set(built.case_id), f"{prof.case_id.nunique()} cases with rows")
    n = prof.groupby("case_id").size()
    check(rows, pre + "rows per case", (n == K.Z_OUT.size).all(), f"{K.Z_OUT.size} heights x {len(n)} cases")
    for c in ("case_id", "geometry_id", "day", "hour", "block"):
        check(rows, pre + f"no missing {c}", prof[c].notna().all(), "every row")
    check(rows, pre + "columns", list(prof.columns) == K.PROFILE_COLUMNS, f"{len(prof.columns)} columns")
    # inclusion = built and covered
    inc_cases = built.set_index("case_id").meta_include
    check(rows, pre + "include = coverage", (built.meta_include == built.coverage_ok.astype(bool)).all(),
          f"included {int(built.meta_include.sum())} of {len(cases)} cases")
    check(rows, pre + "include consistent", (prof.meta_include.values == inc_cases.loc[prof.case_id].values).all(),
          "profile rows vs cases table")
    # targets finite on [lowest retrieved height, 45 km]; NaN only below it
    ok_t, nan_below = True, 0
    for cid, d in prof.groupby("case_id"):
        c = built.set_index("case_id").loc[cid]
        for k in K.INDEX:
            zmin = c[f"z_retrieved_min_{k}_km"]
            y = d[f"y_eps_{k}"].values
            above = K.Z_OUT >= zmin
            ok_t &= bool(np.isfinite(y[above]).all() and np.isnan(y[~above]).all())
            nan_below += int((~above).sum())
    # checked against what was used (not circular): each full-field trace is rebuilt from the stored rays
    # (z_t, a_t, a_T, a_R, alpha, flags; monotonicity masks recomputed as raytrace2d does), the start rule and Part 1's
    # inversion are rerun, and the lowest retrieved height and point count must equal the stored ones (both indices).
    # The control's stored start is compared with the rule applied to the control's stored rays.
    st_ok, worst, n_chk, n_edge = True, 0.0, 0, 0
    cidx = built.set_index("case_id")
    for (cid, run), d in rays.groupby(["case_id", "run"]):
        c = cidx.loc[cid]
        fl = d["flags"].values.astype(np.int64)
        res = {"z_t": d.z_t_km.values, "a_t": d.a_t_km.values, "a_T": d.a_T_km.values, "a_R": d.a_R_km.values,
               "alpha": d.alpha_rad.values, "flags": fl, "R": float(c.R_ref_km)}
        res["a_mean"] = 0.5 * (res["a_T"] + res["a_R"])
        phys = (fl & K.RT.PHYSICAL) == 0
        for idx in K.RT.INDICES:
            res[f"mono_{idx}"] = K.RT.monotone_mask(res["z_t"], res[idx], phys)
        start = K.retrieval_start(res)
        st_ok &= bool(np.isclose(start, c.z_t_start_km if run == "full" else c.control_z_t_start_km))
        if run != "full":
            continue
        for k, idx in K.INDEX.items():
            _, _, z, _ = K.retrieve(res, idx)
            worst = max(worst, abs(z[0] - c[f"z_retrieved_min_{k}_km"]))
            dn = int(z.size - c[f"n_retrieved_{k}"])
            # CSV keeps 12 significant digits (~1e-8 km in a): a retrieved height within 1e-6 km of the 45 km cut
            # can fall on either side of it, changing the count by one
            edge = bool(np.any(np.abs(z - K.Z_OUT[-1]) < 1e-6))
            st_ok &= bool(dn == 0 or (abs(dn) == 1 and edge))
            n_edge += int(dn != 0)
            n_chk += 1
    st_ok &= bool(worst <= 1e-6)
    check(rows, pre + ": retrieval rerun from stored rays reproduces start, lowest height, point count", st_ok,
          f"{n_chk} retrievals; max |dz_min| = {worst:.1e} km; {n_edge} count differing by 1 at the 45 km cut")
    check(rows, pre + "targets finite above lowest retrieved height", ok_t, f"{nan_below} NaN target values below it")
    for k in K.INDEX:
        fk = [c for c in K.FEATURES_A if not c.endswith(tuple(f"_{j}" for j in K.INDEX if j != k))]
        fin_k = prof[np.isfinite(prof[f"y_eps_{k}"])]
        check(rows, pre + f"A features finite where target finite ({k})", np.isfinite(fin_k[fk]).all().all(),
              f"{len(fk)} columns, {len(fin_k)} rows")
    fin = prof[np.isfinite(prof.y_eps_at)]
    nb = int((~np.isfinite(fin[K.FEATURES_B])).any(axis=1).sum())
    check(rows, pre + "B features finite where target finite (except local derivs at terrain)",
          np.isfinite(fin[[c for c in K.FEATURES_B if not c.startswith(("xb_dlnNds", "xb_d2lnNds2"))]]).all().all(),
          f"{nb} rows with a NaN local derivative (terrain within 5 km of s = 0)")
    # rays: flags counted; alpha NaN exactly where flagged
    check(rows, pre + "rays: alpha NaN iff flagged", (np.isnan(rays.alpha_rad) == (rays["flags"] != 0)).all(),
          f"{int((rays["flags"] != 0).sum())} flagged of {len(rays)} rays")
    check(rows, pre + "rays per trace", (rays.groupby(["case_id", "run"]).size() == K.SE.ray_grid().size).all(),
          f"{rays.groupby(['case_id', 'run']).ngroups} traces")
    # controls and floor stored for every built control case
    ctl = built[built.control_case.astype(bool)]
    ok0, lo0 = True, []
    pc = prof[prof.case_id.isin(ctl.case_id)]
    for cid, d in pc.groupby("case_id"):
        start = ctl.set_index("case_id").loc[cid, "control_z_t_start_km"]
        for k in K.INDEX:
            f = np.isfinite(d[f"ref_eps0_{k}"].values)
            i0 = int(np.argmax(f))
            ok0 &= bool(f.any() and f[i0:].all() and K.Z_OUT[i0] <= start + 0.5)
            lo0.append(K.Z_OUT[i0])
    others = prof[~prof.case_id.isin(ctl.case_id)]
    ok0 &= bool(others[["ref_eps0_at", "ref_eps0_am"]].isna().all().all())
    check(rows, pre + "eps0 contiguous to 45 km from the control's start (control cases only)", ok0,
          f"{len(ctl)} control cases; lowest eps0 height max {max(lo0):.2f} km")
    flag_cols = [c for c in cases.columns if c.startswith("n_") and c[2:] in K.RT.FLAGS]
    summ = {"cases": len(cases), "built": len(built), "included": int(built.meta_include.sum()),
            "excluded_build_P3D10_cases": int(cases.build_error.str.startswith("non-positive").sum()),
            "excluded_retrieval_guard_P3D13_cases": int(cases.build_error.str.startswith("retrieval").sum()),
            "excluded_cases_by_block": cases[cases.build_error != ""].groupby("block").size().to_dict(),
            "cases_by_block": cases.groupby("block").size().to_dict(),
            "excluded_geometries": sorted(cases[cases.build_error != ""].geometry_id.unique().tolist()),
            "z_t_start_km_max": float(built.z_t_start_km.max()),
            "cases_with_start_above_1km": int((built.z_t_start_km > 1.0 + 1e-9).sum()),
            "excluded_coverage": int((~built.coverage_ok.astype(bool)).sum()),
            "floor_full_gate_fail_geometry_days": int((~ctl.floor_pass.astype(bool)).sum()),
            "floor_max_bound_fail_geometry_days": int((~ctl.floor_max_pass.astype(bool)).sum()),
            "flagged_rays_total": int(built.n_flagged.sum()),
            "flagged_by_type": {c[2:]: int(built[c].sum()) for c in flag_cols},
            "lowest_usable_a_t_km_max": float(built.z_lowest_usable_a_t_km.max()),
            "z_t_coverage_km_max": float(built.z_t_coverage_km.max())}
    return cases, prof, rays, floor, summ


def independence(prof, geo):
    """ n_eff per field (hour), training day: eps a_t, 1-10 km every 0.5 km, across-case demeaned profiles."""
    zsel = np.round(np.arange(1.0, 10.0 + 1e-9, 0.5), 10)
    out = {}
    d = prof[prof.meta_include & np.isin(np.round(prof.xa_z, 10), zsel)]
    for hour, dh in d.groupby("hour"):
        Y = dh.pivot(index="case_id", columns="xa_z", values="y_eps_at")
        Y = Y.loc[:, Y.notna().all(axis=0)]
        X = Y.values - Y.values.mean(0, keepdims=True)
        rho = np.corrcoef(X)
        n = X.shape[0]
        out[hour] = {"n_cases": n, "n_heights": int(X.shape[1]), "n_eff": float(n * n / np.clip(rho, 0, None).sum()),
                     "mean_offdiag_rho": float((rho.sum() - n) / (n * (n - 1)))}
    # hour-to-hour redundancy of the same geometry
    piv = d.pivot_table(index=["geometry_id", "xa_z"], columns="hour", values="y_eps_at").dropna()
    r = [np.corrcoef(g.iloc[:, 0], g.iloc[:, 1])[0, 1] for _, g in piv.groupby(level=0)]
    out["hour_to_hour_rho_median"] = float(np.median(r))
    return out


def target_summary(prof):
    """Training day only: across-case distribution of per-case band bias and RMS of eps (both indices)."""
    rows = []
    d = prof[prof.meta_include]
    for k in K.INDEX:
        per = []
        for cid, g in d.groupby("case_id"):
            for b in K.SE.band_metrics(g.xa_z.values, g[f"y_eps_{k}"].values):
                per.append({"case_id": cid, **b})
        per = pd.DataFrame(per)
        for band, g in per.groupby("band_km", sort=False):
            rows.append({"index": K.INDEX[k], "band_km": band, "n_cases": int(g.rms.notna().sum()),
                         "bias_mean": g.bias.mean(), "bias_p10": g.bias.quantile(0.1), "bias_p90": g.bias.quantile(0.9),
                         "rms_median": g.rms.median(), "rms_p90": g.rms.quantile(0.9), "rms_max": g.rms.max(),
                         "pooled_rms": float(np.sqrt(np.nanmean(np.square(g.rms))))})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    geo = K.case_geometries()
    rows, summ, files = [], {}, {}
    for day in ("train", "test"):
        cases, prof, rays, floor, summ[day] = validate_day(day, geo, rows)
        cases.to_csv(K.RES / f"p3_cases_{day}.csv", index=False, float_format="%.10g")
        files[f"results/p3_cases_{day}.csv"] = K.RES / f"p3_cases_{day}.csv"
        for kind, df, ff in (("profiles", prof, "%.9g"), ("rays", rays, "%.12g"), ("floor", floor, "%.6e")):
            p = K.PROC / f"p3_{day}_{kind}.csv.gz"
            p.write_bytes(K.csv_gz_bytes(df, ff))
            files[f"data/processed/{p.name}"] = p
        if day == "train":
            fl = floor.groupby(["index", "band_km"], sort=False).agg(
                n_geometry_days=("maxabs", "size"), maxabs_median=("maxabs", "median"), maxabs_max=("maxabs", "max"),
                bias_abs_max=("bias", lambda x: float(np.abs(x).max())), rms_median=("rms", "median")).reset_index()
            fl.to_csv(K.RES / "p3_floor_train.csv", index=False, float_format="%.4e")
            ts = target_summary(prof)
            ts.to_csv(K.RES / "p3_target_summary_train.csv", index=False, float_format="%.4e")
            ind = independence(prof, geo)
            ind.update(json.loads((K.RES / "p3_independence_geometry.json").read_text()))
            (K.RES / "p3_independence.json").write_text(json.dumps(ind, indent=1) + "\n")
            print("TRAINING DAY floor (control eps0, per band):\n" + fl.to_string(index=False))
            print("\nTRAINING DAY target eps (fraction), across included cases:\n" + ts.round(6).to_string(index=False))
            print("\nIndependence (training day):\n" + json.dumps({k: v for k, v in ind.items()
                                                                  if k not in ("independent_points", "fold_roles")},
                                                                 indent=1))
    val = pd.DataFrame(rows)
    val.to_csv(K.RES / "p3_dataset_validation.csv", index=False)
    print("\nValidation:\n" + val.to_string(index=False))
    print("\nCounts:\n" + json.dumps(summ, indent=1))
    raw = {}
    for day, d in K.DAYS.items():
        for key in ("ml_dir", "plev_dir"):
            if d[key] is not None:
                man = Path(d[key]) / "MANIFEST.json"
                raw[f"{day}:{Path(d[key]).relative_to(K.ROOT)}/MANIFEST.json"] = K.sha256_file(man)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=K.ROOT).stdout.strip()
    code = {str(p.relative_to(K.ROOT)): K.sha256_file(p) for p in sorted((K.PART3 / "src").glob("p3_*.py"))}
    code.update({f"part2/src/{m}.py": K.sha256_file(K.PART2 / "src" / f"{m}.py")
                 for m in ("raytrace2d", "atmosphere2d", "plane", "era5_model_levels", "symmetry_experiment", "collocate",
                           "era5_refractivity")})
    code["part1/src/abel_inversion.py"] = K.sha256_file(K.ROOT / "part1/src/abel_inversion.py")
    manifest = {"description": "Part 3 simulated dataset", "git_commit_at_merge": commit,
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "ray_grid_sha256": __import__("hashlib").sha256(K.SE.ray_grid().tobytes()).hexdigest(),
                "z_out": [float(K.Z_OUT[0]), float(K.Z_OUT[-1]), 0.05], "columns": K.PROFILE_COLUMNS,
                "column_roles": {"meta": K.META, "targets": K.TARGETS, "features_A_observation_only": K.FEATURES_A,
                                 "features_B_background_upper_bound": K.FEATURES_B, "truth_and_diagnostics_never_inputs":
                                 K.REFS},
                "raw_manifests_sha256": raw, "code_sha256": code, "counts": summ,
                "files": {k: {"sha256": K.sha256_file(p), "bytes": p.stat().st_size} for k, p in files.items()}}
    (K.RES / "p3_dataset_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"\n{int(val['pass'].sum())}/{len(val)} checks pass")
    return 0 if val["pass"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
