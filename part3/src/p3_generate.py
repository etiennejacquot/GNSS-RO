"""Part 3: generate the simulated dataset for a range of geometries of one day.

Per geometry: build the L137 plane at both hours (exact hours), check coverage, trace the full
field (lambda = 1) at both hours and the spherical control (lambda = 0) at 00 UTC, retrieve with
Part 1's Abel inversion for indices a_t and a_mean, and compute the target eps vs R0,
the observation-only features (A) and the background features (B) from three backgrounds (own field, other hour,
along-s smoothed). Flagged rays and excluded geometry-days are counted, never stopped on.

Blind rule: nothing about the targets is printed (for either day); only counts, gates, flags and timing.

Usage (from part3/, foreground chunks):
  ../.venv/bin/python -I src/p3_generate.py <train|test> <start> <stop> > results/p3_generate_<day>_<start>-<stop>_stdout.txt
  ../.venv/bin/python -I src/p3_generate.py <train|test> <start> <stop> --verify (recompute, compare bytes; writes nothing)
Outputs: data/processed/p3_chunks/<day>_<start>-<stop>_{cases,profiles,rays}.csv.gz
Inclusion: built and covered; the floor gate is stored, not used to exclude.
Exit 3 if the projected total generation time (2 days x 38 geometries) exceeds 50 min.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402

PROJECTION_LIMIT_MIN = 50.0


def excluded_cases(g, day, hours, msg):
    """Case rows for an excluded geometry-day: no profiles or rays."""
    return [{"case_id": f"{day}-{g.geometry_id}-{hours[h]}", "geometry_id": g.geometry_id, "day": day,
             "hour": hours[h], "t_s": 3600.0 * h, "block": g.block, "lat0": g.lat0, "lon0": g.lon0,
             "azim_deg": g.azim_deg, "R_ref_km": g.R_ref_km, "s_half_km": g.s_half_km, "coverage_ok": False,
             "control_case": h == K.CONTROL_HOUR, "floor_pass": False, "floor_max_pass": False,
             "meta_include": False, "build_error": msg} for h in (0, 1)]


def geometry_cases(ds_ml, F, g, day, hours):
    """All rows for one geometry and day: (cases rows, profiles frame, rays frame)."""
    t0 = time.perf_counter()
    try:
        pls = [K.build(ds_ml, F, g, h) for h in (0, 1)]
    except ValueError as exc:                       # plane cannot be built -> geometry-day excluded, counted
        if "non-positive specific humidity" not in str(exc):
            raise
        return excluded_cases(g, day, hours, str(exc)), None, None, None, time.perf_counter() - t0
    covs = [K.coverage(pl, g) for pl in pls]                        # each plane, its own column
    cov = {**covs[K.CONTROL_HOUR], "coverage_ok": bool(all(c["coverage_ok"] for c in covs))}
    full = [K.fields(pl)[0] for pl in pls]
    ctrl = K.fields(pls[K.CONTROL_HOUR])[1]
    smo = [K.smoothed_field(pl) for pl in pls]
    zt = K.SE.ray_grid()

    # spherical control first
    rc = K.RT.trace_plane(ctrl, zt)
    try:
        c_out = K.target_and_A(ctrl, rc)
        outs = []
        res_full = [K.RT.trace_plane(full[h], zt) for h in (0, 1)]
        outs = [K.target_and_A(full[h], res_full[h]) for h in (0, 1)]
    except ValueError as exc:                       # Part 1 guard still raised -> geometry-day excluded
        if "|alpha| > 0.1" not in str(exc) and "retrieval:" not in str(exc):
            raise
        return excluded_cases(g, day, hours, f"retrieval: {exc}"), None, None, None, time.perf_counter() - t0
    eps0 = {k: c_out[f"y_eps_{k}"] for k in K.INDEX}
    floor_ok, floor_rows = K.floor_gate(eps0)                       # full gate (reported)
    floor_max_ok = all(r["maxabs"] <= K.SE.FLOOR_MAX for r in floor_rows)   # exclusion criterion
    include = bool(cov["coverage_ok"])                               # no floor exclusion

    cases, profs = [], []
    rays = [K.rays_frame(f"{day}-{g.geometry_id}-{hours[K.CONTROL_HOUR]}", "control", rc)]
    for h in (0, 1):
        cid = f"{day}-{g.geometry_id}-{hours[h]}"
        res, out = res_full[h], outs[h]
        B = {"own": K.b_features(full[h]), "oth": K.b_features(full[1 - h]), "smo": K.b_features(smo[h])}
        prof = {"case_id": cid, "geometry_id": g.geometry_id, "day": day, "hour": hours[h], "block": g.block,
                "meta_include": include, **{t: out[t] for t in K.TARGETS},
                "xa_z": K.Z_OUT, "xa_lat0": g.lat0, "xa_cos2az": np.cos(np.radians(2 * g.azim_deg)),
                "xa_sin2az": np.sin(np.radians(2 * g.azim_deg))}
        for k in K.INDEX:
            for q in ("lnN", "dlnNdz", "lnalpha", "dlnalpha_da"):
                prof[f"xa_{q}_{k}"] = out[f"xa_{q}_{k}"]
        for v in K.B_VARIANTS:
            for n in K.B_NAMES:
                prof[f"xb_{n}_{v}"] = B[v][n]
        prof["ref_N_R0"] = K.SE.field_N(full[h], np.zeros_like(K.Z_OUT), K.Z_OUT)
        prof["ref_sigma_km"] = B["own"]["sigma_km"]
        for k in K.INDEX:
            prof[f"ref_eps0_{k}"] = eps0[k] if h == K.CONTROL_HOUR else np.full(K.Z_OUT.size, np.nan)
        profs.append(pd.DataFrame(prof)[K.PROFILE_COLUMNS])
        rays.append(K.rays_frame(cid, "full", res))
        summ = K.RT.plane_summary(res)
        cases.append({"case_id": cid, "geometry_id": g.geometry_id, "day": day, "hour": hours[h], "t_s": 3600.0 * h,
                      "block": g.block, "lat0": g.lat0, "lon0": g.lon0, "azim_deg": g.azim_deg,
                      "R_ref_km": g.R_ref_km, "s_half_km": g.s_half_km, **covs[h], "coverage_ok": cov["coverage_ok"],
                      "plane_sha256": K.plane_sha256(pls[h]), "control_case": h == K.CONTROL_HOUR,
                      "floor_pass": bool(floor_ok), "floor_max_pass": bool(floor_max_ok),
                      "meta_include": include,
                      **{f"n_retrieved_{k}": out[f"n_retrieved_{k}"] for k in K.INDEX},
                      **{f"z_retrieved_min_{k}_km": out[f"z_retrieved_min_{k}"] for k in K.INDEX},
                      "z_t_start_km": out["z_t_start_km"], "control_z_t_start_km": c_out["z_t_start_km"],
                      **{k: v for k, v in summ.items() if k != "runtime_s"},
                      "control_n_flagged": int((rc["flags"] != 0).sum())})
    floor = pd.DataFrame(floor_rows).assign(geometry_id=g.geometry_id, day=day)
    return cases, pd.concat(profs, ignore_index=True), pd.concat(rays, ignore_index=True), floor, \
        time.perf_counter() - t0


def main(argv):
    day, start, stop = argv[1], int(argv[2]), int(argv[3])
    verify = "--verify" in argv
    blind = day == "test"
    T0 = time.perf_counter()
    geo = K.case_geometries()                  # the rule itself; must agree with the stored table
    stored = pd.read_csv(K.RES / "p3_cases_geometry.csv")
    if not (stored.geometry_id.tolist() == geo.geometry_id.tolist()
            and np.allclose(stored[["lat0", "lon0", "azim_deg", "s_half_km"]], geo[["lat0", "lon0", "azim_deg", "s_half_km"]])):
        raise ValueError("results/p3_cases_geometry.csv does not match the rule")
    ds_ml, F, man = K.load_day(day)
    print(f"{day}: {len(man)} raw files match MANIFEST.json; hours {K.DAYS[day]['hours']}; geometries {start}..{stop - 1}"
          f" of {len(geo)}")
    allc, allp, allr, allf, times = [], [], [], [], []
    for _, g in geo.iloc[start:stop].iterrows():
        c, p, r, f, dt = geometry_cases(ds_ml, F, g, day, K.DAYS[day]["hours"])
        allc += c
        if p is None:
            print(f"{g.geometry_id} ({g.lat0:.3f}, {g.lon0:.3f}, {g.azim_deg:.0f} deg, block {g.block}): EXCLUDED, "
                  f"{c[0]['build_error']}", flush=True)
            continue
        allp.append(p)
        allr.append(r)
        allf.append(f)
        times.append(dt)
        msg = (f"{g.geometry_id} ({g.lat0:.3f}, {g.lon0:.3f}, {g.azim_deg:.0f} deg, block {g.block}): "
               f"coverage {'ok' if c[0]['coverage_ok'] else 'FAIL'} (s_1hPa {c[0]['s_1hPa_km']:.1f} km), "
               f"floor gate {'pass' if c[0]['floor_pass'] else 'FAIL'} (max bound {'pass' if c[0]['floor_max_pass'] else 'FAIL'}), "
               f"include {c[0]['meta_include']}, flagged rays {[x['n_flagged'] for x in c]}, "
               f"lowest usable a_t {[round(x['z_lowest_usable_a_t_km'], 2) for x in c]} km, {dt:.1f} s")
        if not blind:
            mx = f.groupby("index")["maxabs"].max().to_dict()
            msg += f", floor max|eps0| {mx}"
        print(msg, flush=True)
    cases = pd.DataFrame(allc)
    if "build_error" not in cases:
        cases["build_error"] = ""
    cases["build_error"] = cases["build_error"].fillna("")
    prof = pd.concat(allp, ignore_index=True)
    rays = pd.concat(allr, ignore_index=True)
    floor = pd.concat(allf, ignore_index=True)
    tag = f"{day}_{start:02d}-{stop:02d}"
    blobs = {f"{tag}_cases.csv.gz": K.csv_gz_bytes(cases, "%.10g"), f"{tag}_profiles.csv.gz": K.csv_gz_bytes(prof),
             f"{tag}_rays.csv.gz": K.csv_gz_bytes(rays, "%.12g"), f"{tag}_floor.csv.gz": K.csv_gz_bytes(floor, "%.6e")}
    if verify:
        bad = [n for n, b in blobs.items() if (K.CHUNKS / n).read_bytes() != b]
        print(f"verify: {len(blobs) - len(bad)}/{len(blobs)} files byte-identical" + (f"; differ: {bad}" if bad else ""))
        return 1 if bad else 0
    K.CHUNKS.mkdir(parents=True, exist_ok=True)
    for n, b in blobs.items():
        (K.CHUNKS / n).write_bytes(b)
    n_ex = int((~cases.drop_duplicates("geometry_id").meta_include).sum())
    print(f"excluded geometry-days in chunk: {n_ex} of {cases.geometry_id.nunique()}")
    per = float(np.mean(times))
    proj = per * 2 * len(geo) / 60.0
    print(f"chunk: {len(cases)} cases, {len(prof)} profile rows, {len(rays)} ray rows; {per:.1f} s per geometry-day; "
          f"projected total for 2 x {len(geo)} geometry-days: {proj:.1f} min; wall {time.perf_counter() - T0:.1f} s")
    if proj > PROJECTION_LIMIT_MIN:
        print(f"STOP: projection {proj:.1f} min > {PROJECTION_LIMIT_MIN} min")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
