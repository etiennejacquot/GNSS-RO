"""Part 3: generate one added day (00 UTC) for the 38 geometries, 4 worker processes, foreground.

Per plane: build at 00 UTC, coverage (own column), the 2D trace of the ERA5 field (lambda = 1) ->
target eps vs R0 and the observation-only features (A); the background features (B) from the own field; the
spherical trace (lambda = 0, the plane's own s = 0 column) with its ray path -> the floor eps0 and the
linearised bending correction d alpha_lin, which is integrated along that spherical ray, and the corrected
retrieval Abel(alpha - d alpha_lin) for both indices. Same functions as / (p3_common, p3_physcorr), imported.
Inclusion as build failure and guard -> excluded and counted; no floor exclusion;
failed corrected retrieval -> counted, evaluated uncorrected later.

Blind rule: for test days only counts, flags and timing are printed (no target, floor or correction statistic).

Usage (from part3/): ../.venv/bin/python -I src/p3_multiday_generate.py <YYYY-MM-DD> [--azimuths 0,60,120]
  > results/p3_multiday_generate_<YYYYMMDD>_stdout.txt
Outputs: data/processed/p3_multiday/<YYYYMMDD>_{cases,profiles,rays,floor}.csv.gz
Exit 3 if the projected total for all 20 days exceeds 90 min.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"                                  # one thread per worker

import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402
import p3_multiday_data as D  # noqa: E402
import p3_multiday_download as DL  # noqa: E402
import p3_physcorr as PC  # noqa: E402

OUT = K.PROC / "p3_multiday"
N_WORKERS = 4
PROJECTION_LIMIT_MIN = 90.0
N_DAYS_TOTAL = 20
_DS = {}


def set_of(date):
    for s in ("train", "test"):
        if date in DL.dates(s):
            return s
    raise ValueError(f"{date} is not a date")


def _init(date):
    _DS["date"] = date
    _DS["ds"], _DS["F"] = D.load_day(set_of(date), date)


def _excluded(g, cid, date, msg):
    return {"case_id": cid, "geometry_id": g.geometry_id, "day": date, "hour": "00", "block": g.block,
            "lat0": g.lat0, "lon0": g.lon0, "azim_deg": g.azim_deg, "R_ref_km": g.R_ref_km, "s_half_km": g.s_half_km,
            "coverage_ok": False, "meta_include": False, "build_error": msg}


def plane_rows(g):
    """(case row, profile frame | None, rays frame | None, floor frame | None, seconds) for one geometry."""
    t0 = time.perf_counter()
    date = _DS["date"]
    cid = f"{date.replace('-', '')}-{g.geometry_id}"
    try:
        pl = K.build(_DS["ds"], _DS["F"], g, 0)
    except ValueError as exc:                                   # 
        if "non-positive specific humidity" not in str(exc):
            raise
        return _excluded(g, cid, date, str(exc)), None, None, None, time.perf_counter() - t0
    cov = K.coverage(pl, g)
    full, sph = K.fields(pl)
    zt = K.SE.ray_grid()
    res_f = K.RT.trace_plane(full, zt)
    res_s, path = PC.trace_with_path(sph, zt)
    try:
        out = K.target_and_A(full, res_f)
        c_out = K.target_and_A(sph, res_s)
    except ValueError as exc:                                   # guard;: non-monotone heights too
        if not any(m in str(exc) for m in ("|alpha| > 0.1", "retrieval:", "retrieved geometric heights not increasing")):
            raise
        return _excluded(g, cid, date, f"retrieval: {exc}"), None, None, None, time.perf_counter() - t0
    eps0 = {k: c_out[f"y_eps_{k}"] for k in K.INDEX}
    floor_ok, floor_rows = K.floor_gate(eps0)
    floor_max_ok = all(r["maxabs"] <= K.SE.FLOOR_MAX for r in floor_rows)
    B = K.b_features(full)
    da, _ = PC.dalpha_lin(res_s, path, full)
    phys, n_nc, fail = {}, {}, {}
    for k, idx in K.INDEX.items():
        phys[k], n_nc[k], fail[k] = PC.corrected_eps(res_f, res_s, da, full, idx)
    include = bool(cov["coverage_ok"])
    prof = {"case_id": cid, "geometry_id": g.geometry_id, "day": date, "hour": "00", "block": g.block,
            "meta_include": include, **{t: out[t] for t in K.TARGETS},
            "xa_z": K.Z_OUT, "xa_lat0": g.lat0, "xa_cos2az": np.cos(np.radians(2 * g.azim_deg)),
            "xa_sin2az": np.sin(np.radians(2 * g.azim_deg))}
    for k in K.INDEX:
        for q in ("lnN", "dlnNdz", "lnalpha", "dlnalpha_da"):
            prof[f"xa_{q}_{k}"] = out[f"xa_{q}_{k}"]
    for v in K.B_VARIANTS:                                       # one hour, own field only
        for n in K.B_NAMES:
            prof[f"xb_{n}_{v}"] = B[n] if v == "own" else np.full(K.Z_OUT.size, np.nan)
    prof["ref_N_R0"] = K.SE.field_N(full, np.zeros_like(K.Z_OUT), K.Z_OUT)
    prof["ref_sigma_km"] = B["sigma_km"]
    for k in K.INDEX:
        prof[f"ref_eps0_{k}"] = eps0[k]
    prof = pd.DataFrame(prof)[K.PROFILE_COLUMNS]
    for k in K.INDEX:
        prof[f"y_phys_own_{k}"] = phys[k]
    summ = K.RT.plane_summary(res_f)
    case = {"case_id": cid, "geometry_id": g.geometry_id, "day": date, "hour": "00", "block": g.block,
            "lat0": g.lat0, "lon0": g.lon0, "azim_deg": g.azim_deg, "R_ref_km": g.R_ref_km, "s_half_km": g.s_half_km,
            **cov, "plane_sha256": K.plane_sha256(pl), "floor_pass": bool(floor_ok),
            "floor_max_pass": bool(floor_max_ok), "meta_include": include,
            **{f"n_retrieved_{k}": out[f"n_retrieved_{k}"] for k in K.INDEX},
            **{f"z_retrieved_min_{k}_km": out[f"z_retrieved_min_{k}"] for k in K.INDEX},
            "z_t_start_km": out["z_t_start_km"], "control_z_t_start_km": c_out["z_t_start_km"],
            **{k: v for k, v in summ.items() if k != "runtime_s"}, "control_n_flagged": int((res_s["flags"] != 0).sum()),
            **{f"phys_nocorr_own_{k}": n_nc[k] for k in K.INDEX}, **{f"phys_fail_own_{k}": fail[k] for k in K.INDEX},
            "build_error": ""}
    rays = pd.concat([K.rays_frame(cid, "full", res_f), K.rays_frame(cid, "control", res_s)], ignore_index=True)
    floor = pd.DataFrame(floor_rows).assign(geometry_id=g.geometry_id, day=date)
    return case, prof, rays, floor, time.perf_counter() - t0


def main(argv):
    date = argv[1]
    az = None
    if "--azimuths" in argv:
        az = [float(a) for a in argv[argv.index("--azimuths") + 1].split(",")]
    set_ = set_of(date)
    blind = set_ == "test"
    T0 = time.perf_counter()
    geo = K.case_geometries()
    stored = pd.read_csv(K.RES / "p3_cases_geometry.csv")
    if stored.geometry_id.tolist() != geo.geometry_id.tolist():
        raise ValueError("geometry rule differs from results/p3_cases_geometry.csv")
    if az is not None:
        geo = geo[geo.azim_deg.isin(az)]
    man = D.verify_manifest(D.MD_SETS[set_])
    print(f"{date} 00 UTC ({set_}{', BLIND' if blind else ''}): {len(man['files'])} raw files match MANIFEST.json; "
          f"{len(geo)} geometries; {N_WORKERS} workers", flush=True)
    rows = [g for _, g in geo.iterrows()]
    with mp.get_context("spawn").Pool(N_WORKERS, initializer=_init, initargs=(date,)) as pool:
        results = list(pool.imap(plane_rows, rows, chunksize=1))
    cases, profs, rays, floors, times = [], [], [], [], []
    for g, (c, p, r, f, dt) in zip(rows, results):
        cases.append(c)
        if p is None:
            print(f"{g.geometry_id}: EXCLUDED: {c['build_error']}", flush=True)
            continue
        profs.append(p)
        rays.append(r)
        floors.append(f)
        times.append(dt)
        msg = (f"{g.geometry_id} ({g.lat0:.3f}, {g.lon0:.3f}, {g.azim_deg:.0f} deg, {g.block}): coverage "
               f"{'ok' if c['coverage_ok'] else 'FAIL'}, floor gate {'pass' if c['floor_pass'] else 'FAIL'} "
               f"(max {'pass' if c['floor_max_pass'] else 'FAIL'}), flagged {c['n_flagged']}, "
               f"failed (at, am) {[bool(c['phys_fail_own_at']), bool(c['phys_fail_own_am'])]}, {dt:.1f} s")
        print(msg, flush=True)
    cases = pd.DataFrame(cases)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = date.replace("-", "") + ("" if az is None else "_reduced")
    (OUT / f"{tag}_cases.csv.gz").write_bytes(K.csv_gz_bytes(cases, "%.10g"))
    (OUT / f"{tag}_profiles.csv.gz").write_bytes(K.csv_gz_bytes(pd.concat(profs, ignore_index=True)))
    (OUT / f"{tag}_rays.csv.gz").write_bytes(K.csv_gz_bytes(pd.concat(rays, ignore_index=True), "%.12g"))
    (OUT / f"{tag}_floor.csv.gz").write_bytes(K.csv_gz_bytes(pd.concat(floors, ignore_index=True), "%.6e"))
    wall = time.perf_counter() - T0
    n_inc = int(cases.meta_include.sum())
    print(f"{date}: {n_inc} of {len(cases)} planes included; excluded {len(cases) - n_inc}; failed corrections (a_t) "
          f"{int((cases.get('phys_fail_own_at', pd.Series(dtype=str)).fillna('') != '').sum())}; "
          f"CPU per plane {np.mean(times):.1f} s; wall {wall:.1f} s")
    proj = wall * N_DAYS_TOTAL / 60.0
    print(f"projected total for {N_DAYS_TOTAL} days at this wall time: {proj:.1f} min (limit {PROJECTION_LIMIT_MIN})")
    if proj > PROJECTION_LIMIT_MIN:
        print("STOP: projection above the limit: apply the reduction --azimuths 0,60,120")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
