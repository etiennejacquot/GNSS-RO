"""Horizontal-gradient metric per case (slides fig16; no ray tracing): planes rebuilt from ERA5, nothing else changed.

Metric (% per 100 km): RMS over the ray footprint |s| <= sigma(z) = sqrt(R_ref H(z)) and over the plane's height nodes
1 <= z < 5 km of the normalised horizontal gradient |(1/N) dN/ds| = |d ln N/ds|, pooled over all (s, z) nodes.
  - N: the plane's own L137 field (lambda = 1) on its nodes (ds = 5 km, dz = 20 m); d ln N/ds by np.gradient along s
    (central differences; NaN next to nodes below the surface, which are excluded).
  - H(z): Part 2 local_scale_height of the plane's s = 0 column (the same sigma as the R1 footprint and as
    p3_common.b_features).
Cases: the pools (16 added 2023 training days + 2024-01-01 00 UTC; 4 test days of 2022), included planes only.
Every rebuilt plane must have the stored SHA-256 (results/p3_cases_train.csv; data/processed/p3_multiday/<day>_cases.csv.gz).
Also: G11's real plane (part2/data/processed/plane_G11_L137.nc).

Usage (from part3/): ../.venv/bin/python -I src/p3_gradient_metric.py > results/p3_gradient_metric_stdout.txt
Output: results/p3_gradient_metric.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402
import p3_multiday_data as D  # noqa: E402
import p3_multiday_download as DL  # noqa: E402
import p3_multiday_models as MD  # noqa: E402

Z_LO, Z_HI = 1.0, 5.0
N_WORKERS = 4
G11_PLANE = K.PART2 / "data/processed/plane_G11_L137.nc"
OUT = K.RES / "p3_gradient_metric.csv"
_DS = {}


def gradient_metric(pl):
    """(RMS |d ln N/ds| in % per 100 km over |s| <= sigma(z), 1 <= z < 5 km; number of nodes used)."""
    s, z = pl.s.values, pl.z.values
    N = pl.N.values                                            # (s, z), NaN below the surface
    F = K.SE.experiment_fields(pl, ["lam=1.0"])["lam=1.0"]
    kz = (z >= Z_LO - 1e-9) & (z < Z_HI - 1e-9)
    zz = z[kz]
    sigma = np.sqrt(F.R * K.SE.local_scale_height(F, zz))      # km
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.gradient(np.log(N[:, kz]), s, axis=0)          # 1/km
    m = (np.abs(s)[:, None] <= sigma[None, :]) & np.isfinite(g)
    return float(1e4 * np.sqrt(np.mean(g[m] ** 2))), int(m.sum())


def _init(kind, date):
    if kind == "old":
        ds, F, _ = K.load_day("train")
        _DS.update(ds=ds, F=F, hour=1)                         # 2024-01-01 00 UTC (CONTROL_HOUR)
    else:
        ds, F = D.load_day(kind, date)
        _DS.update(ds=ds, F=F, hour=0)


def _one(args):
    g, sha = args
    pl = K.build(_DS["ds"], _DS["F"], g, _DS["hour"])
    ok = K.plane_sha256(pl) == sha
    v, n = gradient_metric(pl)
    return ok, v, n


def day_jobs():
    """[(kind, date, set, [(case_id, geometry row, stored sha)])] for the included cases of the pools."""
    geo = K.case_geometries().set_index("geometry_id", drop=False)
    jobs = []
    for set_ in ("train", "test"):
        for date in DL.dates(set_):
            c = pd.read_csv(MD.MD_PROC / f"{date.replace('-', '')}_cases.csv.gz")
            c = c[c.meta_include]
            jobs.append((set_, date, set_, [(r.case_id, geo.loc[r.geometry_id], r.plane_sha256) for r in c.itertuples()]))
    c = pd.read_csv(K.RES / "p3_cases_train.csv")
    c = c[(c.hour == "20240101T00") & c.meta_include]
    jobs.append(("old", "2024-01-01", "train", [(r.case_id, geo.loc[r.geometry_id], r.plane_sha256)
                                                for r in c.itertuples()]))
    return jobs


def main():
    T0 = time.perf_counter()
    rows = []
    with xr.open_dataset(G11_PLANE) as ds:
        pl = ds.load()
    v, n = gradient_metric(pl)
    rows.append({"case_id": "G11", "day": "2024-01-01", "set": "g11", "geometry_id": "", "grad_rms_pct_per_100km": v,
                 "n_nodes": n, "sha_ok": True})
    print(f"G11 real plane: {v:.4f} % per 100 km ({n} nodes)", flush=True)
    for kind, date, set_, cases in day_jobs():
        t0 = time.perf_counter()
        with mp.get_context("spawn").Pool(N_WORKERS, initializer=_init, initargs=(kind, date)) as pool:
            res = pool.map(_one, [(g, sha) for _, g, sha in cases], chunksize=1)
        for (cid, g, _), (ok, v, n) in zip(cases, res):
            rows.append({"case_id": cid, "day": date, "set": set_, "geometry_id": g.geometry_id,
                         "grad_rms_pct_per_100km": v, "n_nodes": n, "sha_ok": ok})
        nbad = sum(not r[0] for r in res)
        print(f"{date} ({set_}): {len(cases)} planes rebuilt, SHA-256 mismatches {nbad}, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
        if nbad:
            raise SystemExit(f"STOP: {nbad} rebuilt planes differ from the stored SHA-256 ({date})")
    df = pd.DataFrame(rows)
    pool_ids = set(MD.pool("train").case_id) | set(MD.pool("test").case_id)
    got = set(df.case_id) - {"G11"}
    if got != pool_ids:
        raise SystemExit(f"STOP: cases differ from the multi-day pools ({len(got)} vs {len(pool_ids)})")
    df.to_csv(OUT, index=False, float_format="%.6f")
    print(f"{len(df) - 1} cases + G11 -> {OUT.relative_to(K.PART3)}; wall {time.perf_counter() - T0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
