"""Part 2: download ERA5 native model-level (L137) fields for the G11 event, 2 hours.

Why: the 37 pressure levels understate vertical gradients and ducting; the principal experiments
B5-B7 use model levels. The surface fields (sp, t2m, d2m, surface geopotential) for the same hours are reused from the
 single-level files (data/raw/era5_plev).

Request (dataset `reanalysis-era5-complete`, MARS-style keys). Sources read on 2026-11-25: ECMWF "ERA5: compute pressure and geopotential on model levels..." example script
('param': '130/133' = t, q on all levels; '129/152' = z, lnsp archived as model level 1, 'levelist': '1');
"How to download ERA5 from the CDS" ('area': N/W/S/E, 'grid': lat/lon; model-level data on MARS tape, CDS API only,
"expect several hours to several days"); ERA5 data documentation (class=ea, expver=0001; GRIB2).
UNVERIFIED until the CDS accepts the request: the exact spelling of class/expver/stream/type/levtype/date/time keys
used below (standard MARS form). If the CDS rejects the request, the error is printed and the script stops.

  hours: 2023-12-31 23:00 and 2024-01-01 00:00 UTC (they bracket the event mid-time 23:59:39.5 UTC)
  area: the box [N, W, S, E] = [-8.75, 138.25, -26.0, 158.75], grid 0.25 deg
  fields: t (130), q (133) on levels 1-137; z (129), lnsp (152) on level 1
  files: data/raw/era5_model_levels/era5_ml_{tq,zlnsp}_{20231231T23,20240101T00}.grib (GRIB, never modified)

Safety: free disk >= 12 GiB; estimated size <= 200 MB and cumulative project downloads <= 500 MB;
existing raw files are never overwritten; the cdsapi client reads its own credential file, which this script never
opens, prints or logs. Run in the foreground only (tape retrieval can take hours).

Held-out day: with a date argument D (YYYY-MM-DD) the same request is made for the two hours
D-1 23:00 and D 00:00 UTC, into data/raw/era5_model_levels_<D>/ with its own MANIFEST.json and request record
results/era5_ml_requests_<D>.json, PLUS the single-level surface fields the builder needs: surface_pressure,
geopotential (surface), 2m_temperature, 2m_dewpoint_temperature -> era5_sl_<YYYYMMDD>.nc (one per calendar day).
Without a date the behaviour is unchanged (the G11 hours, no single-level files: those are reused from era5_plev).

Usage (from part2/):
  ../.venv/bin/python -I src/download_model_levels.py plan [D] # requests, size estimate, disk check; no network
  ../.venv/bin/python -I src/download_model_levels.py download [D] # checks, then the retrievals, then MANIFEST.json
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from datetime import date, timedelta
from pathlib import Path

DATASET = "reanalysis-era5-complete"
AREA = [-8.75, 138.25, -26.0, 158.75]          # [N, W, S, E], identical to src/era5_download.py
GRID = [0.25, 0.25]
HOURS = [("2023-12-31", "23:00:00", "20231231T23"), ("2024-01-01", "00:00:00", "20240101T00")]
OUTDIR = Path("data/raw/era5_model_levels")
REQUEST_RECORD = Path("results/p2d08_era5_ml_requests.json")
MIN_FREE_GIB = 12.0
BUDGET_MB = 200.0                 # this download
PREVIOUS_DOWNLOADS_MB = 5.51      # ERA5; Part 1 COSMIC-2 files are counted in Part 1
TOTAL_LIMIT_MB = 500.0            # ask before total additional downloads exceed 500 MB
SL_DATASET = "reanalysis-era5-single-levels"
SL_VARS = ["surface_pressure", "geopotential", "2m_temperature", "2m_dewpoint_temperature"]
CFG = {"hours": HOURS, "outdir": OUTDIR, "record": REQUEST_RECORD, "single_levels": False,
       "previous_mb": PREVIOUS_DOWNLOADS_MB}


def configure(day: str | None) -> None:
    """Set the module configuration for a held-out day D (YYYY-MM-DD): hours D-1 23 UTC and D 00 UTC, own folder,
    own request record, single-level files included. day=None keeps the G11 default."""
    if day is None:
        return
    d = date.fromisoformat(day)
    prev = d - timedelta(days=1)
    CFG.update(hours=[(prev.isoformat(), "23:00:00", prev.strftime("%Y%m%dT23")),
                      (d.isoformat(), "00:00:00", d.strftime("%Y%m%dT00"))],
               outdir=Path(f"data/raw/era5_model_levels_{d.isoformat()}"),
               record=Path(f"results/era5_ml_requests_{d.isoformat()}.json"), single_levels=True,
               previous_mb=previous_downloads_mb())


def previous_downloads_mb() -> float:
    """Sum of the bytes in every existing ERA5 MANIFEST.json under data/raw."""
    tot = 0
    for m in sorted(Path("data/raw").glob("era5_*/MANIFEST.json")):
        man = json.loads(m.read_text())
        files = man["files"] if isinstance(man, dict) else man
        tot += sum(f["bytes"] for f in files)
    return round(tot / 1e6, 2)


def base(date: str, tm: str) -> dict:
    return {"class": "ea", "expver": "1", "stream": "oper", "type": "an", "levtype": "ml",
            "date": date, "time": tm, "area": "/".join(str(v) for v in AREA), "grid": "/".join(str(v) for v in GRID)}


def requests() -> list[tuple[str, dict, Path]]:
    out = []
    outdir = CFG["outdir"]
    for date_, tm, tag in CFG["hours"]:
        out.append((DATASET, {**base(date_, tm), "levelist": "1/to/137", "param": "130/133"},
                    outdir / f"era5_ml_tq_{tag}.grib"))
        out.append((DATASET, {**base(date_, tm), "levelist": "1", "param": "129/152"},
                    outdir / f"era5_ml_zlnsp_{tag}.grib"))
    if CFG["single_levels"]:
        for date_, tm, tag in CFG["hours"]:
            y, mo, dd = date_.split("-")
            out.append((SL_DATASET, {"product_type": ["reanalysis"], "year": [y], "month": [mo], "day": [dd],
                                     "time": [tm[:5]], "data_format": "netcdf", "area": AREA, "variable": SL_VARS},
                        outdir / f"era5_sl_{y}{mo}{dd}.nc"))
    return out


def size_estimate_mb() -> dict:
    """Upper bound: uncompressed float32 values. GRIB packing is usually smaller (packing UNVERIFIED for this product)."""
    N, W, S, E = AREA
    npts = (round((N - S) / GRID[0]) + 1) * (round((E - W) / GRID[1]) + 1)
    nh = len(CFG["hours"])
    tq = npts * 137 * 2 * nh * 4 / 1e6
    zl = npts * 1 * 2 * nh * 4 / 1e6
    out = {"grid_points": npts, "hours": nh, "levels": 137, "tq_MB": tq, "zlnsp_MB": zl, "total_MB": tq + zl}
    if CFG["single_levels"]:
        out["sl_MB"] = npts * len(SL_VARS) * nh * 4 / 1e6
        out["total_MB"] += out["sl_MB"]
    return out


def free_gib(path=".") -> float:
    return shutil.disk_usage(path).free / 2 ** 30


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def checks() -> dict:
    est = size_estimate_mb()
    free = free_gib(".")
    info = {"estimate": est, "free_GiB": round(free, 1), "min_free_GiB": MIN_FREE_GIB,
            "cumulative_after_MB": round(CFG["previous_mb"] + est["total_MB"], 2), "total_limit_MB": TOTAL_LIMIT_MB}
    problems = []
    if free < MIN_FREE_GIB:
        problems.append(f"free disk {free:.1f} GiB < {MIN_FREE_GIB} GiB")
    if est["total_MB"] > BUDGET_MB:
        problems.append(f"estimate {est['total_MB']:.1f} MB > budget {BUDGET_MB} MB")
    if CFG["previous_mb"] + est["total_MB"] > TOTAL_LIMIT_MB:
        problems.append("cumulative downloads would exceed 500 MB")
    existing = [str(t) for *_, t in requests() if t.exists()]
    if existing:
        problems.append(f"raw files already exist (never overwritten): {existing}")
    info["problems"] = problems
    return info


def plan():
    R = requests()
    record = [{"dataset": d, "request": r, "target": str(t)} for d, r, t in R]
    CFG["record"].parent.mkdir(exist_ok=True)
    CFG["record"].write_text(json.dumps(record, indent=1) + "\n")
    print(f"{len(R)} requests (written to {CFG['record']}):")
    for d, r, t in R:
        print(f"  {d} -> {t}\n    {json.dumps(r)}")
    info = checks()
    e = info["estimate"]
    sl = f" + {e['sl_MB']:.3f} MB (single levels: {', '.join(SL_VARS)})" if "sl_MB" in e else ""
    print(f"\nSize estimate (upper bound, float32 uncompressed): {e['grid_points']} points x {e['levels']} levels x 2 "
          f"fields x {e['hours']} h = {e['tq_MB']:.2f} MB (t, q) + {e['zlnsp_MB']:.3f} MB (z, lnsp){sl} = "
          f"{e['total_MB']:.2f} MB")
    print(f"Free disk: {info['free_GiB']} GiB (minimum {MIN_FREE_GIB} GiB); cumulative project ERA5 downloads after "
          f"this: {info['cumulative_after_MB']} MB (limit {TOTAL_LIMIT_MB} MB)")
    print("Checks:", "OK" if not info["problems"] else "; ".join(info["problems"]))
    return info


def download():
    info = plan()
    if info["problems"]:
        print("STOP: " + "; ".join(info["problems"]))
        sys.exit(1)
    import cdsapi                                  # reads its own configuration; never opened by this script
    outdir = CFG["outdir"]
    outdir.mkdir(parents=True, exist_ok=True)
    c = cdsapi.Client()
    manifest = {"dataset": DATASET, "requested_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": []}
    for d, r, target in requests():
        print(f"\nRequesting {target.name} ... (tape retrieval; may take hours)", flush=True)
        try:
            c.retrieve(d, r, str(target))
        except Exception as exc:                   # report and stop
            print(f"CDS request failed for {target.name}: {type(exc).__name__}: {exc}")
            sys.exit(2)
        with open(target, "rb") as f:
            magic = f.read(4)
        want = (b"GRIB",) if d == DATASET else (b"\x89HDF", b"CDF\x01", b"CDF\x02")
        if magic not in want:
            print(f"STOP: {target.name} does not start with {want} (got {magic!r})")
            sys.exit(3)
        entry = {"file": target.name, "bytes": target.stat().st_size, "sha256": sha256(target), "request": r}
        if d != DATASET:
            entry["dataset"] = d
        manifest["files"].append(entry)
        (outdir / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"  saved {target.name}: {entry['bytes']} B, sha256 {entry['sha256'][:16]}...", flush=True)
    total = sum(f["bytes"] for f in manifest["files"])
    print(f"\nDone: {len(manifest['files'])} files, total downloaded: {total} B = {total / 1e6:.2f} MB; "
          f"manifest {outdir / 'MANIFEST.json'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "plan"
    configure(sys.argv[2] if len(sys.argv) > 2 else None)
    if mode == "plan":
        plan()
    elif mode == "download":
        download()
    else:
        sys.exit("usage: download_model_levels.py plan|download [YYYY-MM-DD]")
