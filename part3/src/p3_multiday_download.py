"""Part 3: download ERA5 for the added days, one hour per day (00 UTC), batched requests.

Why: + rested on ~5-8 independent atmospheres (one training day, one test day; the two hours of a day are near-
duplicates, rho ~ 0.95). Independent weather comes from separate days, so adds 16 training days (2023) and 4
held-out test days (2022), same box, same grid, same fields as the July request that the CDS accepted
(part2/data/raw/era5_model_levels_2024-07-01/MANIFEST.json, request keys copied from there).

Requests (6 in total: 3 per set):
  reanalysis-era5-complete, model levels: t,q (130/133) on levels 1-137; z,lnsp (129/152) on level 1;
    several dates in one request as a MARS "/" list (UNVERIFIED that the CDS accepts a date list here; if it rejects
    it, rerun with --per-date: one request per date, same fields).
  reanalysis-era5-single-levels: sp, surface z, t2m, d2m; year x month x day lists, whose Cartesian product is exactly
    the dates of the set (checked below).
Files: data/raw/era5_multiday_<set>/era5_ml_tq_<set>.grib, era5_ml_zlnsp_<set>.grib, era5_sl_<set>.nc (or .zip if the CDS
  returns an archive: kept as delivered, read in place), MANIFEST.json (bytes, SHA-256, request). --per-date names
  files with the date instead of the set.

Safety: free disk >= 12 GiB; estimate <= 200 MB; cumulative project downloads <= 500 MB; existing raw files
are never overwritten; the cdsapi client reads its own credential file, which this script never opens (A1).
Run `plan` here (no network); run `download` in a terminal (foreground; tape retrieval).

Usage (from part3/):
  ../.venv/bin/python -I src/p3_multiday_download.py plan
  ../.venv/bin/python -I src/p3_multiday_download.py download [--per-date] [train|test]
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

PART3 = Path(__file__).resolve().parents[1]
ROOT = PART3.parent
RAW = PART3 / "data" / "raw"
RES = PART3 / "results"

AREA = [-8.75, 138.25, -26.0, 158.75]             # [N, W, S, E], the / box
GRID = [0.25, 0.25]
TIME = "00:00:00"
SETS = {   # training = 1st and 15th of 8 months of 2023 (2 per season); test = one 15th per season of 2022
    "train": {"year": "2023", "months": ["01", "02", "04", "05", "07", "08", "10", "11"], "days": ["01", "15"]},
    "test": {"year": "2022", "months": ["01", "04", "07", "10"], "days": ["15"]},
}
USED_DATES = {"2023-12-31", "2024-01-01", "2024-06-30", "2024-07-01"}
ML_DATASET = "reanalysis-era5-complete"
SL_DATASET = "reanalysis-era5-single-levels"
SL_VARS = ["surface_pressure", "geopotential", "2m_temperature", "2m_dewpoint_temperature"]
# measured sizes of the accepted July files (bytes per hour): tq, zlnsp, sl
MEASURED_BYTES = {"tq": 3540080, "zlnsp": 25840, "sl": 99793}
MIN_FREE_GIB, BUDGET_MB, TOTAL_LIMIT_MB = 12.0, 200.0, 500.0


def dates(set_):
    s = SETS[set_]
    return [f"{s['year']}-{m}-{d}" for m in s["months"] for d in s["days"]]


def check_dates():
    tr, te = dates("train"), dates("test")
    if set(tr) & set(te) or (set(tr) | set(te)) & USED_DATES or len(set(tr)) != 16 or len(set(te)) != 4:
        raise ValueError(" date rule violated")
    return tr, te


def ml_base(date_list):
    return {"class": "ea", "expver": "1", "stream": "oper", "type": "an", "levtype": "ml",
            "date": "/".join(date_list), "time": TIME, "area": "/".join(str(v) for v in AREA),
            "grid": "/".join(str(v) for v in GRID)}


def sl_request(year, months, days):
    return {"product_type": ["reanalysis"], "year": [year], "month": list(months), "day": list(days),
            "time": [TIME[:5]], "data_format": "netcdf", "area": AREA, "variable": SL_VARS}


def requests(set_, per_date=False):
    out_dir = RAW / f"era5_multiday_{set_}"
    groups = [(d, [d]) for d in dates(set_)] if per_date else [(set_, dates(set_))]
    out = []
    for tag, dl in groups:
        tag = tag.replace("-", "")
        out.append((ML_DATASET, {**ml_base(dl), "levelist": "1/to/137", "param": "130/133"},
                    out_dir / f"era5_ml_tq_{tag}.grib", len(dl) * MEASURED_BYTES["tq"]))
        out.append((ML_DATASET, {**ml_base(dl), "levelist": "1", "param": "129/152"},
                    out_dir / f"era5_ml_zlnsp_{tag}.grib", len(dl) * MEASURED_BYTES["zlnsp"]))
        if per_date:
            y, m, d = dl[0].split("-")
            slr = sl_request(y, [m], [d])
        else:
            s = SETS[set_]
            slr = sl_request(s["year"], s["months"], s["days"])
            prod = {f"{s['year']}-{m}-{d}" for m in s["months"] for d in s["days"]}
            if prod != set(dl):
                raise ValueError("single-level Cartesian product differs from the date set")
        out.append((SL_DATASET, slr, out_dir / f"era5_sl_{tag}.nc", len(dl) * MEASURED_BYTES["sl"]))
    return out


def previous_downloads_mb():
    """Bytes in every existing ERA5 MANIFEST.json (Parts 2-3) plus the size of part1/data/raw on disk."""
    tot = 0
    for m in sorted(list((ROOT / "part2/data/raw").glob("era5_*/MANIFEST.json")) + list(RAW.glob("era5_*/MANIFEST.json"))):
        man = json.loads(m.read_text())
        tot += sum(f["bytes"] for f in (man["files"] if isinstance(man, dict) else man))
    p1 = sum(p.stat().st_size for p in (ROOT / "part1/data/raw").rglob("*") if p.is_file())
    return round(tot / 1e6, 2), round(p1 / 1e6, 2)


def plan(sets=("train", "test"), per_date=False):
    tr, te = check_dates()
    print(f"dates, 00 UTC: train ({len(tr)}) {tr}\n                      test ({len(te)}) {te}")
    R = [r for s in sets for r in requests(s, per_date)]
    RES.mkdir(exist_ok=True)
    rec = RES / "p3_multiday_era5_requests.json"
    rec.write_text(json.dumps([{"dataset": d, "request": r, "target": str(t.relative_to(PART3)), "est_bytes": b}
                               for d, r, t, b in R], indent=1) + "\n")
    print(f"\n{len(R)} requests (record: {rec.relative_to(PART3)}):")
    for d, r, t, b in R:
        print(f"  {d} -> {t.relative_to(PART3)}  (~{b / 1e6:.2f} MB)\n    {json.dumps(r)}")
    est = sum(b for *_, b in R) / 1e6
    era5_prev, p1 = previous_downloads_mb()
    free = shutil.disk_usage(PART3).free / 2 ** 30
    after = era5_prev + p1 + est
    print(f"\nSize estimate (measured July bytes per hour x dates): {est:.1f} MB")
    print(f"Free disk: {free:.1f} GiB (minimum {MIN_FREE_GIB}); previous ERA5 downloads {era5_prev} MB + Part 1 raw "
          f"{p1} MB -> cumulative after this {after:.1f} MB (limit {TOTAL_LIMIT_MB} MB)")
    problems = []
    if free < MIN_FREE_GIB:
        problems.append(f"free disk {free:.1f} GiB < {MIN_FREE_GIB}")
    if est > BUDGET_MB:
        problems.append(f"estimate {est:.1f} MB > {BUDGET_MB} MB")
    if after > TOTAL_LIMIT_MB:
        problems.append("cumulative downloads would exceed 500 MB")
    existing = [str(t.relative_to(PART3)) for *_, t, _ in R if t.exists()]
    if existing:
        problems.append(f"raw files already exist (never overwritten): {existing}")
    print("Checks:", "OK" if not problems else "; ".join(problems))
    return R, problems


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(sets, per_date):
    R, problems = plan(sets, per_date)
    if problems:
        print("STOP: " + "; ".join(problems))
        sys.exit(1)
    import cdsapi                                   # reads its own configuration; never opened here (A1)
    c = cdsapi.Client()
    for set_ in sets:
        out_dir = RAW / f"era5_multiday_{set_}"
        out_dir.mkdir(parents=True, exist_ok=True)
        man = {"set": set_, "dates_00utc": dates(set_), "requested_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                     time.gmtime()), "files": []}
        for d, r, target, _ in [x for x in R if x[2].parent == out_dir]:
            print(f"\nRequesting {target.name} ... (may take a while)", flush=True)
            try:
                c.retrieve(d, r, str(target))
            except Exception as exc:                # report and stop (A1)
                print(f"CDS request failed for {target.name}: {type(exc).__name__}: {exc}")
                sys.exit(2)
            magic = target.read_bytes()[:4]
            ok = (b"GRIB",) if d == ML_DATASET else (b"\x89HDF", b"CDF\x01", b"CDF\x02", b"PK\x03\x04")
            if magic not in ok:
                print(f"STOP: {target.name} starts with {magic!r}, expected {ok}")
                sys.exit(3)
            if magic == b"PK\x03\x04":              # archive: keep as delivered, under an honest name
                target = target.rename(target.with_suffix(".zip"))
            man["files"].append({"file": target.name, "dataset": d, "bytes": target.stat().st_size,
                                 "sha256": sha256(target), "request": r})
            (out_dir / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
            print(f"  saved {target.name}: {target.stat().st_size} B", flush=True)
        tot = sum(f["bytes"] for f in man["files"])
        print(f"\n{set_}: {len(man['files'])} files, {tot / 1e6:.2f} MB; {out_dir.relative_to(PART3)}/MANIFEST.json")


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args[0] if args else "plan"
    per_date = "--per-date" in args
    sets = tuple(a for a in args[1:] if a in SETS) or ("train", "test")
    if mode == "plan":
        plan(sets, per_date)
    elif mode == "download":
        download(sets, per_date)
    else:
        sys.exit("usage: p3_multiday_download.py plan|download [--per-date] [train|test]")
