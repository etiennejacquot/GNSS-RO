"""Part 2: download the ERA5 fields for the selected occultation.

Domain:
  A ray with tangent height z_t reaches the ERA5 top (1 hPa, ~48 km) at a straight-line distance
  L = sqrt((R + 48)^2 - (R + z_t)^2) <= sqrt((R + 48)^2 - R^2) = 784 km from its tangent point.
  A margin of 150 km covers ray bending (<= ~0.03 rad adds <= ~100 km) and the interpolation stencil.
  The box covers a circle of radius 934 km around every tangent point below 48 km, independent of the
  occultation azimuth, snapped outward to the 0.25 deg grid. Above 1 hPa ERA5 has no data at all.

Hours: 2023-12-31 22, 23 UTC and 2024-01-01 00, 01, 02 UTC (two requests per product: the year changes).
Variables (names and units from the ECMWF "ERA5: data documentation", Tables 1, 2, 9):
  pressure levels: temperature [K], specific_humidity [kg kg-1], geopotential [m2 s-2]; all 37 levels.
  single levels: surface_pressure [Pa], geopotential (surface) [m2 s-2], 2m_temperature [K],
                   2m_dewpoint_temperature [K], land_sea_mask [0-1].

Credentials: the cdsapi client reads its own configuration file. This script never opens, prints or logs
it. If the CDS refuses a request, the error is printed and the script stops.

Usage (from part2/):
  ../.venv/bin/python -I src/era5_download.py plan # print requests + size estimate, no network
  ../.venv/bin/python -I src/era5_download.py download # disk check, then download
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

EVENT = "C2E1.2024.001.00.01.G11"         # results/compare_event_selection.csv (pre-registered)
AREA = [-8.75, 138.25, -26.0, 158.75]      # [N, W, S, E], deg; derivation: domain_for_event()
LEVELS = ["1", "2", "3", "5", "7", "10", "20", "30", "50", "70", "100", "125", "150", "175", "200",
          "225", "250", "300", "350", "400", "450", "500", "550", "600", "650", "700", "750", "775",
          "800", "825", "850", "875", "900", "925", "950", "975", "1000"]
DATES = [("2023", "12", "31", ["22:00", "23:00"]), ("2024", "01", "01", ["00:00", "01:00", "02:00"])]
PL_VARS = ["temperature", "specific_humidity", "geopotential"]
SL_VARS = ["surface_pressure", "geopotential", "2m_temperature", "2m_dewpoint_temperature", "land_sea_mask"]
OUTDIR = Path("data/raw/era5_plev")
MIN_FREE_GIB = 12.0
BUDGET_MB = 200.0

R_IFS_KM = 6371.229     # IFS sphere (ERA5 data documentation)
Z_TOP_KM = 48.0         # approximate height of 1 hPa (sizing only)
MARGIN_KM = 150.0
KM_PER_DEG = 111.195    # 2*pi*6371/360, sizing only


def domain_for_event(lat, lon, msl_alt, z_top=Z_TOP_KM, margin=MARGIN_KM, R=R_IFS_KM, step=0.25):
    """[N, W, S, E] covering a circle of radius L(z_top)+margin around every tangent point with z <= z_top."""
    lat, lon, z = (np.asarray(v, float) for v in (lat, lon, msl_alt))
    m = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(z) & (z <= z_top)
    if np.ptp(lon[m]) > 180:
        raise ValueError("tangent track crosses the dateline; not handled")
    rad = np.sqrt((R + z_top) ** 2 - R ** 2) + margin
    dlat = rad / KM_PER_DEG
    N = np.ceil((lat[m].max() + dlat) / step) * step
    S = np.floor((lat[m].min() - dlat) / step) * step
    if N > 90 or S < -90:
        raise ValueError("domain reaches a pole; not handled")
    dlon = rad / (KM_PER_DEG * np.cos(np.radians(max(abs(N), abs(S)))))
    W = np.floor((lon[m].min() - dlon) / step) * step
    E = np.ceil((lon[m].max() + dlon) / step) * step
    return [float(N), float(W), float(S), float(E)]


def requests() -> list[tuple[str, dict, Path]]:
    out = []
    for y, mo, d, times in DATES:
        base = {"product_type": ["reanalysis"], "year": [y], "month": [mo], "day": [d], "time": times,
                "data_format": "netcdf", "area": AREA}
        out.append(("reanalysis-era5-pressure-levels", {**base, "variable": PL_VARS, "pressure_level": LEVELS},
                    OUTDIR / f"era5_pl_{y}{mo}{d}.nc"))
        out.append(("reanalysis-era5-single-levels", {**base, "variable": SL_VARS},
                    OUTDIR / f"era5_sl_{y}{mo}{d}.nc"))
    return out


def size_estimate_mb() -> dict:
    """Upper bound: uncompressed float32 (the new-CDS netCDF4 is internally compressed)."""
    N, W, S, E = AREA
    npts = (round((N - S) / 0.25) + 1) * (round((E - W) / 0.25) + 1)
    nh = sum(len(t) for *_, t in DATES)
    pl = npts * len(LEVELS) * len(PL_VARS) * nh * 4 / 1e6
    sl = npts * len(SL_VARS) * nh * 4 / 1e6
    return {"grid_points": npts, "hours": nh, "pl_MB": pl, "sl_MB": sl, "total_MB": pl + sl}


def free_gib(path=".") -> float:
    return shutil.disk_usage(path).free / 2 ** 30


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(mode: str):
    est = size_estimate_mb()
    reqs = requests()
    Path("results").mkdir(exist_ok=True)
    with open("results/era5_requests.json", "w") as f:
        json.dump({"event": EVENT, "area_NWSE": AREA, "estimate": est,
                   "requests": [{"dataset": d, "request": r, "target": str(t)} for d, r, t in reqs]}, f, indent=1)
    print(f"event {EVENT}, area [N,W,S,E] = {AREA}")
    print(f"estimate (uncompressed float32 upper bound): {est}")
    for d, r, t in reqs:
        print(f"  {d} -> {t}: {r['year']}-{r['month']}-{r['day']} {r['time']}, {r['variable']}")
    if mode == "plan":
        return
    fg = free_gib()
    print(f"free disk: {fg:.1f} GiB")
    if fg < MIN_FREE_GIB:
        sys.exit(f"STOP: free disk {fg:.1f} GiB < {MIN_FREE_GIB} GiB")
    if est["total_MB"] > BUDGET_MB:
        sys.exit(f"STOP: estimate {est['total_MB']:.1f} MB > {BUDGET_MB} MB")
    import cdsapi  # imported only here: 'plan' mode needs no network client
    OUTDIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    manifest = []
    for d, r, t in reqs:
        if t.exists():
            sys.exit(f"STOP: {t} exists; raw data is never overwritten")
        try:
            client.retrieve(d, r, str(t))
        except Exception as exc:  # report the CDS error and stop (A1)
            sys.exit(f"STOP: CDS request for {t} failed: {type(exc).__name__}: {exc}")
        with open(t, "rb") as f:
            magic = f.read(4)
        manifest.append({"file": t.name, "dataset": d, "bytes": t.stat().st_size, "sha256": sha256(t),
                         "magic": magic.hex()})
        print(f"  saved {t} ({t.stat().st_size} B)")
    with open(OUTDIR / "MANIFEST.json", "w") as f:
        json.dump({"event": EVENT, "files": manifest}, f, indent=1)
    tot = sum(m["bytes"] for m in manifest)
    print(f"total downloaded: {tot} B = {tot / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "plan")
