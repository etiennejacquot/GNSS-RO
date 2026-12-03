"""Part 2: event-selection rule, fixed and run BEFORE any ERA5 data was downloaded or seen.

Rule:
  Candidates: the 5 COSMIC-2 occultations analysed in Part 1 (all passed Part 1 QC).
  1. Primary key: |t_mid - nearest whole UTC hour|, t_mid = (start_time + stop_time) / 2.
     Rationale: ERA5 is stored hourly; this minimises the time interpolation, the only collocation error
     that can be controlled before looking at the data. No agreement statistic (with ERA5 or CDAAC) is used.
  2. Tie-break (|difference| < 60 s): lowest MSL_alt minimum (deepest penetration).
The ranking is computed under both time conventions: start_time/stop_time as GPS seconds (GPS - UTC = 18 s,
data-indicated in Part 1, still an open question there) and as if they were already UTC.

Usage (from part2/): ../.venv/bin/python -I src/select_event.py
Output: results/compare_event_selection.csv
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "part1" / "data" / "raw" / "cosmic2_nrt_2024_001"
CANDIDATES = ["C2E1.2024.001.00.01.G11", "C2E2.2024.001.00.00.R15", "C2E5.2024.001.00.00.G05",
              "C2E5.2024.001.00.03.G08", "C2E6.2024.001.00.00.R12"]  # Part 1 selection (part1/results)
GPS_EPOCH_UNIX = 315964800.0   # 1980-01-06T00:00:00Z
GPS_MINUS_UTC_S = 18.0         # leap seconds in 2024; matches the 18 s offset found in Part 1
TIE_S = 60.0


def event_file(stamp: str) -> Path:
    files = glob.glob(str(RAW / f"atmPrf_{stamp}_*"))
    if len(files) != 1:
        raise FileNotFoundError(f"{stamp}: expected 1 file, found {len(files)}")
    return Path(files[0])


def seconds_to_nearest_hour(unix_s: float) -> float:
    """Signed seconds from the nearest whole hour (negative = before it)."""
    return float(unix_s - 3600.0 * np.round(unix_s / 3600.0))


def table() -> pd.DataFrame:
    rows = []
    for s in CANDIDATES:
        with xr.open_dataset(event_file(s)) as d:
            t0, t1 = float(d.attrs["start_time"]), float(d.attrs["stop_time"])
            zmin = float(np.nanmin(d["MSL_alt"].values))
            lat, lon = float(d.attrs["lat"]), float(d.attrs["lon"])
        mid_gps = 0.5 * (t0 + t1)
        mid_utc = mid_gps + GPS_EPOCH_UNIX - GPS_MINUS_UTC_S
        mid_if_utc = mid_gps + GPS_EPOCH_UNIX
        rows.append({"fileStamp": s, "lat": lat, "lon": lon,
                     "t_mid_utc": pd.to_datetime(mid_utc, unit="s").isoformat(),
                     "duration_s": t1 - t0,
                     "dt_hour_s_gps_convention": seconds_to_nearest_hour(mid_utc),
                     "dt_hour_s_utc_convention": seconds_to_nearest_hour(mid_if_utc),
                     "MSL_alt_min_km": zmin})
    df = pd.DataFrame(rows)
    for conv in ("gps", "utc"):
        key = df[f"dt_hour_s_{conv}_convention"].abs()
        best = key.min()
        tied = df[key - best < TIE_S]
        winner = tied.sort_values("MSL_alt_min_km").iloc[0]["fileStamp"]
        df[f"rank_{conv}"] = key.rank(method="first").astype(int)
        df[f"selected_{conv}"] = df.fileStamp == winner
    return df


def main():
    df = table()
    out = Path("results/compare_event_selection.csv")
    df.to_csv(out, index=False, float_format="%.3f")
    print(df.to_string(index=False))
    sel = df[df.selected_gps].fileStamp.tolist()
    same = df.selected_gps.equals(df.selected_utc)
    print(f"\nselected: {sel[0]} (same under both time conventions: {same})")


if __name__ == "__main__":
    main()
