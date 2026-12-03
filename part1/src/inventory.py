"""Build an inventory of downloaded atmPrf files and apply the pre-declared selection rule.

Everything reported here is read from the files themselves (variables, attributes, filenames).

Selection rule (fixed before any inversion):
  1. keep profiles with global attribute bad == '0' (passed CDAAC QC);
  2. require valid Bend_ang and Ref samples with Impact_height reaching >= 60 km and
     Ref reaching down to <= 2 km MSL (sufficient vertical coverage);
  3. pick 5 profiles spread in latitude: sort candidates by latitude, split into 5 equal-count
     groups, and from each group take the earliest start_time;
  4. if the 5 picks do not include both rising and setting occultations, replace the pick of the
     group with the most candidates by that group's earliest profile of the missing type.
Usage: ../.venv/bin/python -I src/inventory.py data/raw/cosmic2_nrt_2024_001
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

GPS_EPOCH = dt.datetime(1980, 1, 6)
GPS_MINUS_UTC_2024 = 18  # leap seconds (IERS; valid since 2017-01-01)
FILL = -999.0


def _valid(x: np.ndarray) -> np.ndarray:
    x = np.ma.filled(x, np.nan).astype(float)
    return np.isfinite(x) & (x != FILL)


def describe(path: Path) -> dict:
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        g = {k: ds.getncattr(k) for k in ds.ncattrs()}
        v = {k: ds.variables[k][:] for k in ("MSL_alt", "Ref", "Bend_ang", "Impact_height")}
    ok_ref = _valid(v["Ref"]) & _valid(v["MSL_alt"])
    ok_ba = _valid(v["Bend_ang"]) & _valid(v["Impact_height"])
    # filename: atmPrf_IIII.YYYY.DDD.HH.MM.GGG_SSSS.VVVV_nc
    stem = path.name[len("atmPrf_"):-len("_nc")]
    ident, sub_ver = stem.rsplit("_", 1)
    leo, yyyy, ddd, hh, mm, gnss = ident.split(".")
    start_utc = GPS_EPOCH + dt.timedelta(seconds=float(g["start_time"]) - GPS_MINUS_UTC_2024)
    attr_time = dt.datetime(int(g["year"]), int(g["month"]), int(g["day"]), int(g["hour"]),
                            int(g["minute"])) + dt.timedelta(seconds=float(g["second"]))
    return {
        "file": path.name, "fileStamp": g["fileStamp"], "leo": leo,
        "gnss": gnss, "gnss_system": {"G": "GPS", "R": "GLONASS"}.get(gnss[0], gnss[0]),
        "file_time": f"{yyyy}-DOY{ddd} {hh}:{mm}",
        "start_utc_from_gps_s": start_utc.isoformat(timespec="seconds"),
        "attr_time_utc?": attr_time.isoformat(timespec="seconds"),
        "lat": round(float(g["lat"]), 3), "lon": round(float(g["lon"]), 3),
        "irs": int(g["irs"]), "setting_or_rising": {1: "setting", -1: "rising"}.get(int(g["irs"]), "?"),
        "bad": str(g["bad"]).strip(), "errstr": str(g["errstr"]).strip(),
        "n_samples": int(v["MSL_alt"].size),
        "n_valid_Ref": int(ok_ref.sum()), "n_valid_Bend_ang": int(ok_ba.sum()),
        "MSL_alt_min_km": round(float(v["MSL_alt"][ok_ref].min()), 3) if ok_ref.any() else np.nan,
        "MSL_alt_max_km": round(float(v["MSL_alt"][ok_ref].max()), 3) if ok_ref.any() else np.nan,
        "Impact_height_min_km": round(float(v["Impact_height"][ok_ba].min()), 3) if ok_ba.any() else np.nan,
        "Impact_height_max_km": round(float(v["Impact_height"][ok_ba].max()), 3) if ok_ba.any() else np.nan,
        "subtype.version": sub_ver, "inverter": g.get("inverter"), "parmsfile": g.get("parmsfile"),
        "center": g.get("center"), "rfict_km": float(g["rfict"]), "rgeoid_km": float(g["rgeoid"]),
        "start_time_gps_s": float(g["start_time"]),
    }


TEXT_COLUMNS = {"subtype.version": str, "bad": str, "errstr": str, "fileStamp": str, "gnss": str}


def load_inventory(path: str = "results/dataset_inventory.csv") -> pd.DataFrame:
    """Read an inventory CSV keeping identifier columns as text.

    Without the explicit dtype, pandas parses the processing version '0001.0001' as the float 1.0001.
    """
    return pd.read_csv(path, dtype=TEXT_COLUMNS, keep_default_na=False)


def select(inv: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    c = inv[(inv["bad"] == "0") & (inv["Impact_height_max_km"] >= 60) & (inv["MSL_alt_min_km"] <= 2)]
    c = c.sort_values("lat").reset_index(drop=True)
    groups = np.array_split(c.index.to_numpy(), n)
    picks = [c.loc[g].sort_values("start_time_gps_s").index[0] for g in groups]
    types = set(c.loc[picks, "setting_or_rising"])
    for missing in ("rising", "setting"):
        if missing not in types:
            gi = int(np.argmax([len(g) for g in groups]))
            alt = c.loc[groups[gi]]
            alt = alt[alt["setting_or_rising"] == missing].sort_values("start_time_gps_s")
            if len(alt):
                picks[gi] = alt.index[0]
    return c, c.loc[picks].sort_values("lat")


def main(rawdir: str) -> None:
    rawdir = Path(rawdir)
    manifest = json.loads((rawdir / "MANIFEST.json").read_text())
    sha = {f["file"]: f["sha256"] for f in manifest["files"]}
    inv = pd.DataFrame([describe(p) for p in sorted(rawdir.glob("atmPrf_*_nc"))])
    inv["sha256"] = inv["file"].map(sha)
    inv["source_url"] = manifest["source_url"]
    Path("results").mkdir(exist_ok=True)
    inv.to_csv("results/inventory_all_profiles.csv", index=False)
    cand, sel = select(inv)
    sel.to_csv("results/dataset_inventory.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(f"files: {len(inv)} | bad=='0': {(inv['bad'] == '0').sum()} | candidates after coverage rule: {len(cand)}")
    print("bad flags:", inv["bad"].value_counts().to_dict())
    print("errstr (bad profiles):", inv.loc[inv["bad"] != "0", "errstr"].value_counts().to_dict())
    print("time span (start_utc):", inv["start_utc_from_gps_s"].min(), "->", inv["start_utc_from_gps_s"].max())
    print("lat range:", inv["lat"].min(), inv["lat"].max(), "| rising/setting:", inv["setting_or_rising"].value_counts().to_dict())
    print("subtype.version:", inv["subtype.version"].value_counts().to_dict(), "| inverter:", inv["inverter"].unique(), "| parmsfile:", inv["parmsfile"].unique())
    print("\nSELECTED:")
    print(sel[["fileStamp", "start_utc_from_gps_s", "attr_time_utc?", "lat", "lon", "setting_or_rising", "gnss_system", "bad",
               "MSL_alt_min_km", "MSL_alt_max_km", "Impact_height_max_km", "n_valid_Ref", "n_valid_Bend_ang"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
