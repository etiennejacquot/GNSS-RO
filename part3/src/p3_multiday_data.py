"""Part 3: load one 00 UTC field from the batched ERA5 files, in the form Part 2's builder expects.

The batched model-level GRIB files hold several dates; Part 2's `load_model_levels` reads one file per hour. Here the
messages are read with Part 2's `read_grib` (reused, not copied), grouped by valid time, and checked exactly as
`load_model_levels` checks them (units, hybrid level type, analysis step 0, regular grid, complete levels, identical
grid and pv). The single-level file (netCDF, or a zip of netCDF as delivered) is read like `load_single_levels`.

Part 2's horizontal-to-plane builder interpolates linearly in time between ERA5 hours and needs at least two. A
single field is therefore given as two identical copies, at t0 and t0 + 1 h, and planes are built at t_s = 0, where
the time weights are exactly (1, 0): the plane is the field at t0 only.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import xarray as xr

import p3_common as K

ML, C = K.ML, K.ML.C
RAW = K.PART3 / "data" / "raw"
MD_SETS = {"train": RAW / "era5_multiday_train", "test": RAW / "era5_multiday_test"}


def verify_manifest(raw_dir):
    man = json.loads((Path(raw_dir) / "MANIFEST.json").read_text())
    bad = [f["file"] for f in man["files"] if K.sha256_file(Path(raw_dir) / f["file"]) != f["sha256"]]
    if bad:
        raise ValueError(f"{raw_dir}: files differ from MANIFEST.json: {bad}")
    return man


def _files(raw_dir, date):
    """(tq, zlnsp, sl) paths holding `date` (YYYY-MM-DD): per-date files if present, else the batched set files."""
    raw_dir = Path(raw_dir)
    tag = date.replace("-", "")
    for t in (tag, raw_dir.name.replace("era5_multiday_", "")):
        tq, zl = raw_dir / f"era5_ml_tq_{t}.grib", raw_dir / f"era5_ml_zlnsp_{t}.grib"
        sl = [p for p in (raw_dir / f"era5_sl_{t}.nc", raw_dir / f"era5_sl_{t}.zip") if p.exists()]
        if tq.exists() and zl.exists() and sl:
            return tq, zl, sl[0]
    raise FileNotFoundError(f"no ERA5 files for {date} in {raw_dir}")


def model_levels_at(msgs, vt):
    """Dataset [valid_time(1), level, lat, lon] of t, q, z_sfc, lnsp at valid time vt, checked as load_model_levels."""
    sel = [m for m in msgs if ML._valid_time(m) == vt]
    fields = {"t": {}, "q": {}, "z": {}, "lnsp": {}}
    lat = lon = pv = None
    for m in sel:
        sn = m["shortName"]
        if sn not in fields:
            raise ValueError(f"unexpected parameter {sn}")
        if m["units"] != ML.EXPECTED_UNITS[sn]:
            raise ValueError(f"{sn}: units {m['units']!r}, expected {ML.EXPECTED_UNITS[sn]!r}")
        if m["typeOfLevel"] != "hybrid" or str(m["stepRange"]) != "0" or m["gridType"] != "regular_ll":
            raise ValueError(f"{sn}: level type / step / grid not as requested")
        if m["level"] in fields[sn]:
            raise ValueError(f"{sn}: duplicate level {m['level']} at {vt}")
        if lat is None:
            lat, lon, pv = m["lat"], m["lon"], m["pv"]
        if not (np.array_equal(m["lat"], lat) and np.array_equal(m["lon"], lon) and np.array_equal(m["pv"], pv)):
            raise ValueError("grids or pv differ between messages")
        fields[sn][m["level"]] = m["values"]
    for sn in ("t", "q"):
        if sorted(fields[sn]) != list(range(1, ML.NLEV + 1)):
            raise ValueError(f"{sn}: levels not 1..{ML.NLEV} at {vt}")
    for sn in ("z", "lnsp"):
        if sorted(fields[sn]) != [1]:
            raise ValueError(f"{sn}: expected level 1 only at {vt}")
    if len(pv) != 2 * (ML.NLEV + 1):
        raise ValueError("pv length")
    ds = xr.Dataset(
        {"t": (("valid_time", "level", "latitude", "longitude"),
               np.stack([fields["t"][k] for k in range(1, ML.NLEV + 1)])[None]),
         "q": (("valid_time", "level", "latitude", "longitude"),
               np.stack([fields["q"][k] for k in range(1, ML.NLEV + 1)])[None]),
         "z_sfc": (("valid_time", "latitude", "longitude"), fields["z"][1][None]),
         "lnsp": (("valid_time", "latitude", "longitude"), fields["lnsp"][1][None])},
        coords={"valid_time": np.array([vt]), "level": np.arange(1, ML.NLEV + 1), "latitude": lat, "longitude": lon})
    ab = {"a_Pa": np.asarray(pv[:ML.NLEV + 1], float), "b": np.asarray(pv[ML.NLEV + 1:], float)}
    return ds, ab, len(sel)


def single_levels_at(path, vt):
    """sp, zs, t2m, d2m at vt (latitude ascending, units checked as load_single_levels)."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            parts = [xr.open_dataset(io.BytesIO(z.read(n))).load() for n in z.namelist() if n.endswith(".nc")]
        sl = xr.merge(parts, compat="override")
    else:
        sl = xr.open_dataset(path).load()
    for v, u in {"sp": "Pa", "z": "m**2 s**-2", "t2m": "K", "d2m": "K"}.items():
        if sl[v].attrs.get("units") != u:
            raise ValueError(f"{v}: units {sl[v].attrs.get('units')!r}, expected {u!r}")
    sl = sl.rename({"z": "zs"}).sortby("latitude")
    if vt not in sl.valid_time.values:
        raise ValueError(f"{path.name}: no field at {vt}")
    return sl.sel(valid_time=[vt])


def duplicate_hour(ds):
    """Two identical copies at t0 and t0 + 1 h (Part 2's linear time weights need two hours; t_s = 0 gives (1, 0))."""
    d2 = ds.assign_coords(valid_time=ds.valid_time.values + np.timedelta64(3600, "s"))
    return xr.concat([ds, d2], dim="valid_time")


def load_field(tq, zl, sl, date, hour="00"):
    """(ds_ml, F) for one ERA5 hour from (possibly batched) files; planes are built with K.build(..., hour=0)."""
    vt = np.datetime64(f"{date}T{hour}:00:00", "ns")
    ds1, ab, nmsg = model_levels_at(ML.read_grib(tq) + ML.read_grib(zl), vt)
    if nmsg != 2 * ML.NLEV + 2:
        raise ValueError(f"{date}: {nmsg} messages, expected {2 * ML.NLEV + 2}")
    ds_ml = duplicate_hour(ds1)
    ds_sl = duplicate_hour(single_levels_at(sl, vt))
    ds_plev = ML.plev_at_model_level_hours(ds_sl, ds_ml)
    F = ML.derived_fields_ml(ds_ml, ab, ds_plev, "iii", 1)
    la, lo = ds_ml.latitude.values, ds_ml.longitude.values
    if not (np.isclose(la.max(), K.AREA[0]) and np.isclose(lo.min(), K.AREA[1]) and np.isclose(la.min(), K.AREA[2])
            and np.isclose(lo.max(), K.AREA[3])):
        raise ValueError("ERA5 grid does not span AREA")
    return ds_ml, F


def load_day(set_, date):
    raw = MD_SETS[set_]
    verify_manifest(raw)
    return load_field(*_files(raw, date), date)
