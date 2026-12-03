"""Part 2: ERA5 native model levels (L137) as a level source for the 2D field.

Inputs (never modified): data/raw/era5_model_levels/era5_ml_{tq,zlnsp}_<hour>.grib (GRIB2, read with ecCodes) and
MANIFEST.json; the single-level files.

Hybrid vertical coordinate:
    p_half = a + b * sp, sp = exp(lnsp) half levels k+1/2, k = 0..137 (0: top, p = 0; 137: surface)
    p_ml = (p_half_above + p_half_below) / 2 the page's "pressure on model levels"
Level 1 is the top full level, 137 the lowest (page). a, b come from the GRIB `pv` array.

Geopotential (the page's script compute_geopotential_on_ml.py; integrate upward from the surface geopotential):
    Phi_{k-1/2} = Phi_{k+1/2} + R_d T_v,k ln(p_{k+1/2} / p_{k-1/2}) (half levels)
    Phi_k = Phi_{k+1/2} + alpha_k R_d T_v,k,
    alpha_k = 1 - p_{k-1/2} / (p_{k+1/2} - p_{k-1/2}) ln(p_{k+1/2} / p_{k-1/2}), alpha_1 = ln 2.
Physics: the half-level step is the exact hydrostatic thickness (dPhi = -R_d T_v d ln p) of a layer of constant T_v.
Inside such a layer Phi is linear in ln p, so Phi_k is the geopotential where ln p = ln p_{k+1/2} - alpha_k. 
pairs Phi_k with that pressure, p*_k (option iii, baseline); the arithmetic mean p_ml (option i) differs from it by
about delta^2/24 in ln p (delta = layer ln-pressure thickness) and is a sensitivity. At k = 1, p* = p_half_1 / 2 = p_ml.
The page calls its procedure "an approximation to the calculation performed in the IFS (which also takes account of
the effects of cloud ice and water and rain and snow)"; the IFS text itself was not readable
(UNVERIFIED). T_v uses this project's constants (era5_refractivity: R_d = 287.0597, R_v/R_d - 1 = 0.6078), not the
script's 287.06 and 0.609133.

Units: pressures in hPa (era5_refractivity guards), geopotential height h = Phi/g0 in km, T in K, q in kg/kg.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import collocate as C
import era5_refractivity as er

ML_DIR = Path("data/raw/era5_model_levels")
L137_CSV = Path("the project notes")
NLEV = 137
HOURS = ("20231231T23", "20240101T00")
EXPECTED_UNITS = {"t": "K", "q": "kg kg**-1", "z": "m**2 s**-2", "lnsp": "Numeric"}


# ------------------------------------------------------------------------------------------ reading
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_manifest(raw_dir=ML_DIR) -> list[dict]:
    """T12: every MANIFEST entry matches its file (bytes, SHA-256). Raises on any mismatch."""
    raw_dir = Path(raw_dir)
    man = json.loads((raw_dir / "MANIFEST.json").read_text())
    out = []
    for e in man["files"]:
        p = raw_dir / e["file"]
        got = {"file": e["file"], "bytes": p.stat().st_size, "sha256": sha256(p)}
        if got["bytes"] != e["bytes"] or got["sha256"] != e["sha256"]:
            raise ValueError(f"{e['file']} does not match MANIFEST.json")
        out.append({**got, "manifest_ok": True})
    return out


def read_grib(path) -> list[dict]:
    """All messages of a GRIB file: metadata, values [lat ascending, lon ascending], grid and pv."""
    import eccodes as ec
    msgs = []
    with open(path, "rb") as fh:
        while (g := ec.codes_grib_new_from_file(fh)) is not None:
            try:
                k = {x: ec.codes_get(g, x) for x in ("shortName", "units", "typeOfLevel", "level", "edition",
                                                     "validityDate", "validityTime", "dataDate", "dataTime",
                                                     "stepRange", "Ni", "Nj", "bitsPerValue", "gridType")}
                lat = ec.codes_get_array(g, "latitudes").reshape(k["Nj"], k["Ni"])
                lon = ec.codes_get_array(g, "longitudes").reshape(k["Nj"], k["Ni"])
                val = ec.codes_get_values(g).reshape(k["Nj"], k["Ni"])
                k["pv"] = ec.codes_get_array(g, "pv") if ec.codes_get(g, "PVPresent") else None
            finally:
                ec.codes_release(g)
            if not (np.allclose(lat, lat[:, :1]) and np.allclose(lon, lon[:1, :])):
                raise ValueError(f"{path}: not a regular lat/lon grid")
            la, lo = lat[:, 0], lon[0, :]
            oi, oj = np.argsort(la), np.argsort(lo)
            k.update(lat=la[oi], lon=lo[oj], values=val[np.ix_(oi, oj)])
            msgs.append(k)
    return msgs


def _valid_time(m) -> np.datetime64:
    d, t = str(m["validityDate"]), int(m["validityTime"])
    return np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}T{t // 100:02d}:{t % 100:02d}:00", "ns")


def load_model_levels(raw_dir=ML_DIR, hours=HOURS) -> tuple[xr.Dataset, dict]:
    """t, q [valid_time, level 1..137, latitude, longitude], z_sfc, lnsp [valid_time, lat, lon]; a [Pa], b from `pv`.
    Checks units, level completeness, hybrid level type, analysis step 0 and identical grids/pv in every message.
    hours: file tags.
    Returns the dataset and an inventory dict (for results/model_levels_check.json)."""
    raw_dir = Path(raw_dir)
    t_all, q_all, z_all, l_all, times, inv = [], [], [], [], [], []
    lat = lon = pv = None
    for tag in hours:
        tq = read_grib(raw_dir / f"era5_ml_tq_{tag}.grib")
        zl = read_grib(raw_dir / f"era5_ml_zlnsp_{tag}.grib")
        vt = {_valid_time(m) for m in tq + zl}
        if len(vt) != 1:
            raise ValueError(f"{tag}: mixed valid times {vt}")
        fields = {"t": {}, "q": {}, "z": {}, "lnsp": {}}
        for m in tq + zl:
            sn = m["shortName"]
            if sn not in fields:
                raise ValueError(f"unexpected parameter {sn}")
            if m["units"] != EXPECTED_UNITS[sn]:
                raise ValueError(f"{sn}: units {m['units']!r}, expected {EXPECTED_UNITS[sn]!r}")
            if m["typeOfLevel"] != "hybrid" or str(m["stepRange"]) != "0" or m["gridType"] != "regular_ll":
                raise ValueError(f"{sn}: level type / step / grid not as requested")
            if m["level"] in fields[sn]:
                raise ValueError(f"{sn}: duplicate level {m['level']}")
            if lat is None:
                lat, lon, pv = m["lat"], m["lon"], m["pv"]
            if not (np.array_equal(m["lat"], lat) and np.array_equal(m["lon"], lon) and np.array_equal(m["pv"], pv)):
                raise ValueError("grids or pv differ between messages")
            fields[sn][m["level"]] = m["values"]
        for sn in ("t", "q"):
            if sorted(fields[sn]) != list(range(1, NLEV + 1)):
                raise ValueError(f"{sn}: levels not 1..{NLEV}")
        for sn in ("z", "lnsp"):
            if sorted(fields[sn]) != [1]:
                raise ValueError(f"{sn}: expected level 1 only")
        t_all.append(np.stack([fields["t"][k] for k in range(1, NLEV + 1)]))
        q_all.append(np.stack([fields["q"][k] for k in range(1, NLEV + 1)]))
        z_all.append(fields["z"][1])
        l_all.append(fields["lnsp"][1])
        times.append(vt.pop())
        inv.append({"hour": tag, "valid_time": str(times[-1]), "n_messages": len(tq) + len(zl),
                    "bitsPerValue": sorted({m["bitsPerValue"] for m in tq + zl}),
                    "edition": sorted({m["edition"] for m in tq + zl})})
    npv = len(pv)
    if npv != 2 * (NLEV + 1):
        raise ValueError(f"pv has {npv} values, expected {2 * (NLEV + 1)}")
    ds = xr.Dataset(
        {"t": (("valid_time", "level", "latitude", "longitude"), np.stack(t_all)),
         "q": (("valid_time", "level", "latitude", "longitude"), np.stack(q_all)),
         "z_sfc": (("valid_time", "latitude", "longitude"), np.stack(z_all)),
         "lnsp": (("valid_time", "latitude", "longitude"), np.stack(l_all))},
        coords={"valid_time": np.array(times), "level": np.arange(1, NLEV + 1), "latitude": lat, "longitude": lon},
        attrs={"source": str(raw_dir), "units": "t K; q kg/kg; z_sfc m2 s-2; lnsp ln(Pa)"})
    ds = ds.sortby("valid_time")
    if np.any(np.diff(ds.valid_time.values).astype("timedelta64[s]").astype(float) != 3600.0):
        raise ValueError("ERA5 times must be consecutive hours")
    ab = {"a_Pa": np.asarray(pv[:NLEV + 1], float), "b": np.asarray(pv[NLEV + 1:], float)}
    return ds, {"hours": inv, "ab": ab}


def l137_table(path=L137_CSV) -> dict:
    t = pd.read_csv(path, comment="#")
    return {"a_Pa": t.a_Pa.values.astype(float), "b": t.b.values.astype(float), "pf_hPa": t.pf_hPa.values}


# ------------------------------------------------------------------------------------ hybrid levels
def half_level_pressure(a_pa, b, ps_hpa):
    """p_half [hPa], shape [138, *ps.shape]: index 0 = top (p = 0), index 137 = surface (p = ps)."""
    ps = np.asarray(ps_hpa, float)
    sh = (-1,) + (1,) * ps.ndim
    return np.asarray(a_pa, float).reshape(sh) / 100.0 + np.asarray(b, float).reshape(sh) * ps[None]


def alpha_coefficients(ph):
    """alpha_k [137, ...] for full levels k = 1..137 (array index k-1 between half levels k-1 and k)."""
    above, below = ph[:-1], ph[1:]
    out = np.empty(below.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = 1.0 - above[1:] / (below[1:] - above[1:]) * np.log(below[1:] / above[1:])
    out[0] = np.log(2.0)
    return out


def full_level_pressure(ph, pairing="iii"):
    """Full-level pressure [hPa] paired with Phi_k: 'iii' ln p* = ln p_{k+1/2} - alpha_k (baseline);
    'i' arithmetic mean of the two half levels."""
    if pairing == "iii":
        return ph[1:] * np.exp(-alpha_coefficients(ph))
    if pairing == "i":
        return 0.5 * (ph[1:] + ph[:-1])
    raise ValueError(pairing)


def geopotential_levels(T, q, ph, phi_s):
    """Hydrostatic integration upward from the surface. T, q [137, ...] (index 0 = level 1, top); ph [138, ...] hPa;
    phi_s [...] m2 s-2. Returns (Phi_half [138, ...] with index 0 = NaN (p = 0), Phi_full [137, ...]) in m2 s-2."""
    RTv = er.R_D * er.virtual_temperature(T, q)
    with np.errstate(divide="ignore"):
        dlnp = np.log(ph[1:] / ph[:-1])                     # [137]; index 0 is infinite (top half level at p = 0)
    inc = RTv[1:] * dlnp[1:]                                # thickness of layers 2..137
    phi_half = np.empty(ph.shape)
    phi_half[-1] = phi_s
    phi_half[1:-1] = phi_s[None] + np.cumsum(inc[::-1], axis=0)[::-1]
    phi_half[0] = np.nan
    phi_full = phi_half[1:] + alpha_coefficients(ph) * RTv
    return phi_half, phi_full


def geopotential_at_pressure(p_target_hpa, T, q, ph, phi_half):
    """Phi at pressures p_target (1D) from the half-level profile, Phi linear in ln p inside each layer. T, q [137, ...], ph, phi_half [138, ...].
    Returns [len(p_target), ...]; NaN where p_target >= ps (below ground)."""
    RTv = er.R_D * er.virtual_temperature(T, q)
    out = np.full((len(p_target_hpa),) + ph.shape[1:], np.nan)
    for n, pt in enumerate(p_target_hpa):
        # layer (full-level array index) i with ph[i] <= pt < ph[i+1]: i = number of half levels 1..137 with ph <= pt
        i = (ph[1:] <= pt).sum(axis=0)
        ok = i <= NLEV - 1                                  # i = 137 means pt >= ps (below ground)
        ii = np.minimum(i, NLEV - 1)
        below = np.take_along_axis(ph, (ii + 1)[None], 0)[0]
        phb = np.take_along_axis(phi_half, (ii + 1)[None], 0)[0]
        rt = np.take_along_axis(RTv, ii[None], 0)[0]
        out[n] = np.where(ok, phb + rt * np.log(below / pt), np.nan)
    return out


# ------------------------------------------------------------------------------- level source
def p_of_ps_factory(a_pa, b, pairing="iii", levels=None):
    """Function ps [hPa, shape S] -> full-level pressure [L, *S] for the level source (``horizontal_columns``)."""
    sel = np.arange(NLEV) if levels is None else np.asarray(levels) - 1

    def p_of_ps(ps):
        return full_level_pressure(half_level_pressure(a_pa, b, ps), pairing)[sel]
    return p_of_ps


def derived_fields_ml(ds_ml, ab, ds_sl, pairing="iii", kmin=1, coeffs="SW53"):
    """Model-level F dict for ``atmosphere2d.build_plane`` (same keys as ``collocate.derived_fields`` for h, T, q, ps,
    hs, Ts, qs; pressure via ``p_of_ps``). ds_sl: the dataset (t2m, d2m at the same hours and grid). kmin > 1 keeps
    levels kmin..137 only. Geopotential is always integrated over all 137
    levels (truncation removes nodes, not the hydrostatic integral)."""
    if not (np.array_equal(ds_ml.latitude.values, ds_sl.latitude.values)
            and np.array_equal(ds_ml.longitude.values, ds_sl.longitude.values)
            and np.array_equal(ds_ml.valid_time.values, ds_sl.valid_time.values)):
        raise ValueError("model-level and single-level grids/times differ")
    T = ds_ml.t.values.astype(float)                        # [time, level, lat, lon]
    q = ds_ml.q.values.astype(float)
    ps = np.exp(ds_ml.lnsp.values.astype(float)) / 100.0    # Pa -> hPa
    phi_s = ds_ml.z_sfc.values.astype(float)
    Tm, qm = np.moveaxis(T, 1, 0), np.moveaxis(q, 1, 0)     # [level, time, lat, lon]
    ph = half_level_pressure(ab["a_Pa"], ab["b"], ps)
    _, phi_full = geopotential_levels(Tm, qm, ph, phi_s)
    lev = np.arange(kmin, NLEV + 1)
    sel = lev - 1
    T2 = ds_sl.t2m.values.astype(float)
    es = er.saturation_vapour_pressure(ds_sl.d2m.values.astype(float))
    return {"h": er.geopotential_height_km(np.moveaxis(phi_full, 0, 1))[:, sel], "T": T[:, sel], "q": q[:, sel],
            "p_of_ps": p_of_ps_factory(ab["a_Pa"], ab["b"], pairing, lev), "ps": ps,
            "hs": er.geopotential_height_km(phi_s), "Ts": T2, "qs": er.specific_humidity(es, ps),
            "levels": lev, "pairing": pairing, "coeffs": coeffs,
            "p_full": np.moveaxis(full_level_pressure(ph, pairing), 0, 1)[:, sel]}


def plev_at_model_level_hours(ds_plev, ds_ml):
    """The dataset (5 hours) restricted to the model-level hours (exact time match, raises otherwise)."""
    return ds_plev.sel(valid_time=ds_ml.valid_time.values)


def load_single_levels(raw_dir) -> xr.Dataset:
    """Single-level netCDF files era5_sl_*.nc only: concatenated in
    time, latitude ascending, units checked as in collocate.load_era5; z renamed zs. Provides t2m, d2m for
    derived_fields_ml."""
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob("era5_sl_*.nc"))
    if not files:
        raise FileNotFoundError(f"no era5_sl_*.nc in {raw_dir}")
    sl = xr.concat([xr.open_dataset(p) for p in files], dim="valid_time")
    for v, u in {"sp": "Pa", "z": "m**2 s**-2", "t2m": "K", "d2m": "K"}.items():
        if sl[v].attrs.get("units") != u:
            raise ValueError(f"{v}: units {sl[v].attrs.get('units')!r}, expected {u!r}")
    sl = sl.rename({"z": "zs"}).sortby("latitude").sortby("valid_time")
    if np.any(np.diff(sl.valid_time.values).astype("timedelta64[s]").astype(float) != 3600.0):
        raise ValueError("ERA5 times must be consecutive hours")
    return sl


def load_all(pairing="iii", kmin=1, ml_dir=ML_DIR, plev_dir=Path("data/raw/era5_plev"), hours=HOURS, sl_dir=None):
    """Convenience: (ds_ml, F_ml, ds_plev at the model-level hours, inventory). sl_dir: read the surface fields from
    single-level files only (load_single_levels) instead of the dataset."""
    ds_ml, inv = load_model_levels(ml_dir, hours)
    ds_sl = C.load_era5(plev_dir) if sl_dir is None else load_single_levels(sl_dir)
    ds_plev = plev_at_model_level_hours(ds_sl, ds_ml)
    return ds_ml, derived_fields_ml(ds_ml, inv["ab"], ds_plev, pairing, kmin), ds_plev, inv
