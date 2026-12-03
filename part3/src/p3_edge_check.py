"""Part 3 check fixed in: on the stored G11 L137 plane (|s| <= 1250 km), cutting the field at |s| = 880 km changes alpha by <= 1e-5 (relative), z_t <= 45 km.

Usage (from part3/): ../.venv/bin/python -I src/p3_edge_check.py > results/p3_edge_check_stdout.txt
Output: results/p3_edge_check.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402

LIMIT = 1e-5


def main():
    pl = xr.open_dataset(K.PART2 / "data/processed/plane_G11_L137.nc").load()
    zt = K.SE.ray_grid()
    a = K.RT.trace_plane(K.RT.Field2D.from_plane(pl), zt)
    b = K.RT.trace_plane(K.RT.Field2D.from_plane(pl, s_max=880.0), zt)
    ok = np.isfinite(a["alpha"]) & np.isfinite(b["alpha"])
    rel = np.abs(b["alpha"] / a["alpha"] - 1.0)
    rows = []
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 45), (45, 60), (60, 118)):
        m = ok & (zt >= lo) & (zt < hi)
        rows.append({"z_t_band_km": f"{lo}-{hi}", "n_rays": int(m.sum()), "max_rel_dalpha": float(rel[m].max())})
    df = pd.DataFrame(rows)
    df.to_csv(K.RES / "p3_edge_check.csv", index=False, float_format="%.3e")
    worst = float(rel[ok & (zt <= 45.0)].max())
    print(df.to_string(index=False))
    print(f"max relative change z_t <= 45 km: {worst:.3e} (limit {LIMIT:.0e}) -> {'PASS' if worst <= LIMIT else 'FAIL'}")
    return 0 if worst <= LIMIT else 1


if __name__ == "__main__":
    sys.exit(main())
