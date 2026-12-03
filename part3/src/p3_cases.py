"""Part 3: the case geometries, spatial blocks and folds, and the geometric independence count. Pure geometry: no ERA5 data is read.

Usage (from part3/): ../.venv/bin/python -I src/p3_cases.py > results/p3_cases_stdout.txt
Outputs: results/p3_cases_geometry.csv, results/p3_folds.csv, results/p3_independence_geometry.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402


def main():
    geo = K.case_geometries()
    geo.to_csv(K.RES / "p3_cases_geometry.csv", index=False, float_format="%.10g")
    fo = K.folds(geo)
    fo.to_csv(K.RES / "p3_folds.csv", index=False)
    ind = K.independent_points(geo)
    pts = sorted(set(zip(geo.lat0, geo.lon0)))
    info = {"n_planes": len(geo), "n_reference_points": len(pts), "buffer_km": K.BUFFER_KM,
            "n_independent_footprints": len(ind), "independent_points": [list(p) for p in ind],
            "planes_per_block": geo.block.value_counts().sort_index().to_dict(),
            "fold_roles": fo.groupby(["fold", "role"]).size().unstack(fill_value=0).to_dict(orient="index"),
            "s_half_km_min_max": [float(geo.s_half_km.min()), float(geo.s_half_km.max())],
            "R_ref_km_min_max": [float(geo.R_ref_km.min()), float(geo.R_ref_km.max())]}
    (K.RES / "p3_independence_geometry.json").write_text(json.dumps(info, indent=1) + "\n")
    print(geo.to_string(index=False))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
