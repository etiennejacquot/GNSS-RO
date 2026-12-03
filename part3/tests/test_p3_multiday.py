"""Part 3 tests: date rule, loader equivalence, block x day folds, hybrid composition, test guard."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import p3_common as K  # noqa: E402
import p3_multiday_data as D  # noqa: E402
import p3_multiday_download as DL  # noqa: E402
import p3_multiday_models as MD  # noqa: E402
import p3_multiday_test as T  # noqa: E402


def test_date_rule():
    tr, te = DL.check_dates()
    assert len(tr) == 16 and len(te) == 4
    assert not set(tr) & set(te) and not (set(tr) | set(te)) & DL.USED_DATES
    assert {d[5:7] for d in te} == {"01", "04", "07", "10"}          # one per season
    assert not set(te) & set(MD.train_dates()) and len(MD.train_dates()) == 17
    for s in ("train", "test"):                                         # batched requests = exactly the dates
        r = DL.requests(s)
        assert r[0][1]["date"].split("/") == DL.dates(s)
        sl = r[2][1]
        assert {f"{sl['year'][0]}-{m}-{d}" for m in sl["month"] for d in sl["day"]} == set(DL.dates(s))


def test_loader_reproduces_stored_july_planes():
    d = K.PART2 / "data/raw/era5_model_levels_2024-07-01"
    ds, F = D.load_field(d / "era5_ml_tq_20240701T00.grib", d / "era5_ml_zlnsp_20240701T00.grib",
                         d / "era5_sl_20240701.nc", "2024-07-01")
    cases = pd.read_csv(K.RES / "p3_cases_test.csv").set_index("case_id")
    geo = K.case_geometries()
    for i in (0, 19, 37):
        g = geo.iloc[i]
        cid = f"test-{g.geometry_id}-20240701T00"
        if not cases.loc[cid, "meta_include"]:
            continue
        assert K.plane_sha256(K.build(ds, F, g, 0)) == cases.loc[cid, "plane_sha256"]


def _fake_pool():
    geo = K.case_geometries()
    rows = []
    for d in MD.train_dates():
        for _, g in geo.iterrows():
            rows.append({"day": d, "geometry_id": g.geometry_id, "block": g.block})
    df = pd.DataFrame(rows)
    df["day_group"] = df.day.map(MD.day_groups())
    return df


def test_folds_disjoint_by_day_and_block():
    df = _fake_pool()
    folds = MD.block_day_folds(df)
    assert len(folds) == 25
    buf = {b: (tr, va) for b, (tr, va) in __import__("p3_models").folds().items()}
    for (b, d), (tr, va) in folds.items():
        assert not set(df.day[tr]) & set(df.day[va])
        assert set(df.block[va]) == {b} and b not in set(df.block[tr])
        assert not set(df.geometry_id[tr]) - buf[b][0]                  # buffer respected
    groups = MD.day_groups()
    assert sorted(set(groups.values())) == list(range(5))
    assert max(np.bincount(list(groups.values()))) - min(np.bincount(list(groups.values()))) <= 1


def test_hybrid_composition_and_phys_failure():
    df = pd.DataFrame({"y_eps_at": [0.02, -0.01, 0.03], "y_phys_own_at": [0.005, np.nan, -0.002],
                       "geometry_id": ["P01"] * 3, "block": ["W"] * 3, "xa_z": [1.0, 1.0, 1.0]})
    e = df.y_phys_own_at.values.copy()
    nofix = ~np.isfinite(e)
    e[nofix] = df.y_eps_at.values[nofix]
    df["y_hyb_at"] = e
    hyb = {"family": "ridge", "fset": "B_own", "hybrid": True}
    assert np.allclose(MD.corrected_error(df, hyb, df.y_hyb_at.values), 0.0)          # perfect residual model
    assert np.allclose(MD.corrected_error(df, hyb, np.zeros(3)), df.y_hyb_at.values)  # zero residual = phys
    assert np.allclose(MD.corrected_error(df, {"family": "phys"}, None), [0.005, -0.01, -0.002])  # failed: uncorrected
    assert np.allclose(MD.corrected_error(df, {"family": "none"}, None), df.y_eps_at.values)
    assert MD.target_col(hyb) == "y_hyb_at" and MD.target_col({"family": "ridge"}) == "y_eps_at"


def test_finish_marks_failed_phys_uncorrected():
    df = pd.DataFrame({"case_id": ["a", "a"], "geometry_id": ["P01", "P01"], "block": ["W", "W"],
                       "xa_z": [1.0, 1.05], "y_eps_at": [0.01, 0.02], "y_phys_own_at": [np.nan, 0.001]})
    out = MD._finish(df, "2023-01-01")
    assert out.y_hyb_at.tolist() == [0.01, 0.001] and out.cluster.iloc[0] == "2023-01-01|W"


def test_guard_refuses_second_run(tmp_path, monkeypatch):
    done = tmp_path / "p3_multiday_test_metrics.csv"
    done.write_text("x")
    monkeypatch.setattr(T, "OUT", done)
    with pytest.raises(SystemExit, match="already been evaluated"):
        T.guard()
    monkeypatch.setattr(T, "OUT", tmp_path / "absent.csv")
    monkeypatch.setattr(MD, "FROZEN", tmp_path / "no_frozen.json")
    # after the single evaluation the git-history check refuses first (one evaluation only)
    with pytest.raises(SystemExit, match="no frozen configuration|in git history"):
        T.guard()
