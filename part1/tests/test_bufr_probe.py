"""bfrPrf probe (src/bufr_probe.py): skipped if the BUFR sample or ecCodes is unavailable."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
BUFR = ROOT / "data" / "raw" / "cosmic2_nrt_2024_001_bfrPrf"
pytest.importorskip("eccodes")
pytestmark = pytest.mark.skipif(not BUFR.is_dir(), reason="bfrPrf sample not downloaded")


@pytest.fixture(scope="module")
def g11():
    import bufr_probe as bp
    import pandas as pd
    rows, info = bp.compare_one("atmPrf_C2E1.2024.001.00.01.G11_0001.0001_nc")
    return pd.DataFrame(rows).set_index(["bufr_freq", "atmprf_var"]), info


def test_bufr_geometry_matches_atmprf(g11):
    _, info = g11
    assert abs(info["geoid_bufr_minus_rgeoid_m"]) < 0.01           # geoidUndulation == rgeoid (km -> m)
    assert abs(info["rcurv_bufr_minus_rfict_m"]) < 0.5             # earthLocalRadiusOfCurvature == rfict


def test_bufr_L2_equals_bend_ang2(g11):
    """Same impact parameters and same L2 profile, to the BUFR resolution (scale 8: 1e-8 rad)."""
    df, _ = g11
    assert df.loc[("f1.2e+09", "Bend_ang2"), "rms_diff_rad"] < 3e-8


def test_bufr_has_no_data_above_60km(g11):
    _, info = g11
    assert info["f0_h_range_km"][1] < 60.0 and info["f0_n_above65"] == 0


def test_bufr_L3_is_the_observation_not_optimized(g11):
    """45-60 km: BUFR 0 Hz minus Bend_ang at the quantization level (scale 8, RMS 2.9e-9 rad), far below the
    observational noise that optimization would remove."""
    _, info = g11
    assert info["f0_vs_Bend_ang_45-60km"]["rms_rad"] < 1e-8
    assert info["ratio_bufr_diff_to_noise_45_60"] < 0.02
