"""Reference-radius convention tested against the real COSMIC-2 geometry (skipped without data/raw).

Physics (src/geometry_check.py): if Impact_height = a - R and MSL_alt = r - R share R, then
R_hat = (Impact_height - MSL_alt) / (Ref 1e-6) - MSL_alt estimates R for every sample. Uses CDAAC's Ref,
so it tests the geometry convention, not our inversion.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data" / "raw" / "cosmic2_nrt_2024_001"
pytestmark = pytest.mark.skipif(not RAW.is_dir(), reason="raw COSMIC-2 sample not downloaded")


@pytest.fixture(scope="module")
def checks():
    import pandas as pd

    import geometry_check as gc
    df = pd.DataFrame([gc.check_file(f) for f in sorted(RAW.glob("atmPrf_*"))])
    return df[(df["bad"] == "0") & df["Rhat_minus_rfict_median_km"].notna()]


def test_rhat_tracks_rgeoid(checks):
    """median(R_hat) - rfict regressed on rgeoid: slope 1 means the heights are measured from rfict + rgeoid
    (slope 0 would mean rfict). Measured 1.0002 over 95 profiles, rgeoid from -100 to +79 m."""
    slope, icpt = np.polyfit(checks["rgeoid_km"], checks["Rhat_minus_rfict_median_km"], 1)
    assert slope == pytest.approx(1.0, abs=0.02)
    assert abs(icpt) < 1e-3  # km


def test_rfict_plus_rgeoid_fits_and_rfict_does_not(checks):
    """Discrimination: residual < 1 m for rfict+rgeoid in every profile; for rfict alone the residual
    equals rgeoid (to 1 m), so it fails wherever |rgeoid| > a few metres."""
    assert checks["Rhat_resid_rfict_plus_rgeoid_m"].abs().max() < 1.0
    np.testing.assert_allclose(checks["Rhat_resid_rfict_m"], 1e3 * checks["rgeoid_km"], atol=1.0)
    assert (checks["Rhat_resid_rfict_m"].abs() > 5.0).sum() > 0.8 * len(checks)


def test_msl_alt_round_trip_selected_profiles(checks):
    """Our refractive_to_geometric_height(Impact_height, ln(1 + Ref 1e-6), rfict + rgeoid) reproduces MSL_alt
    in the 5 selected profiles to within 1.5 float32 ulp at the profile top (ulp(60 km) = 3.8 mm)."""
    from inventory import load_inventory
    sel = checks[checks["fileStamp"].isin(load_inventory(str(ROOT / "results" / "dataset_inventory.csv"))["fileStamp"])]
    assert len(sel) == 5
    tol_m = 1.5 * np.spacing(np.float32(60.0)) * 1e3
    assert sel["z_maxabs_rfict_plus_rgeoid_m"].max() < tol_m
    # rfict alone is off by (n-1) rgeoid: visible for G11 (rgeoid = 61 m)
    g11 = sel[sel["fileStamp"] == "C2E1.2024.001.00.01.G11"]
    assert g11["z_maxabs_rfict_m"].iloc[0] > 3 * tol_m
