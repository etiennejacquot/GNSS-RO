"""The data checks must detect injected defects, and the optimization diagnostic must classify known cases."""
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import inspect_data as ins  # noqa: E402

RFICT = 6371.0


def _profile(noise=0.0, seed=0):
    """Synthetic atmPrf-like profile on a 20 m grid, top to bottom (as in the COSMIC-2 files)."""
    h = np.arange(80.0, 2.0, -0.02)
    N = 300.0 * np.exp(-h / 7.0)
    z = h - N * 1e-6 * (RFICT + h)  # first-order MSL height so that h - z = (n-1) r
    alpha = 0.02 * np.exp(-h / 7.0)
    alpha = alpha + np.random.default_rng(seed).normal(0.0, noise, h.size)
    Nf = np.where(h <= 60.0, N, np.nan)  # Ref filled above 60 km, as in the real files
    ds = xr.Dataset(
        {"Impact_height": ("MSL_alt", h), "Bend_ang": ("MSL_alt", alpha), "Ref": ("MSL_alt", Nf),
         "Lat": ("MSL_alt", np.full(h.size, 10.0)), "Lon": ("MSL_alt", np.linspace(0, 1, h.size))},
        coords={"MSL_alt": z},
        attrs={"rfict": RFICT, "fileStamp": "SYNTH", "stdv": 1e-6, "smean": 0.0},
    )
    return ds


def test_clean_profile_passes():
    c = ins.check_profile(_profile())
    assert c["Impact_height_order"] == "strictly decreasing"
    assert c["MSL_alt_order"] == "strictly decreasing"
    assert c["dup_Impact_height"] == 0 and c["NaN_Impact_height"] == 0
    assert c["Bend_ang_nonpositive"] == 0 and c["Ref_nonpositive"] == 0
    assert c["Impact_height_step_km_median"] == pytest.approx(-0.02)
    # z was built with r = rfict + h, the check uses rfict + z: the difference is O(N^2 1e-12 r) << 1 m
    assert c["gap_minus_(n-1)r_max_abs_m"] < 1.0
    assert c["overlap_Bend_Ref_impact_h_km"][1] == pytest.approx(60.0, abs=0.02)


def test_defects_are_detected():
    ds = _profile()
    h = ds["Impact_height"].values.copy(); a = ds["Bend_ang"].values.copy(); N = ds["Ref"].values.copy()
    h[100] = h[99]            # duplicate -> also breaks strict monotonicity
    h[200] = np.nan           # fill value decoded to NaN
    a[50] = -1e-6             # negative bending angle
    N[3500] = np.nan          # gap inside the Ref range
    N[3600] = -5.0            # non-physical refractivity
    ds = ds.assign(Impact_height=("MSL_alt", h), Bend_ang=("MSL_alt", a), Ref=("MSL_alt", N))
    c = ins.check_profile(ds)
    assert c["dup_Impact_height"] == 1
    assert c["NaN_Impact_height"] == 1
    assert c["Impact_height_order"].startswith("NOT monotonic")
    assert c["Bend_ang_nonpositive"] == 1
    assert c["Ref_gaps_inside_range"] == 1
    assert c["Ref_nonpositive"] == 1


def test_non_monotonic_msl_alt_detected():
    ds = _profile()
    z = ds["MSL_alt"].values.copy()
    z[1000:1003] = z[1000:1003][::-1]  # local reversal, as super-refraction could produce
    ds = ds.assign_coords(MSL_alt=z)
    assert ins.check_profile(ds)["MSL_alt_order"].startswith("NOT monotonic")


def test_variable_table_counts_out_of_valid_range():
    ds = _profile()
    ds["Bend_ang"].attrs.update(units="rad", valid_range=np.array([0.0, 10.0]))
    a = ds["Bend_ang"].values.copy(); a[:3] = -1e-7
    ds["Bend_ang"].values[:] = a
    vt = ins.variable_table(ds).set_index("variable")
    assert vt.loc["Bend_ang", "n_outside_valid_range"] == 3
    assert vt.loc["Bend_ang", "units"] == "rad"
    assert not vt.loc["Temp", "present"]


def test_diagnostic_smooth_profile_is_optimized_like():
    assert ins.optimization_diagnostic(_profile(noise=0.0))["verdict"] == "optimized-like"


def test_diagnostic_noisy_profile_is_observational():
    # Noise comparable to the real files (~1e-6 rad) exceeds alpha above 65 km and produces alpha <= 0.
    d = ins.optimization_diagnostic(_profile(noise=1e-6))
    assert d["verdict"] == "observational"
    assert d["hi_resid_rms_over_stdv_attr"] == pytest.approx(1.0, rel=0.15)


def test_diagnostic_does_not_need_negative_values():
    # Small positive-only noise: the RMS criterion alone must still flag it.
    ds = _profile()
    a = ds["Bend_ang"].values
    a = a * (1 + 0.5 * np.sin(np.arange(a.size) / 3.0))  # +-50 % modulation, never negative
    ds = ds.assign(Bend_ang=("MSL_alt", a))
    d = ins.optimization_diagnostic(ds)
    assert d["hi_nonpositive"] == 0
    assert d["verdict"] == "observational"
