"""Unit tests for src/sonde_check.py (IGRA2 parsing, sonde thermodynamics, smoothing). No data files needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sonde_check as S  # noqa: E402
import era5_refractivity as er  # noqa: E402  (Part 2, appended to sys.path by sonde_check)

HDR = "#ASM00094299 2024 01 01 00 2315  147 ncdc-gts ncdc-gts -162833  1499650"
LEV = "10 -9999 100000   115B  276B-9999    28   120    67"
SFC = "21 -9999 101200B-9999   298B-9999    32   120    46"


def test_header_columns():
    h = S.parse_header(HDR)
    assert (h["id"], h["year"], h["month"], h["day"], h["hour"], h["reltime"], h["numlev"]) == \
        ("ASM00094299", 2024, 1, 1, 0, 2315, 147)
    assert h["lat"] == pytest.approx(-16.2833) and h["lon"] == pytest.approx(149.9650)


def test_level_columns_units_and_missing():
    r = S.parse_level(LEV)
    assert (r["lvltyp1"], r["lvltyp2"]) == (1, 0)
    assert r["p_hpa"] == pytest.approx(1000.0)          # Pa -> hPa
    assert r["gph_m"] == 115 and r["zflag"] == "B"
    assert r["T_K"] == pytest.approx(27.6 + 273.15)    # 0.1 degC -> K
    assert r["dpdp_K"] == pytest.approx(2.8)
    assert np.isnan(r["rh_pct"]) and r["etime_raw"] is None   # -9999 -> missing
    assert r["wdir_deg"] == 120 and r["wspd_ms"] == pytest.approx(6.7)
    s = S.parse_level(SFC)
    assert s["lvltyp2"] == 1 and np.isnan(s["gph_m"]) and s["pflag"] == "B"


def test_release_time_crosses_midnight():
    rel = S.release_time(S.parse_header(HDR))
    assert rel == np.datetime64("2023-12-31T23:15")
    h12 = S.parse_header(HDR.replace("2024 01 01 00 2315", "2023 12 31 12 1115"))
    assert S.release_time(h12) == np.datetime64("2023-12-31T11:15")


def test_isothermal_hypsometric_height():
    T = 250.0
    lnp = np.log(np.linspace(1000.0, 100.0, 2001))
    h = S.hypsometric_heights(lnp, np.full(lnp.size, T), 0.0)
    assert h[-1] == pytest.approx(er.R_D * T / er.G0 * np.log(10.0), rel=1e-12)


def test_virtual_temperature_matches_part2_q_form():
    T, e, p = 295.0, 25.0, 950.0
    q = er.specific_humidity(e, p)
    assert S.virtual_temperature_e(T, e, p) == pytest.approx(er.virtual_temperature(T, q), rel=1e-12)


def test_wind_components_from_direction():
    import pandas as pd
    lev = pd.DataFrame([S.parse_level(SFC.replace("  120    46", "   90   100"))])   # wind FROM east, 10 m/s
    dense = pd.DataFrame({"p_hpa": [1012.0, 100.0], "h_m": [9.0, 16000.0]})
    lev2 = pd.concat([lev, lev.assign(lvltyp2=0, p_hpa=100.0)], ignore_index=True)
    D = S.drift_estimate(lev2, None, dense, 5.0, 0.0, 150.0)
    assert D.x_km.iloc[-1] < 0 and abs(D.y_km.iloc[-1]) < 1e-9                       # drifts west


def test_saturated_level_gives_es_of_T():
    lev = pd.DataFrame([S.parse_level(SFC), S.parse_level(LEV)])
    lev.loc[:, "dpdp_K"] = 0.0
    th, _ = S.sonde_profile(lev, n_dense=200)
    assert np.allclose(th.e_hpa, er.saturation_vapour_pressure(th.T_K.values), rtol=1e-12)
    lev.loc[:, "dpdp_K"] = 10.0                                      # T_d = T - DPDP, not T + DPDP or T
    th, _ = S.sonde_profile(lev, n_dense=200)
    assert np.allclose(th.e_hpa, er.saturation_vapour_pressure(th.T_K.values - 10.0), rtol=1e-12)


def test_lnN_smoothing_preserves_exponential_interior():
    z = np.arange(0.0, 20.0, 0.01)
    N = 300.0 * np.exp(-z / 7.0)
    out = S.smooth_lnN(z, N, S.fwhm_profile(z))
    ok = np.isfinite(out)
    assert ok[100:-300].all()
    assert np.allclose(out[ok], N[ok], rtol=1e-10)   # smoothing N itself would be ~4.6e-4 high at 0.5 km FWHM


def test_fwhm_profile_cdaac_windows():
    w = S.fwhm_profile(np.array([1.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0]))
    assert np.allclose(w, [0.1, 0.1, 0.1625, 0.225, 0.225, 0.3625, 0.5])
