"""ERA5 thermodynamics -> radio refractivity, and geopotential -> geometric height.

Refractivity (neutral atmosphere, radio frequencies)
----------------------------------------------------
SW53, Smith & Weintraub (1953), J. Res. NBS 50(1), eq. (10) (read from the primary PDF):
    N = 77.6 p/T + 3.73e5 e/T^2, p, e in hPa (= mb), T in K.
  The first term is the induced polarisation of dry air (and of water vapour, lumped in); the second is the
  orientation polarisation of the permanent dipole of H2O, which is why it falls as 1/T^2. SW53 state 0.5 %
  accuracy in N for -50..+40 C, 200..1100 mb, e 0..30 mb. Healy (2009, GRAS SAF Report 09, eq. 2.4) states that
  this two-term form is the one used operationally at ECMWF and the Met Office.
RU02, Rueger (2002) "best average" with 375 ppm CO2, as quoted in Healy (2009) eq. (2.6):
    N = 77.6890 p/T - 6.3938 e/T + 3.75463e5 e/T^2. (k1 is 0.115 % larger than 77.6.)
Neglected: compressibility (non-ideal gas, ~0.05 %), liquid water and ice, free electrons. CDAAC's own
coefficients are not stated in the CDAAC retrieval description (Sokolovskiy 2021); UNVERIFIED.

Vapour pressure from specific humidity
--------------------------------------
q = rho_v / (rho_d + rho_v). With the ideal-gas laws e = rho_v R_v T and p_d = rho_d R_d T, and p = p_d + e:
    q = eps e / (p - (1 - eps) e) => e = q p / (eps + (1 - eps) q), eps = R_d / R_v.
This is a derivation from definitions, not a quoted formula. R_d = 287.0597, R_v = 461.5250 J kg-1 K-1 are
the IFS values as commonly quoted; UNVERIFIED from an ECMWF document (the effect of eps on N is < 1e-4).

Saturation vapour pressure over water (only for the 2 m dewpoint -> surface e): Tetens form with the IFS
coefficients a1 = 611.21 Pa, a3 = 17.502, a4 = 32.19 K; UNVERIFIED from the IFS documentation in this session.

Heights
-------
ERA5 geopotential Phi [m2 s-2] (verified in the file). Geopotential height h = Phi / g0, g0 = 9.80665 m s-2
(ECMWF Confluence, "compute ... geopotential height and geometric height"). Geometric height above the geoid,
spherical Earth, constant g0 (same page): z = R_e h / (R_e - h). R_e = 6371.229 km, the IFS sphere (ERA5 data
documentation). Since the revision this is a SENSITIVITY case only.

Baseline: ROPP latitude-dependent conversion, ``geometric_height_ropp``:
    z = R_eff h / ((g_s(phi)/g0) R_eff - h) ROPP FM User Guide v12.0 §4.7.2 Eq 4.19
    g_s = g_e (1 + k_s sin^2 phi) / sqrt(1 - e^2 sin^2 phi) GRAS SAF Report 02 Eq 1.5 (Somigliana, WGS-84)
    R_eff = a / (1 + f + m - 2 f sin^2 phi) GRAS SAF Report 02 Eq 1.8 (Mahoney 2001)
with g_e = 9.7803253359 m s-2, k_s = 1.931853e-3, e = 0.081819, a = 6378.137 km, f = 0.003352811, m = 0.003449787.
Derivation (GSR 02 Eq 1.1): h = (1/g0) int_0^z g dz' with g(z) = g_s (R_eff/(R_eff + z))^2 gives
h = (g_s/g0) R_eff z / (R_eff + z); inverting gives Eq 4.19. Height reference: the geoid.
These equations were read as extracted text; constants as printed in GSR 02.

Units inside this module: p, e in hPa; T in K; q in kg/kg; heights in km. Guards reject Pa and g/kg.
"""
from __future__ import annotations

import numpy as np

COEFFS = {
    # name: (k1 [K/hPa], k2' [K/hPa] (total-pressure form), k3 [K^2/hPa])
    "SW53": (77.6, 0.0, 3.73e5),
    "RU02": (77.6890, -6.3938, 3.75463e5),
}
R_D = 287.0597
R_V = 461.5250
EPS = R_D / R_V
G0 = 9.80665            # m s-2
R_E_KM = 6371.229       # km
# ROPP / GRAS SAF Report 02 constants (Eqs 1.5, 1.8)
ROPP_G_E = 9.7803253359     # m s-2, normal gravity at the equator
ROPP_K_S = 1.931853e-3
ROPP_ECC = 0.081819         # first eccentricity e
ROPP_A_KM = 6378.137        # semi-major axis
ROPP_F = 0.003352811        # flattening
ROPP_M = 0.003449787        # gravity ratio


def _arr(x):
    return np.asarray(x, dtype=np.float64)


def _check_p_hpa(p):
    p = _arr(p)
    fin = p[np.isfinite(p)]
    if fin.size and (fin.min() <= 0 or fin.max() > 1100.0):
        raise ValueError("pressure must be in hPa, 0 < p <= 1100 (got Pa?)")
    return p


def vapour_pressure(q, p_hpa):
    """Water vapour partial pressure e [hPa] from specific humidity q [kg/kg] and pressure p [hPa]."""
    q = _arr(q)
    p = _check_p_hpa(p_hpa)
    fin = q[np.isfinite(q)]
    if fin.size and (fin.min() < -1e-6 or fin.max() > 0.05):
        raise ValueError("q must be in kg/kg, 0 <= q <= 0.05 (got g/kg?)")
    q = np.clip(q, 0.0, None)  # ERA5 can store tiny negative q from numerics; e cannot be negative
    return q * p / (EPS + (1.0 - EPS) * q)


def specific_humidity(e_hpa, p_hpa):
    """Inverse of ``vapour_pressure``."""
    e, p = _arr(e_hpa), _check_p_hpa(p_hpa)
    return EPS * e / (p - (1.0 - EPS) * e)


def saturation_vapour_pressure(T):
    """e_sat over liquid water [hPa], Tetens form, IFS coefficients (UNVERIFIED, see module doc)."""
    T = _arr(T)
    return 6.1121 * np.exp(17.502 * (T - 273.16) / (T - 32.19))


def refractivity(p_hpa, T, e_hpa, coeffs: str = "SW53"):
    """Radio refractivity N [N-units] from total pressure p [hPa], temperature T [K], vapour pressure e [hPa]."""
    p, T, e = _check_p_hpa(p_hpa), _arr(T), _arr(e_hpa)
    fin = T[np.isfinite(T)]
    if fin.size and (fin.min() < 120.0 or fin.max() > 350.0):
        raise ValueError("T must be in K (120..350)")
    k1, k2p, k3 = COEFFS[coeffs]
    return k1 * p / T + k2p * e / T + k3 * e / T ** 2


def geopotential_height_km(phi):
    """Geopotential height h [km] from geopotential Phi [m2 s-2]."""
    return _arr(phi) / G0 / 1000.0


def geometric_height(h_km, R=R_E_KM):
    """Geometric height above the geoid [km] from geopotential height [km]; spherical Earth, constant g0."""
    h = _arr(h_km)
    return R * h / (R - h)


def geopotential_from_geometric(z_km, R=R_E_KM):
    """Inverse of ``geometric_height``: h = R z / (R + z)."""
    z = _arr(z_km)
    return R * z / (R + z)


def somigliana_gravity(lat_deg):
    """WGS-84 normal gravity at the ellipsoid surface [m s-2] (GRAS SAF Report 02 Eq 1.5)."""
    s2 = np.sin(np.radians(_arr(lat_deg))) ** 2
    return ROPP_G_E * (1.0 + ROPP_K_S * s2) / np.sqrt(1.0 - ROPP_ECC ** 2 * s2)


def ropp_effective_radius(lat_deg):
    """Effective radius R_eff [km] (GRAS SAF Report 02 Eq 1.8); not the Earth's radius."""
    s2 = np.sin(np.radians(_arr(lat_deg))) ** 2
    return ROPP_A_KM / (1.0 + ROPP_F + ROPP_M - 2.0 * ROPP_F * s2)


def geometric_height_ropp(h_km, lat_deg):
    """Geometric height above the geoid [km] from geopotential height [km]: ROPP Eq 4.19."""
    h = _arr(h_km)
    R = ropp_effective_radius(lat_deg)
    return R * h / (somigliana_gravity(lat_deg) / G0 * R - h)


def geopotential_from_geometric_ropp(z_km, lat_deg):
    """Inverse of ``geometric_height_ropp``: h = (g_s/g0) R_eff z / (R_eff + z)."""
    z = _arr(z_km)
    R = ropp_effective_radius(lat_deg)
    return somigliana_gravity(lat_deg) / G0 * R * z / (R + z)


def virtual_temperature(T, q):
    """T_v = T (1 + (1/eps - 1) q): the temperature dry air would need to have the density of moist air."""
    return _arr(T) * (1.0 + (1.0 / EPS - 1.0) * _arr(q))
