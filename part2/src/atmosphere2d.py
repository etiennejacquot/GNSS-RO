"""Part 2: the 2D refractivity field N(s, z) on the occultation plane, built from ERA5.

Construction, per plane column j at (lat_j, lon_j) = plane.column_positions(s_j):
 1. Horizontal interpolation of h (geopotential height), T, q on every pressure level and of the surface fields to
    (lat_j, lon_j): bicubic interpolating spline or bilinear.
 2. Linear interpolation in time to the event mid-time.
 3. Geometric heights z of the output grid -> geopotential h at the column's own latitude.
 4. Vertical: hypsometric scheme between the valid levels and the surface
    node; NaN below the surface (terrain).
 5. Above the top level (1 hPa): isothermal hydrostatic continuation with T = T_top and q = q_top constant: ln p = ln p_top - g0 (h - h_top)/(R_d T_v,top), so N is proportional to p.
    Physics: an isothermal layer in hydrostatic balance has density decaying exponentially with scale height
    R_d T/g (~7.7 km at 263 K). The real atmosphere above the stratopause cools with height, so this background
    is an assumption, with T_top +/- 20 K reported as a sensitivity.
Coordinates: r = R_ref + z about the centre of curvature; s = arc length at R_ref; units km.

Gradients are centred finite differences on the (s, z) grid. The decomposition of a gradient of N into the parts due
to p, T and e is the chain rule of N = k1 p/T + k2' e/T + k3 e/T^2 at a fixed point:
    dN = (k1/T) dp + (-k1 p/T^2 - k2' e/T^2 - 2 k3 e/T^3) dT + (k2'/T + k3/T^2) de.
"""
from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from scipy.optimize import brentq
from scipy.integrate import quad

import collocate as C
import era5_refractivity as er
import plane as P

DS_KM = 5.0                 # column spacing along the plane
S_MAX_KM = 1250.0           # plane half-length (inside the ERA5 box: 1314 km SE, 1389 km NW, minus stencil)
DZ_KM = 0.02                # vertical grid spacing of the stored field
Z_GRID_TOP_KM = 50.0        # stored grid top (ERA5 1 hPa is at 47.7-48.4 km; above it: background)
Z_MODEL_TOP_KM = 120.0      # model top for bending integrals (T8 convergence criterion)
H_PATH_KM = 7.0             # nominal refractivity scale height for the path footprint sigma = sqrt(R H)


# ----------------------------------------------------------------------------------- one column
def column_state(h_lev, T_lev, q_lev, p_lev, valid, h_s, p_s, T_s, q_s, h_out, background=True):
    """(p, T, q) of one column at geopotential heights h_out [km] (1D). Same layer logic as
    ``collocate.vertical_hyps`` (surface node only below the lowest valid level; no extrapolation downward).
    Returns p, T, q and the top node (h_top, ln p_top, T_top, q_top)."""
    h_out = np.asarray(h_out, float)
    hc, Tc, qc, pc = h_lev[valid], T_lev[valid], q_lev[valid], p_lev[valid]
    if not hc.size or h_s < hc.min():
        hc, Tc, qc, pc = (np.concatenate(([x], y)) for x, y in ((h_s, hc), (T_s, Tc), (q_s, qc), (p_s, pc)))
    o = np.argsort(hc)
    hc, Tc, qc, lp = hc[o], Tc[o], qc[o], np.log(pc[o])
    if np.any(np.diff(hc) <= 0) or np.any(np.diff(lp) >= 0):
        raise ValueError("ERA5 column not monotonic in height / pressure")
    p, T, q = (np.full(h_out.shape, np.nan) for _ in range(3))
    inside = (h_out >= hc[0]) & (h_out <= hc[-1])
    if inside.any():
        x = h_out[inside]
        j = np.minimum(np.searchsorted(hc, x, side="right") - 1, hc.size - 2)
        p[inside], T[inside], q[inside] = C.hyps_layer_state(x, hc[j], hc[j + 1], lp[j], lp[j + 1], Tc[j], Tc[j + 1],
                                                             qc[j], qc[j + 1])
    top = (hc[-1], lp[-1], Tc[-1], qc[-1])
    if background:
        above = h_out > hc[-1]
        p[above], T[above], q[above] = background_state(h_out[above], *top)
    return p, T, q, top


def background_state(h, h_top, lnp_top, T_top, q_top):
    """Isothermal hydrostatic continuation above the top level: (p, T, q) at h [km]."""
    h = np.asarray(h, float)
    Tv = er.virtual_temperature(T_top, q_top)
    p = np.exp(lnp_top - er.G0 * 1000.0 * (h - h_top) / (er.R_D * Tv))
    return p, np.full(h.shape, float(T_top)), np.full(h.shape, float(q_top))


# ------------------------------------------------------------------------------- horizontal step
def horizontal_columns(ds, F, lat, lon, t_s, hmethod="bicubic"):
    """ERA5 fields at the columns (lat[j], lon[j]) and time t_s [s since ds.valid_time[0]]: level arrays
    [level, j] for h, T, q, p and surface arrays [j]. Level source: pressure levels (F["p"], 1D) or model levels."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    tg = (ds.valid_time.values - ds.valid_time.values[0]).astype("timedelta64[s]").astype(float)
    la, lo = ds.latitude.values, ds.longitude.values
    t = np.full(lat.size, float(t_s))

    def at(name):
        return C.in_time(C.horizontal(F[name], la, lo, lat, lon, hmethod), tg, t, "linear")

    out = {k: at(k) for k in ("h", "T", "q", "ps", "hs", "Ts", "qs")}
    if "p_of_ps" in F:      # model levels: level pressures from the interpolated surface pressure
        out["p"] = F["p_of_ps"](out["ps"])
        out["valid"] = out["p"] < out["ps"][None, :]
    else:                   # pressure levels: the same pressures in every column
        out["valid"] = F["p"][:, None] < out["ps"][None, :]
        out["p"] = np.broadcast_to(F["p"][:, None], out["valid"].shape)
    qv = np.where(out["valid"], out["q"], np.inf)
    if np.any(qv <= 0) or np.any(out["qs"] <= 0):
        raise ValueError("non-positive specific humidity after horizontal interpolation")
    return out


# ---------------------------------------------------------------------------------- the 2D field
def build_plane(ds, F, geom, t_s, s=None, z=None, hmethod="bicubic", zmethod="ropp", coeffs="SW53"):
    """N(s, z) and its thermodynamic state on the plane. Returns an xarray.Dataset with dims (s, z)."""
    s = np.arange(-S_MAX_KM, S_MAX_KM + 0.5 * DS_KM, DS_KM) if s is None else np.asarray(s, float)
    z = np.round(np.arange(0.0, Z_GRID_TOP_KM + 0.5 * DZ_KM, DZ_KM), 10) if z is None else np.asarray(z, float)
    lat, lon = P.column_positions(geom, s)
    H = horizontal_columns(ds, F, lat, lon, t_s, hmethod)
    shp = (s.size, z.size)
    p, T, q = (np.full(shp, np.nan) for _ in range(3))
    top = np.full((s.size, 4), np.nan)
    for j in range(s.size):
        hz = column_heights(z, lat[j], zmethod)
        p[j], T[j], q[j], top[j] = column_state(H["h"][:, j], H["T"][:, j], H["q"][:, j], H["p"][:, j], H["valid"][:, j],
                                                H["hs"][j], H["ps"][j], H["Ts"][j], H["qs"][j], hz)
    e = er.vapour_pressure(q, p)
    N = er.refractivity(p, T, e, coeffs)
    hs_eff = np.minimum(H["hs"], np.where(H["valid"], H["h"], np.inf).min(0))
    out = xr.Dataset(
        {"N": (("s", "z"), N), "p": (("s", "z"), p), "T": (("s", "z"), T), "q": (("s", "z"), q),
         "e": (("s", "z"), e),
         "z_surface": ("s", C.to_geometric(hs_eff, lat, zmethod)),
         "h_top": ("s", top[:, 0]), "lnp_top": ("s", top[:, 1]), "T_top": ("s", top[:, 2]), "q_top": ("s", top[:, 3]),
         "z_top_era5": ("s", C.to_geometric(top[:, 0], lat, zmethod)),
         "lat": ("s", lat), "lon": ("s", lon)},
        coords={"s": s, "z": z},
        attrs={"stamp": geom["stamp"], "R_ref_km": geom["R_ref"], "azim_deg": geom["azim"], "lat0": geom["lat0"],
               "lon0": geom["lon0"], "hmethod": hmethod, "zmethod": zmethod, "coeffs": coeffs, "t_s": float(t_s),
               **({"level_source": f"L137 levels {F['levels'][0]}-{F['levels'][-1]}, pairing {F['pairing']}"}
                  if "p_of_ps" in F else {}),
               "units": "s, z km; N N-units; p, e hPa; T K; q kg/kg"})
    return out


# ------------------------------------------------------------------------------- column models
class TabulatedN:
    """Refractivity profile N(z) on a UNIFORM grid for Part 1's ``forward_alpha``: d(ln N)/dz is piecewise linear
    between the interval midpoints, where it equals each interval's secant slope, and ln N is its integral, anchored at
    the midpoint values of the piecewise-linear interpolant. Properties: dN/dz continuous (adaptive quadrature
    converges), the slope always lies between neighbouring secant slopes (no spurious super-refraction), exact for
    exponential profiles; a slope jump J at a node is rounded over one cell, moving ln N there by dz J / 8.
    History: piecewise-linear ln N gave ~6e-4 relative quadrature noise in alpha; an interpolating
    cubic spline overshot the slope jumps at pressure levels (13 % of the jump) and made the s = 0 column
    super-refractive (-160.5 N/km) where the field is not (-149.2 N/km); PCHIP overshot by 20 % on a test kink.
    Above the grid an optional analytic tail (N, dN/dz); above z_cut the gradient is zero (integral truncated there,
    i.e. a model top). Below the grid ln N continues linearly (only reached by the tangent-point bracket).
    Provides lnn, dlnn_dz, N and the attributes H, z_bot, z_top."""

    def __init__(self, z, N, tail=None, z_cut=None, H=H_PATH_KM):
        z, N = np.asarray(z, float), np.asarray(N, float)
        if np.any(~np.isfinite(N)) or np.any(N <= 0) or np.any(np.diff(z) <= 0):
            raise ValueError("TabulatedN needs finite positive N on an increasing grid")
        dz = np.diff(z)
        if not np.allclose(dz, dz[0], rtol=1e-6, atol=0):
            raise ValueError("TabulatedN needs a uniform grid")
        self.z0, self.dz, self.n = z[0], float(dz.mean()), z.size
        L = np.log(N)
        self.m = np.diff(L) / self.dz                         # secant slopes, at the midpoints
        self.M = 0.5 * (L[1:] + L[:-1])                       # ln N at the midpoints
        self.z_bot, self.z_top = z[0], z[-1]
        self.tail, self.z_cut, self.H = tail, (np.inf if z_cut is None else z_cut), H
        # Below the grid (reached only by the tangent-point bracket): ln N continues linearly with the lowest cell's
        # slope, unless that cell is super-refractive (dN/dz < -(1e6 + N)/(R_E + z), the L137 surface layer
        # reaches -443 N/km), where a linear continuation makes N grow without bound below the surface and removes the
        # bracket's sign change; then ln N continues with the nominal scale height H instead.
        N0, m0 = float(N[0]), float(self.m[0])
        self._duct_below = N0 * m0 < -(1e6 + N0) / (er.R_E_KM + float(z[0]))
        self._lnN_bot = float(self.M[0] - 0.5 * self.dz * self.m[0])

    def _lnN_slope(self, zz):
        if self._duct_below and zz < self.z_bot:
            return self._lnN_bot - (zz - self.z_bot) / self.H, -1.0 / self.H
        u = (zz - self.z0) / self.dz - 0.5                    # position in midpoint units: midpoint k at u = k
        k = int(np.floor(u))
        if k < 0 or k >= self.m.size - 1:                     # outer half cells and outside: linear
            k = 0 if k < 0 else self.m.size - 1
            return self.M[k] + self.m[k] * (zz - (self.z0 + (k + 0.5) * self.dz)), self.m[k]
        t = (u - k) * self.dz
        dm = self.m[k + 1] - self.m[k]
        return self.M[k] + self.m[k] * t + dm * t * t / (2.0 * self.dz), self.m[k] + dm * t / self.dz

    def _N_dN(self, zz):
        zz = float(zz)
        if zz > self.z_top and self.tail is not None:
            return self.tail(zz)
        lnN, sl = self._lnN_slope(zz)
        Nv = float(np.exp(lnN))
        return Nv, Nv * float(sl)

    def N(self, z):
        return np.array([self._N_dN(v)[0] for v in np.atleast_1d(z)]).reshape(np.shape(z))

    def lnn(self, z):
        return np.log1p(1e-6 * self.N(z))

    def dlnn_dz(self, z):
        out = []
        for v in np.atleast_1d(z):
            if v > self.z_cut:
                out.append(0.0)
                continue
            Nv, dN = self._N_dN(v)
            out.append(1e-6 * dN / (1.0 + 1e-6 * Nv))
        return np.array(out).reshape(np.shape(z))


def background_tail(lat, h_top, N_top, Tv_bg):
    """Analytic (N, dN/dz) above the ERA5 top: N = N_top exp(-(h - h_top) g0/(R_d Tv_bg)) (N proportional to p for
    constant T and q). N_top is ERA5's value at 1 hPa (continuity); Tv_bg sets the scale height (sensitivity)."""
    k = er.G0 * 1000.0 / (er.R_D * float(Tv_bg))                                   # 1/km in geopotential height
    gs, Re = float(er.somigliana_gravity(lat)), float(er.ropp_effective_radius(lat))

    def tail(z):
        h = float(er.geopotential_from_geometric_ropp(z, lat))
        Nv = N_top * np.exp(-k * (h - h_top))
        dh_dz = gs / er.G0 * (Re / (Re + z)) ** 2
        return Nv, -k * Nv * dh_dz
    return tail


TAIL_GRID_TOP_KM = 160.0    # the spline continues through tail samples to here (smooth joint at the ERA5 top)


def column_model(plane2d, j, z_cut=Z_MODEL_TOP_KM, T_top_shift=0.0):
    """TabulatedN for plane column j: field grid up to the ERA5 top, then the background. T_top_shift
    changes the background scale height only (N stays continuous at 1 hPa): the sensitivity to the unknown
    temperature above the ERA5 top."""
    c = plane2d.isel(s=j)
    zt = float(c.z_top_era5)
    T_top, q_top = float(c.T_top), float(c.q_top)
    p_top = np.exp(float(c.lnp_top))
    N_top = float(er.refractivity(p_top, T_top, er.vapour_pressure(q_top, p_top), plane2d.attrs["coeffs"]))
    tail = background_tail(float(c.lat), float(c.h_top), N_top,
                           er.virtual_temperature(T_top + T_top_shift, q_top))
    # uniform 20 m grid: field below the ERA5 top, background (possibly with a shifted scale height) from it up to
    # TAIL_GRID_TOP_KM; analytic above
    zf = c.z.values
    zall = np.round(np.arange(zf[0], TAIL_GRID_TOP_KM + 0.5 * DZ_KM, DZ_KM), 10)
    Nall = np.array([c.N.values[i] if (i < zf.size and zall[i] < zt) else tail(v)[0] for i, v in enumerate(zall)])
    ok = np.isfinite(Nall)
    first = int(np.argmax(ok))
    if not ok[first:].all():
        raise ValueError("NaN above the surface in column model")
    z, N = zall[first:], Nall[first:]
    return TabulatedN(z, N, tail=tail, z_cut=z_cut)


def tangent_height(model, h_a, R):
    """z0 with n(z0)(R + z0) = R + h_a."""
    f = lambda zz: zz + (R + zz) * np.expm1(float(model.lnn(zz))) - h_a  # noqa: E731
    return brentq(f, h_a - 5.0, h_a, xtol=1e-13, rtol=4 * np.finfo(float).eps, maxiter=200)


def ray_polar_angle(model, h_a, z_end, R):
    """Polar angle [rad] at the centre between the tangent point and the point where a ray of impact height h_a
    reaches height z_end in a spherically symmetric atmosphere: phi = int a dr / (r sqrt(n^2 r^2 - a^2))
    (Bouguer: n r sin(angle to radial) = a). Substitution r = r0 + s^2 removes the endpoint singularity."""
    z0 = tangent_height(model, h_a, R)
    if z0 < getattr(model, "z_bot", -np.inf):
        raise ValueError(f"tangent point {z0:.3f} km below the profile grid (impact height {h_a} km)")
    l0 = float(model.lnn(z0))
    a = (R + z0) * np.exp(l0)

    def integrand(u):
        zz = z0 + u * u
        l = float(model.lnn(zz))
        d = u * u * np.exp(l) + (R + z0) * np.exp(l0) * np.expm1(l - l0)
        if d <= 0.0:
            return 0.0
        return a * 2.0 * u / ((R + zz) * np.sqrt(d * ((R + zz) * np.exp(l) + a)))

    val, _ = quad(integrand, 0.0, np.sqrt(z_end - z0), epsabs=0.0, epsrel=1e-10, limit=400)
    return val


# ---------------------------------------------------------------------------------- gradients
def gradients(plane2d, names=("N", "p", "T", "e")):
    """Centred differences: d/ds at fixed z [unit/km] and d/dz at fixed s [unit/km]."""
    s, z = plane2d.s.values, plane2d.z.values
    out = {}
    for n in names:
        a = plane2d[n].values
        out[f"d{n}_ds"] = np.gradient(a, s, axis=0)
        out[f"d{n}_dz"] = np.gradient(a, z, axis=1)
    return out


def partials(p, T, e, coeffs="SW53"):
    """dN/dp, dN/dT, dN/de at fixed point (N = k1 p/T + k2' e/T + k3 e/T^2)."""
    k1, k2p, k3 = er.COEFFS[coeffs]
    return k1 / T, -k1 * p / T ** 2 - k2p * e / T ** 2 - 2.0 * k3 * e / T ** 3, k2p / T + k3 / T ** 2


def decompose(p, T, e, dp, dT, de, coeffs="SW53"):
    """Contributions of p, T, e to a derivative of N (chain rule). Sum = dN (closure tested, T7)."""
    Np, NT, Ne = partials(p, T, e, coeffs)
    return {"p": Np * dp, "T": NT * dT, "e": Ne * de}


def split_T_term(p, T, e, dT, coeffs="SW53"):
    """The T term of ``decompose`` split into its dry (-k1 p/T^2) and wet (-k2' e/T^2 - 2 k3 e/T^3) parts."""
    k1, k2p, k3 = er.COEFFS[coeffs]
    return {"T_dry": -k1 * p / T ** 2 * dT, "T_wet": (-k2p * e / T ** 2 - 2.0 * k3 * e / T ** 3) * dT}


def critical_gradient(N, z, R_ref):
    """dN/dz [N-units/km] below which d(n r)/dr < 0 (super-refraction): dN/dz < -1e6 n / r."""
    return -(1e6 + N) / (R_ref + z)


def lnN_interpolator(s, z, lnN, kind="cubic"):
    """Continuous ln N(s, z) from a regular grid: interpolating bicubic spline or bilinear."""
    if kind == "cubic":
        sp = RectBivariateSpline(s, z, lnN, kx=3, ky=3, s=0)
        return lambda ss, zz: sp.ev(ss, zz)
    if kind == "linear":
        rg = RegularGridInterpolator((s, z), lnN, method="linear")
        return lambda ss, zz: rg(np.stack(np.broadcast_arrays(ss, zz), axis=-1))
    raise ValueError(kind)


def path_sigma(R_ref, H=H_PATH_KM):
    """Gaussian footprint of a ray about its tangent point: N(s) at fixed ray parameter ~ exp(-s^2/(2 R H))."""
    return np.sqrt(R_ref * H)


# ------------------------------------------------------------------------------ field validation
def thickness_residual_pct(F, it):
    """ERA5 hydrostatic consistency at hour index it (T11, evidence E2). For every pair of adjacent valid pressure
    levels, the ln p thickness predicted from the hypsometric equation with T_v linear in h between the two levels,
    minus ERA5's own, relative to ERA5's: 100 (dlnp_pred - dlnp_obs)/|dlnp_obs|. ERA5 built its geopotential from
    its full-resolution model-level temperatures, so a residual measures temperature structure that the two levels
    do not capture. Returns (residual [layer, lat, lon] with NaN where a level is below ground, p_lower, p_upper)."""
    o = np.argsort(-F["p"])
    p = F["p"][o]
    h = F["h"][it][o]
    Tv = er.virtual_temperature(F["T"][it][o], F["q"][it][o])
    valid = (p[:, None, None] < F["ps"][it][None])
    dh_m = (h[1:] - h[:-1]) * 1000.0
    G = (Tv[1:] - Tv[:-1]) / dh_m                                  # K/m
    with np.errstate(divide="ignore", invalid="ignore"):
        pred = np.where(np.abs(G) > 1e-12, -(er.G0 / (er.R_D * G)) * np.log(Tv[1:] / Tv[:-1]),
                        -er.G0 * dh_m / (er.R_D * Tv[:-1]))
    obs = np.log(p[1:] / p[:-1])[:, None, None]
    res = 100.0 * (pred - obs) / np.abs(obs)
    return np.where(valid[1:] & valid[:-1], res, np.nan), p[:-1], p[1:]


def relative_humidity_pct(T, q, p):
    """RH over liquid water (Tetens, IFS coefficients UNVERIFIED) [%]."""
    return 100.0 * er.vapour_pressure(q, p) / er.saturation_vapour_pressure(T)


def column_heights(z, lat_j, zmethod="ropp"):
    """Geopotential height [km] of the output grid in a column at latitude lat_j."""
    return C.to_geopotential(z, lat_j, zmethod)
