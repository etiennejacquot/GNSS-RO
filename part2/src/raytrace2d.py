"""Part 2: 2D geometric-optics ray tracer on the occultation plane.

Coordinates: polar (r, theta) about the centre of curvature `curv`, r = R + z, theta = s / R, with R the
plane's reference radius (rfict + rgeoid) and z the geometric height above the geoid; km and rad throughout.

Ray equations, written with beta = theta + phi (ray direction against a fixed axis):
    dz/dsigma = cos phi
    dtheta/dsigma = sin phi / r
    dbeta/dsigma = -sin phi d(ln n)/dz + cos phi (R / r) d(ln n)/ds [(1/r) d/dtheta = (R/r) d/ds]
beta changes only by refraction: with constant n it is exactly constant, so the bending alpha = delta beta carries no
geometric truncation error. A fourth state alpha_r = int -sin phi d(ln n)/dz dsigma is the radial-gradient part only
(the quantity ROPP integrates, eq 5.10); alpha - alpha_r is the contribution of the horizontal gradient term.
Integrator: classic RK4, fixed arc-length step h, vectorised over all rays and both legs of a plane.

Rays: launched at the tangent point (s = 0, height z_t) horizontally (phi = +-pi/2), traced outward along both
legs until z > z_top while rising. Leg + (s > 0) points to the GNSS transmitter, leg - (s < 0) to the LEO receiver. alpha = delta beta(+) - delta beta(-). Index a_t = n r at the launch point; asymptotic a_T, a_R = n r |sin phi|
at the exits (constant beyond z_top, where n is constant).
Flags (bitmask; alpha = NaN whenever a flag is set): see FLAGS.
"""
from __future__ import annotations

import time

import numpy as np

import era5_refractivity as er

FLAGS = {"NO_TANGENT": 1,    # d(n r)/dr <= 0 at the launch point: a horizontal ray there curves down faster than the Earth
         "TRAPPED": 2,       # z decreased on an outgoing leg: second turning point (ducted ray or multipath)
         "TERRAIN": 4,       # z below the local surface
         "NEAR_SURFACE": 8,  # the interpolation stencil used a node below a column's lowest valid level
         "NO_EXIT": 16,      # did not leave the domain within MAX_LEG_KM
         "MULTIPATH": 32}    # baseline index a_t not strictly increasing with z_t (several rays share an a)
PHYSICAL = 1 | 2 | 4 | 8 | 16
H_STEP_KM = 0.25             # production RK4 step (T21)
Z_TOP_KM = 120.0             # model top: grad ln n = 0 above (Part 1 column_model z_cut, T8)
Z_GRID_TOP_KM = 160.0        # stored column grid top (as atmosphere2d.TAIL_GRID_TOP_KM)
MAX_LEG_KM = 3000.0
H_FILL_KM = 7.0              # below a column's lowest valid level ln N continues with slope -1/H (stencil only)
INDICES = ("a_t", "a_mean", "a_T", "a_R")


def tangent_grid():
    """Launch heights z_t at s = 0 [km]: 20 m to 5 km, 50 m to 20 km, 100 m to 60 km (951 rays)."""
    return np.round(np.concatenate([np.arange(0.0, 5.0, 0.02), np.arange(5.0, 20.0, 0.05),
                                    np.arange(20.0, 60.0 + 1e-9, 0.1)]), 10)


def _cr_weights(t, ds):
    """Catmull-Rom (cubic Hermite, centred-difference slopes) weights for nodes i-1, i, i+1, i+2 and their s-derivative."""
    t2, t3 = t * t, t * t * t
    w = (0.5 * (-t + 2 * t2 - t3), 0.5 * (2 - 5 * t2 + 3 * t3), 0.5 * (t + 4 * t2 - 3 * t3), 0.5 * (-t2 + t3))
    wd = (0.5 * (-1 + 4 * t - 3 * t2) / ds, 0.5 * (-10 * t + 9 * t2) / ds, 0.5 * (1 + 8 * t - 9 * t2) / ds,
          0.5 * (-2 * t + 3 * t2) / ds)
    return w, wd


class Field2D:
    """ln n(s, z) and its gradient from columns of ln N on a uniform grid (uniform s, uniform z from z0).

    Vertical, per column: the slope-bounded scheme of atmosphere2d.TabulatedN (d ln N/dz piecewise linear between the
    cell midpoints, equal to each cell's secant slope there; no overshoot of slope jumps). Horizontal: Catmull-Rom in s
    of ln N and of d ln N/dz (the same weights, so d/dz of the interpolant is exact); d ln N/ds from the weight
    derivatives. Outside [s_lo, s_hi] the boundary column continues (d/ds = 0). grad ln n = 0 above z_top.
    """

    def __init__(self, s, z0, dz, lnN, R, z_surface=None, z_valid=None, z_top=Z_TOP_KM, s_max=None):
        s = np.asarray(s, float)
        lnN = np.asarray(lnN, float)
        if lnN.shape[0] != s.size or not np.all(np.isfinite(lnN)):
            raise ValueError("lnN must be finite with one row per column")
        d = np.diff(s)
        if s.size < 4 or not np.allclose(d, d[0], rtol=1e-9, atol=0):
            raise ValueError("columns must be uniformly spaced (>= 4)")
        if not (6000.0 < R < 7000.0):
            raise ValueError("R must be an Earth radius in km")
        self.s0, self.ds, self.ns = float(s[0]), float(d[0]), s.size
        self.z0, self.dz, self.nz = float(z0), float(dz), lnN.shape[1]
        self.R, self.z_top = float(R), float(z_top)
        sm = np.inf if s_max is None else float(s_max)
        self.s_lo, self.s_hi = max(self.s0, -sm), min(float(s[-1]), sm)
        m = np.diff(lnN, axis=1) / self.dz
        Mid = 0.5 * (lnN[:, 1:] + lnN[:, :-1])
        # ghost columns (edge copies) so every interval has a 4-column stencil
        self.m = np.concatenate([m[:1], m, m[-1:]])
        self.M = np.concatenate([Mid[:1], Mid, Mid[-1:]])
        self.nm = self.m.shape[1]
        self.s_nodes = s
        self.z_surface = np.full(s.size, -np.inf) if z_surface is None else np.asarray(z_surface, float)
        zv = np.full(s.size, -np.inf) if z_valid is None else np.asarray(z_valid, float)
        self.z_valid = np.concatenate([zv[:1], zv, zv[-1:]])

    # ---------------------------------------------------------------------------------------- constructors
    @classmethod
    def from_columns(cls, s, z, N, R, **kw):
        """Columns of N on (s, z); NaN below the surface (each column: NaN then finite). Below a column's lowest finite
        node ln N continues with slope -1/H_FILL_KM (stencil only; rays there are flagged NEAR_SURFACE)."""
        z = np.asarray(z, float)
        L = np.log(np.asarray(N, float))
        ok = np.isfinite(L)
        first = np.argmax(ok, axis=1)
        if not ok.any(axis=1).all():
            raise ValueError("a column has no valid level")
        for j in range(L.shape[0]):
            f = first[j]
            if not ok[j, f:].all():
                raise ValueError(f"column {j}: NaN above its lowest valid level")
            L[j, :f] = L[j, f] + (z[f] - z[:f]) / H_FILL_KM
        kw.setdefault("z_valid", z[first])
        return cls(s, z[0], z[1] - z[0], L, R, **kw)

    @classmethod
    def from_plane(cls, pl, z_top=Z_TOP_KM, s_max=None, z_grid_top=Z_GRID_TOP_KM):
        """The stored ERA5 plane (atmosphere2d.build_plane) with the background above each column's ERA5 top,
        exactly as atmosphere2d.column_model builds one column (T18c); see plane_columns."""
        s, zall, N = plane_columns(pl, z_grid_top)
        return cls.from_columns(s, zall, N, float(pl.attrs["R_ref_km"]), z_surface=pl.z_surface.values,
                                z_top=z_top, s_max=s_max)

    @classmethod
    def from_function(cls, Nfun, R, s, z, z_surface=None, **kw):
        """Sample N = Nfun(s, z) on the grid (NaN where z < z_surface(s))."""
        S, Z = np.meshgrid(np.asarray(s, float), np.asarray(z, float), indexing="ij")
        N = np.asarray(Nfun(S, Z), float)
        if z_surface is not None:
            N = np.where(Z < np.asarray(z_surface, float)[:, None], np.nan, N)
        return cls.from_columns(s, z, N, R, z_surface=z_surface, **kw)

    # ------------------------------------------------------------------------------------------ evaluation
    def surface(self, s):
        return np.interp(s, self.s_nodes, self.z_surface)

    def eval(self, s, z):
        """ln n, d(ln n)/dz, d(ln n)/ds at points (s, z) [km], and a mask: True where any grid node that enters the
        value or a derivative (non-zero weight) lies below its column's lowest valid level (fictitious fill values)."""
        s, z = np.asarray(s, float), np.asarray(z, float)
        sc = np.clip(s, self.s_lo, self.s_hi)
        x = (sc - self.s0) / self.ds
        i = np.clip(np.floor(x).astype(np.int64), 0, self.ns - 2)
        t = x - i
        w, wd = _cr_weights(t, self.ds)
        outside = s != sc
        u = (z - self.z0) / self.dz - 0.5
        k = np.floor(u).astype(np.int64)
        edge = (k < 0) | (k >= self.nm - 1)
        ke = np.where(k < 0, 0, self.nm - 1)
        kc = np.clip(k, 0, self.nm - 2)
        tz = np.where(edge, z - (self.z0 + (ke + 0.5) * self.dz), (u - kc) * self.dz)
        kk = np.where(edge, ke, kc)
        lnN = np.zeros_like(z)
        sl = np.zeros_like(z)
        ss = np.zeros_like(z)
        sub = np.zeros(z.shape, bool)
        z_node = self.z0 + kk * self.dz                  # lowest grid node used by the vertical scheme at z
        for q in range(4):
            col = i + q                       # padded index of node i - 1 + q
            mk = self.m[col, kk]
            Mk = self.M[col, kk]
            dm = np.where(edge, 0.0, self.m[col, np.minimum(kk + 1, self.nm - 1)] - mk)
            lq = Mk + mk * tz + dm * tz * tz / (2.0 * self.dz)
            sq = mk + dm * tz / self.dz
            lnN += w[q] * lq
            sl += w[q] * sq
            ss += np.where(outside, 0.0, wd[q]) * lq
            used = (w[q] != 0.0) | ((wd[q] != 0.0) & ~outside)
            sub |= used & (z_node < self.z_valid[col] - 1e-9)
        N = np.exp(lnN)
        f = 1e-6 * N / (1.0 + 1e-6 * N)
        top = z > self.z_top
        return np.log1p(1e-6 * N), np.where(top, 0.0, f * sl), np.where(top, 0.0, f * ss), sub


def plane_columns(pl, z_grid_top=Z_GRID_TOP_KM):
    """Columns of N on the field's 20 m grid continued to z_grid_top: field values where z < z_top_era5, the 
    background N_top exp(-k (h(z) - h_top)) above (NaN below the surface). Returns s, z, N[s, z]."""
    zf, s = pl.z.values, pl.s.values
    dz = float(zf[1] - zf[0])
    zall = np.round(np.arange(zf[0], z_grid_top + 0.5 * dz, dz), 10)
    T_top, q_top = pl.T_top.values, pl.q_top.values
    p_top = np.exp(pl.lnp_top.values)
    N_top = er.refractivity(p_top, T_top, er.vapour_pressure(q_top, p_top), pl.attrs["coeffs"])
    k = er.G0 * 1000.0 / (er.R_D * er.virtual_temperature(T_top, q_top))
    lat = pl.lat.values
    h = (er.somigliana_gravity(lat) / er.G0 * er.ropp_effective_radius(lat))[:, None] * zall[None, :] / \
        (er.ropp_effective_radius(lat)[:, None] + zall[None, :])
    N = N_top[:, None] * np.exp(-k[:, None] * (h - pl.h_top.values[:, None]))
    use_field = (np.arange(zall.size)[None, :] < zf.size) & (zall[None, :] < pl.z_top_era5.values[:, None])
    Nf = np.full((s.size, zall.size), np.nan)
    Nf[:, :zf.size] = pl.N.values
    return s, zall, np.where(use_field, Nf, N)


class AnalyticField:
    """Field from an analytic Nfun(s, z) -> (N, dN/ds, dN/dz); gradient zero where cut(s, z) is True (default z > z_top).
    No surface. For tests (T19, T22)."""

    def __init__(self, Nfun, R, z_top=Z_TOP_KM, cut=None):
        self.Nfun, self.R, self.z_top = Nfun, float(R), float(z_top)
        self.cut = (lambda s, z: z > self.z_top) if cut is None else cut

    def surface(self, s):
        return np.full(np.shape(s), -np.inf)

    def eval(self, s, z):
        N, dNs, dNz = self.Nfun(np.asarray(s, float), np.asarray(z, float))
        f = 1e-6 / (1.0 + 1e-6 * N)
        c = self.cut(s, z)
        return np.log1p(1e-6 * N), np.where(c, 0.0, f * dNz), np.where(c, 0.0, f * dNs), np.zeros(np.shape(z), bool)


# ------------------------------------------------------------------------------------------------ ray equations
def _rhs(field, y):
    """d/dsigma of the state (z, theta, beta, alpha_r)."""
    z, th, b = y[0], y[1], y[2]
    r = field.R + z
    phi = b - th
    sp, cp = np.sin(phi), np.cos(phi)
    _, gz, gs, _ = field.eval(th * field.R, z)
    return np.array([cp, sp / r, -sp * gz + cp * (field.R / r) * gs, -sp * gz])


def _no_tangent(field, z_t):
    """True where d(ln(n r))/dr <= 0 at the launch point (s = 0): 1/r + d ln n/dz <= 0 (super-refraction)."""
    _, gz, _, _ = field.eval(np.zeros_like(z_t), z_t)
    return 1.0 / (field.R + z_t) + gz <= 0.0


def bending_from_legs(db_plus, db_minus):
    """Total bending from the direction changes of the two legs (leg - runs towards -theta, so its delta beta < 0)."""
    return db_plus - db_minus


def integrate(field, y0, h=H_STEP_KM, mode="leg", max_len=MAX_LEG_KM, observer=None):
    """RK4 from states y0 [4, n] until each ray is above z_top and rising. mode 'leg' flags any descent (TRAPPED);
    'full' (reverse tracing) allows the descending half. Rays flagged TRAPPED or TERRAIN stop; NEAR_SURFACE rays
    continue (so that a later terrain hit is still detected) but stay flagged.
    observer(idx, y) is called after every step with the active ray indices and their new states.
    Returns the final states and the flags."""
    y = np.array(y0, float)
    n = y.shape[1]
    flags = np.zeros(n, np.int64)
    done = np.zeros(n, bool)
    for _ in range(int(np.ceil(max_len / h))):
        idx = np.flatnonzero(~done)
        if idx.size == 0:
            break
        ya = y[:, idx]
        k1 = _rhs(field, ya)
        k2 = _rhs(field, ya + 0.5 * h * k1)
        k3 = _rhs(field, ya + 0.5 * h * k2)
        k4 = _rhs(field, ya + h * k3)
        yn = ya + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y[:, idx] = yn
        if observer is not None:
            observer(idx, yn)
        zn, sn = yn[0], yn[1] * field.R
        f = np.zeros(idx.size, np.int64)
        if mode == "leg":
            f |= np.where(zn < ya[0], FLAGS["TRAPPED"], 0)
        f |= np.where(zn < field.surface(sn), FLAGS["TERRAIN"], 0)
        f |= np.where(field.eval(sn, zn)[3], FLAGS["NEAR_SURFACE"], 0)
        flags[idx] |= f
        rising = np.cos(yn[2] - yn[1]) > 0.0
        done[idx] = ((flags[idx] & (FLAGS["TRAPPED"] | FLAGS["TERRAIN"])) != 0) | ((zn > field.z_top) & rising)
    flags[~done] |= FLAGS["NO_EXIT"]
    return y, flags


def exit_impact(field, y):
    """n r |sin phi| at the exit state (n taken at min(z, z_top): n is constant above z_top)."""
    ln = field.eval(y[1] * field.R, np.minimum(y[0], field.z_top))[0]
    return (field.R + y[0]) * np.exp(ln) * np.abs(np.sin(y[2] - y[1]))


def monotone_mask(z_t, a, ok):
    """Rays (among ok) whose index a is above every lower ok ray's and below every higher ok ray's (z_t ascending)."""
    o = np.argsort(z_t)
    av = np.where(ok, a, np.nan)[o]
    avl, avh = np.where(np.isnan(av), -np.inf, av), np.where(np.isnan(av), np.inf, av)
    lo = np.concatenate(([-np.inf], np.maximum.accumulate(avl)[:-1]))        # max over lower rays
    hi = np.concatenate((np.minimum.accumulate(avh[::-1])[::-1][1:], [np.inf]))  # min over higher rays
    keep = np.isfinite(av) & (av > lo) & (av < hi)
    out = np.zeros(z_t.size, bool)
    out[o] = keep
    return out


def trace_plane(field, z_t=None, h=H_STEP_KM, observer=None):
    """Trace one plane: rays launched at s = 0 at heights z_t (default tangent_grid()). Returns a dict of arrays:
    z_t, a_t, a_T, a_R, a_mean (km, impact parameters), alpha, alpha_r (rad; NaN if flagged), flags, mono_<index>,
    and runtime_s."""
    t0 = time.perf_counter()
    z_t = tangent_grid() if z_t is None else np.asarray(z_t, float)
    n = z_t.size
    ln0 = field.eval(np.zeros(n), z_t)[0]
    a_t = (field.R + z_t) * np.exp(ln0)
    flags = np.where(_no_tangent(field, z_t), FLAGS["NO_TANGENT"], 0).astype(np.int64)
    zs0 = field.surface(np.zeros(n))
    flags |= np.where(z_t < zs0, FLAGS["TERRAIN"], 0)
    flags |= np.where(field.eval(np.zeros(n), z_t)[3], FLAGS["NEAR_SURFACE"], 0)
    go = flags == 0
    zz = np.concatenate([z_t[go], z_t[go]])
    m = int(go.sum())
    y0 = np.array([zz, np.zeros(2 * m), np.concatenate([np.full(m, 0.5 * np.pi), np.full(m, -0.5 * np.pi)]),
                   np.zeros(2 * m)])
    y, f = integrate(field, y0, h, "leg", observer=observer)
    flags[go] |= f[:m] | f[m:]
    db, dr = y[2] - y0[2], y[3]
    alpha, alpha_r, a_T, a_R = (np.full(n, np.nan) for _ in range(4))
    alpha[go] = bending_from_legs(db[:m], db[m:])
    alpha_r[go] = dr[:m] - dr[m:]
    a_T[go] = exit_impact(field, y[:, :m])
    a_R[go] = exit_impact(field, y[:, m:])
    phys_ok = (flags & PHYSICAL) == 0
    a_T[~phys_ok] = np.nan                     # stopped inside the atmosphere or fictitious field: no asymptote
    a_R[~phys_ok] = np.nan
    a_mean = 0.5 * (a_T + a_R)
    out = {"z_t": z_t, "a_t": a_t, "a_T": a_T, "a_R": a_R, "a_mean": a_mean}
    for k in INDICES:
        out[f"mono_{k}"] = monotone_mask(z_t, out[k], phys_ok)
    flags |= np.where(phys_ok & ~out["mono_a_t"], FLAGS["MULTIPATH"], 0)
    bad = flags != 0
    alpha[bad] = np.nan
    alpha_r[bad] = np.nan
    out.update({"alpha": alpha, "alpha_r": alpha_r, "flags": flags, "R": field.R, "h": h,
                "exit_states": y, "go": go, "runtime_s": time.perf_counter() - t0})
    return out


# ------------------------------------------------------------------------------------- use of a traced plane
def usable(res, index="a_t"):
    """Rays usable for the Abel inversion with this index: unflagged and monotone."""
    return (res["flags"] == 0) & res[f"mono_{index}"]


def lowest_usable(res, index="a_t"):
    """Lowest z_t such that every ray at or above it is usable with this index (contiguous from the top) [km]."""
    z, ok = res["z_t"], usable(res, index)
    bad = z[~ok]
    above = z[ok & (z > (bad.max() if bad.size else -np.inf))]
    return float(above.min()) if above.size else np.nan


def abel_input(res, index="a_t", z_min=1.0, gate=True):
    """(impact height a - R [km], alpha [rad]) ascending, for part1 abel_invert with the plane's R.
    gate=True: rays with z_t >= z_min; any flagged or non-monotone one raises.
    gate=False: bad rays are excluded, and only the contiguous usable range from the top is used
    (z_t >= max(z_min, lowest_usable)), so the inversion never interpolates across a gap left by excluded rays."""
    if index not in INDICES:
        raise ValueError(index)
    ok = usable(res, index)
    if gate:
        sel = res["z_t"] >= z_min
        if np.any(sel & ~ok):
            zb = res["z_t"][sel & ~ok]
            raise ValueError(f"{int(zb.size)} flagged/non-monotone rays at z_t >= {z_min} km (lowest {zb.min():.3f}, "
                             f"highest {zb.max():.3f} km): stop-gate")
    else:
        sel = res["z_t"] >= max(z_min, lowest_usable(res, index))
    good = sel & ok
    a = res[index][good]
    o = np.argsort(a)
    return a[o] - res["R"], res["alpha"][good][o]


def plane_summary(res):
    """Flag counts by type and, per index, the lowest usable tangent height."""
    z, bad = res["z_t"], res["flags"] != 0
    zb = z[bad]
    out = {"n_rays": int(z.size), "n_flagged": int(bad.sum()),
           "z_highest_flagged_km": float(zb.max()) if zb.size else np.nan, "runtime_s": res["runtime_s"]}
    for k in INDICES:
        out[f"z_lowest_usable_{k}_km"] = lowest_usable(res, k)
    for name, bit in FLAGS.items():
        out[f"n_{name}"] = int(((res["flags"] & bit) != 0).sum())
    for k in INDICES[1:]:
        out[f"n_nonmono_{k}"] = int((~res[f"mono_{k}"] & ((res["flags"] & PHYSICAL) == 0)).sum())
    return out
