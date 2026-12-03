"""Part 2: validation of the 2D ray tracer
and the traced G11 planes (L137 baseline, 37PL sensitivity).

Inputs: data/processed/plane_G11_L137.nc, data/processed/plane_G11.nc.
Outputs: results/raytrace_validation.csv (one row per criterion), raytrace_spherical.csv (T18b per ray), raytrace_convergence.csv (T21),
raytrace_rays_G11_L137.csv, raytrace_rays_G11_37PL.csv (every ray, all indices and flags), raytrace_plane_summary.csv,
raytrace_runtime.csv (wall-clock; machine-dependent, not reproducible byte for byte).
Usage (from part2/): ../.venv/bin/python -I src/raytrace_validate.py > results/raytrace_validate_stdout.txt (exit 1 if any fails)
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import atmosphere2d as A  # noqa: E402
import raytrace2d as RT  # noqa: E402
from part1.src.forward_model import ExponentialN, forward_alpha  # noqa: E402

RES, PROC = Path("results"), Path("data/processed")
PLANES = {"L137": PROC / "plane_G11_L137.nc", "37PL": PROC / "plane_G11.nc"}
N0, H0 = 300.0, 7.0
D_CENTRE_KM = 20.0                       # T19: displacement of the synthetic atmosphere's centre along s
S_GRID = np.arange(-1250.0, 1250.0 + 1e-9, 5.0)
ZT_SPH = np.round(np.concatenate([np.arange(1.0, 10.0, 0.25), np.arange(10.0, 60.0 + 1e-9, 2.5)]), 10)   # 57 rays
ZT_ANALYTIC = np.round(np.concatenate([np.arange(1.0, 10.0, 0.5), np.arange(10.0, 60.0 + 1e-9, 5.0)]), 10)


def zgrid(top=RT.Z_GRID_TOP_KM, dz=0.02):
    return np.round(np.arange(0.0, top + 0.5 * dz, dz), 10)


def load_plane(name="L137"):
    return xr.open_dataset(PLANES[name]).load()


def rel(x, ref):
    return np.abs(np.asarray(x) / np.asarray(ref) - 1.0)


class ExpCut(ExponentialN):
    """Part 1's exponential profile with the gradient set to zero above z_cut (the tracer's model top)."""

    def __init__(self, z_cut=np.inf):
        super().__init__(N0, H0)
        self.z_cut = z_cut

    def dlnn_dz(self, z):
        z = np.asarray(z, float)
        return np.where(z > self.z_cut, 0.0, super().dlnn_dz(z))


def part1_alpha(model, h_a, R):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # quad round-off warnings at 1e-12
        return forward_alpha(model, h_a, R=R)


class Tracker:
    """Observer for trace_plane when every ray is traced: max |n r sin(phi) - a_t| along each ray (T24) and the
    deviation from the straight line through the launch point (T17)."""

    def __init__(self, field, z_t, h):
        self.f, self.h = field, h
        m = z_t.size
        self.r_t = np.concatenate([field.R + z_t] * 2)
        self.a_t = self.r_t * np.exp(np.concatenate([field.eval(np.zeros(m), z_t)[0]] * 2))
        self.sign = np.concatenate([np.ones(m), -np.ones(m)])
        self.sigma = np.zeros(2 * m)
        self.da = np.zeros(2 * m)
        self.cross = np.zeros(2 * m)
        self.along = np.zeros(2 * m)

    def __call__(self, idx, y):
        self.sigma[idx] += self.h
        r = self.f.R + y[0]
        ln = self.f.eval(y[1] * self.f.R, np.minimum(y[0], self.f.z_top))[0]
        a = r * np.exp(ln) * np.abs(np.sin(y[2] - y[1]))
        self.da[idx] = np.maximum(self.da[idx], np.abs(a - self.a_t[idx]))
        self.cross[idx] = np.maximum(self.cross[idx], np.abs(r * np.cos(y[1]) - self.r_t[idx]))
        self.along[idx] = np.maximum(self.along[idx], np.abs(r * np.sin(y[1]) - self.sign[idx] * self.sigma[idx]))


# ------------------------------------------------------------------------------------------------- tests
def t17_constant(R, z_t=ZT_ANALYTIC, h=RT.H_STEP_KM):
    F = RT.Field2D.from_function(lambda S, Z: N0 + 0.0 * S * Z, R, S_GRID, zgrid())
    tr = Tracker(F, z_t, h)
    res = RT.trace_plane(F, z_t, h, observer=tr)
    assert res["go"].all()
    return {"max_abs_alpha_rad": np.nanmax(np.abs(res["alpha"])),
            "max_path_cross_dev_km": tr.cross.max(), "max_path_along_dev_km": tr.along.max(),
            "max_abs_aT_minus_at_km": np.nanmax(np.abs(res["a_T"] - res["a_t"])),
            "max_abs_aR_minus_at_km": np.nanmax(np.abs(res["a_R"] - res["a_t"])), "flags": int(res["flags"].max())}


def t18a_exponential(R, z_t=ZT_ANALYTIC, h=RT.H_STEP_KM):
    F = RT.Field2D.from_function(lambda S, Z: N0 * np.exp(-Z / H0) + 0.0 * S, R, S_GRID, zgrid())
    tr = Tracker(F, z_t, h)
    res = RT.trace_plane(F, z_t, h, observer=tr)
    assert res["go"].all(), "Tracker indices assume every ray is launched"
    ref = part1_alpha(ExpCut(F.z_top), res["a_t"] - R, R)
    return {"max_rel_alpha": rel(res["alpha"], ref).max(), "max_da_along_ray_km": tr.da.max(),
            "flags": int(res["flags"].max())}


def symmetric_plane(pl):
    j0 = int(np.argmin(np.abs(pl.s.values)))
    return pl.isel(s=np.full(pl.s.size, j0)).assign_coords(s=pl.s.values), j0


def t18b_spherical_era5(pl, z_t=ZT_SPH, h=RT.H_STEP_KM):
    sym, j0 = symmetric_plane(pl)
    F = RT.Field2D.from_plane(sym)
    tr = Tracker(F, z_t, h)
    res = RT.trace_plane(F, z_t, h, observer=tr)
    assert res["go"].all(), "Tracker indices assume every ray is launched"
    col = A.column_model(pl, j0)
    R = F.R
    for ha in res["a_t"] - R:                              # guard: tangent point inside the profile grid
        if A.tangent_height(col, ha, R) < col.z_bot:
            raise ValueError("tangent point below the column grid")
    ref = part1_alpha(col, res["a_t"] - R, R)
    df = pd.DataFrame({"z_t_km": z_t, "impact_height_km": res["a_t"] - R, "alpha_2d_rad": res["alpha"],
                       "alpha_part1_rad": ref, "rel_diff": res["alpha"] / ref - 1.0, "max_da_along_ray_km": np.maximum(tr.da[:z_t.size], tr.da[z_t.size:]), "flags": res["flags"]})
    return df


def t18c_columns(pl, cols=(0, 100, 250, 400, 500)):
    F = RT.Field2D.from_plane(pl)
    worst_l, worst_g = 0.0, 0.0
    for j in cols:
        c = A.column_model(pl, j)
        zz = np.linspace(c.z_bot + 2 * F.dz, 150.0, 3001)
        ln, gz, _, _ = F.eval(np.full(zz.size, float(pl.s.values[j])), zz)
        ref_g = c.dlnn_dz(zz)
        worst_l = max(worst_l, rel(ln, c.lnn(zz)).max())
        nz = ref_g != 0
        worst_g = max(worst_g, rel(gz[nz], ref_g[nz]).max(), np.abs(gz[~nz]).max(initial=0.0))
    return {"max_rel_lnn": worst_l, "max_rel_dlnn_dz": worst_g}


def displaced(R, d=D_CENTRE_KM):
    """Exponential atmosphere spherically symmetric about c = (d, 0) in the plane's Cartesian frame (origin curv, y
    through s = 0): N = N0 exp(-(rho - R)/H), rho = |P - c|. In plane coordinates it has horizontal gradients.
    Returns Nfun(s, z) -> (N, dN/ds, dN/dz) and zc(s, z) = rho - R."""
    def geo(s, z):
        th = s / R
        r = R + z
        x, y = r * np.sin(th) - d, r * np.cos(th)
        rho = np.hypot(x, y)
        return th, r, x, y, rho

    def Nfun(s, z):
        th, r, x, y, rho = geo(s, z)
        N = N0 * np.exp(-(rho - R) / H0)
        drho_dr = (x * np.sin(th) + y * np.cos(th)) / rho
        drho_dth = (x * r * np.cos(th) - y * r * np.sin(th)) / rho
        return N, -N / H0 * drho_dth / R, -N / H0 * drho_dr

    def zc(s, z):
        return geo(s, z)[4] - R
    return Nfun, zc


def displaced_reference(R, z_t, z_cut=np.inf, d=D_CENTRE_KM):
    """Exact bending for rays launched horizontally at (s = 0, z_t): Part 1 forward_alpha about the displaced centre at
    the ray's impact parameter about it, b = n(P) * (distance from c to the launch tangent line) = n(P) (R + z_t)."""
    Nfun, _ = displaced(R, d)
    n = 1.0 + 1e-6 * Nfun(np.zeros_like(z_t), z_t)[0]
    b = n * (R + z_t)
    return part1_alpha(ExpCut(z_cut), b - R, R)


def t19_displaced(R, z_t=ZT_ANALYTIC, h=RT.H_STEP_KM):
    Nfun, zc = displaced(R)
    Fa = RT.AnalyticField(Nfun, R, z_top=RT.Z_TOP_KM + D_CENTRE_KM + 5.0, cut=lambda s, z: zc(s, z) > RT.Z_TOP_KM)
    ra = RT.trace_plane(Fa, z_t, h)
    ref_cut = displaced_reference(R, z_t, RT.Z_TOP_KM)
    Fg = RT.Field2D.from_function(lambda S, Z: Nfun(S, Z)[0], R, S_GRID, zgrid(), z_top=RT.Z_GRID_TOP_KM)
    rg = RT.trace_plane(Fg, z_t, h)
    ref = displaced_reference(R, z_t)
    return {"analytic_max_rel": rel(ra["alpha"], ref_cut).max(), "gridded_max_rel": rel(rg["alpha"], ref).max(),
            "horizontal_term_share_max": np.nanmax(np.abs(1 - ra["alpha_r"] / ra["alpha"])),
            "aT_minus_aR_max_km": np.nanmax(np.abs(ra["a_T"] - ra["a_R"])),
            "flags": int(max(ra["flags"].max(), rg["flags"].max()))}


class CentreInvariant:
    """Observer for T19b: b_c = n |(P - c) x u| about the displaced centre c = (d, 0) at every step (u = (sin beta,
    cos beta) is the ray direction in the plane's Cartesian frame). In that atmosphere b_c is exactly conserved, so this
    checks the horizontal-gradient term and the R/r factor directly, which fix a_T and a_R."""

    def __init__(self, field, z_t, d=D_CENTRE_KM):
        self.f, self.d = field, d
        n = 1.0 + 1e-6 * field.Nfun(np.zeros_like(z_t), z_t)[0]
        self.b = np.concatenate([n * (field.R + z_t)] * 2)
        self.dev = np.zeros(2 * z_t.size)

    def __call__(self, idx, y):
        r, th, be = self.f.R + y[0], y[1], y[2]
        px, py = r * np.sin(th), r * np.cos(th)
        n = np.exp(self.f.eval(th * self.f.R, y[0])[0])
        bc = n * np.abs((px - self.d) * np.cos(be) - py * np.sin(be))
        # only where the medium is the spherical one: above the cut the gradient is zeroed by convention while n keeps
        # varying (n - 1 ~ 1e-11 at 120 km, i.e. ~7e-8 km in b), so b_c is not an invariant there (as T24 uses n(z_top))
        inside = np.hypot(px - self.d, py) - self.f.R <= RT.Z_TOP_KM
        self.dev[idx] = np.maximum(self.dev[idx], np.where(inside, np.abs(bc - self.b[idx]), 0.0))


def t19b_centre_invariant(R, z_t=ZT_ANALYTIC, h=RT.H_STEP_KM):
    """ max |b_c - b| along every ray, analytic displaced field."""
    Nfun, zc = displaced(R)
    Fa = RT.AnalyticField(Nfun, R, z_top=RT.Z_TOP_KM + D_CENTRE_KM + 5.0, cut=lambda s, z: zc(s, z) > RT.Z_TOP_KM)
    ob = CentreInvariant(Fa, z_t)
    res = RT.trace_plane(Fa, z_t, h, observer=ob)
    assert res["go"].all()
    return {"max_dev_km": ob.dev.max(), "aT_minus_at_max_m": 1e3 * np.nanmax(np.abs(res["a_T"] - res["a_t"])),
            "flags": int(res["flags"].max())}


def t20_reverse(F, z_t=ZT_SPH, h=RT.H_STEP_KM):
    res = RT.trace_plane(F, z_t, h)
    m = int(res["go"].sum())
    yp, ym = res["exit_states"][:, :m], res["exit_states"][:, m:]
    y0 = yp.copy()
    y0[2] = yp[2] + np.pi                    # reversed direction at the GNSS-side exit
    y0[3] = 0.0
    y, flags = RT.integrate(F, y0, h, "full", max_len=2 * RT.MAX_LEG_KM)
    alpha_rev = -(y[2] - y0[2])
    a_rev = RT.exit_impact(F, y)
    ok = res["flags"][res["go"]] == 0
    return {"max_rel_alpha": rel(alpha_rev[ok], res["alpha"][res["go"]][ok]).max(),
            "max_abs_exit_a_km": np.abs(a_rev[ok] - res["a_R"][res["go"]][ok]).max(),
            "max_abs_exit_dir_rad": np.abs(np.angle(np.exp(1j * (y[2] - ym[2]))))[ok].max(), "flags": int(flags.max())}


def t21_convergence(F, h=RT.H_STEP_KM):
    r1, r2 = RT.trace_plane(F, None, h), RT.trace_plane(F, None, h / 2)
    df = pd.DataFrame({"z_t_km": r1["z_t"], "alpha_h": r1["alpha"], "alpha_h2": r2["alpha"],
                       "rel_diff": r1["alpha"] / r2["alpha"] - 1.0, "d_aT_km": r1["a_T"] - r2["a_T"],
                       "d_aR_km": r1["a_R"] - r2["a_R"], "flags_h": r1["flags"], "flags_h2": r2["flags"]})
    return df, r1


def t22_refinement(R, z_t=ZT_ANALYTIC, h=RT.H_STEP_KM, z_top=125.0):
    Nfun, _ = displaced(R)
    ref = RT.trace_plane(RT.AnalyticField(Nfun, R, z_top=z_top), z_t, h)["alpha"]
    out = {}
    for name, ds, dz in (("5km_20m", 5.0, 0.02), ("2.5km_10m", 2.5, 0.01)):
        s = np.arange(-1250.0, 1250.0 + 1e-9, ds)
        F = RT.Field2D.from_function(lambda S, Z: Nfun(S, Z)[0], R, s, zgrid(z_top + 5.0, dz), z_top=z_top)
        out[name] = rel(RT.trace_plane(F, z_t, h)["alpha"], ref).max()
        del F
    out["ratio"] = out["5km_20m"] / out["2.5km_10m"]
    return out


def structured(R, A_amp=0.1, z1=2.0, w=0.4, L=300.0):
    """T22b (supplementary, added AFTER T22 failed at the numerical floor; not pre-registered): the displaced
    exponential times (1 + A g(z) c(s)), g = exp(-((z - z1)/w)^2), c = 1 + 0.5 sin(2 pi s/L): vertical structure on a
    0.4 km scale and horizontal structure on 300 km, sub-critical everywhere (min dN/dz ~ -80 N/km)."""
    Ef, _ = displaced(R)

    def Nfun(s, z):
        E, dEs, dEz = Ef(s, z)
        g = np.exp(-((z - z1) / w) ** 2)
        c = 1.0 + 0.5 * np.sin(2 * np.pi * s / L)
        Q = 1.0 + A_amp * g * c
        dQz = A_amp * c * g * (-2.0 * (z - z1) / w ** 2)
        dQs = A_amp * g * 0.5 * (2 * np.pi / L) * np.cos(2 * np.pi * s / L)
        return E * Q, dEs * Q + E * dQs, dEz * Q + E * dQz
    return Nfun


def t22b_structured(R, z_t=ZT_ANALYTIC, h=RT.H_STEP_KM, z_top=125.0):
    Nfun = structured(R)
    ref = RT.trace_plane(RT.AnalyticField(Nfun, R, z_top=z_top), z_t, h)["alpha"]
    out = {}
    for name, ds, dz in (("5km_20m", 5.0, 0.02), ("2.5km_10m", 2.5, 0.01)):
        s = np.arange(-1250.0, 1250.0 + 1e-9, ds)
        F = RT.Field2D.from_function(lambda S, Z: Nfun(S, Z)[0], R, s, zgrid(z_top + 5.0, dz), z_top=z_top)
        out[name] = rel(RT.trace_plane(F, z_t, h)["alpha"], ref).max()
        del F
    out["ratio"] = out["5km_20m"] / out["2.5km_10m"]
    return out


def t23_domain(pl, base_res, h=RT.H_STEP_KM):
    z_t = base_res["z_t"]
    rt = RT.trace_plane(RT.Field2D.from_plane(pl, z_top=140.0), z_t, h)
    rs = RT.trace_plane(RT.Field2D.from_plane(pl, s_max=1000.0), z_t, h)
    k = (z_t >= 1.0) & (z_t <= 45.0)
    k60 = z_t >= 1.0
    return {"ztop140_max_rel_le45": rel(rt["alpha"][k], base_res["alpha"][k]).max(),
            "ztop140_max_rel_le60": rel(rt["alpha"][k60], base_res["alpha"][k60]).max(),
            "smax1000_max_rel": rel(rs["alpha"][k60], base_res["alpha"][k60]).max()}


def duct_profile(z):
    """Exponential with a super-critical layer: dN/dz = -250 N/km between 1.0 and 1.2 km (critical ~ -157 N/km)."""
    N1 = N0 * np.exp(-1.0 / H0)
    return np.where(z < 1.0, N0 * np.exp(-z / H0),
                    np.where(z <= 1.2, N1 - 250.0 * (z - 1.0), (N1 - 50.0) * np.exp(-(z - 1.2) / H0)))


def t25_flags(R, h=RT.H_STEP_KM):
    z_t = np.round(np.arange(0.04, 3.0 + 1e-9, 0.02), 10)
    F = RT.Field2D.from_function(lambda S, Z: duct_profile(Z) + 0.0 * S, R, S_GRID, zgrid())
    res = RT.trace_plane(F, z_t, h)
    zf = np.arange(0.0, 6.0, 0.001)                         # expected sets from x = n r on a 1 m grid
    ln, gz, _, _ = F.eval(np.zeros(zf.size), zf)
    x = (R + zf) * np.exp(ln)
    no_tan_f = 1.0 / (R + zf) + gz <= 0.0
    min_above = np.minimum.accumulate(x[::-1])[::-1]
    min_above = np.concatenate((min_above[1:], [np.inf]))
    trapped_f = ~no_tan_f & (x >= min_above)
    exp_nt = np.interp(z_t, zf, no_tan_f.astype(float)) > 0.5
    exp_tr = np.interp(z_t, zf, trapped_f.astype(float)) > 0.5

    def near_boundary(mask_f):
        edges = zf[1:][np.diff(mask_f.astype(int)) != 0]
        return np.array([np.any(np.abs(edges - v) <= 0.02 + 1e-9) for v in z_t])
    got_nt = (res["flags"] & RT.FLAGS["NO_TANGENT"]) != 0
    got_tr = (res["flags"] & RT.FLAGS["TRAPPED"]) != 0
    mis_nt = (got_nt != exp_nt) & ~near_boundary(no_tan_f)
    mis_tr = (got_tr != exp_tr) & ~near_boundary(trapped_f)
    # terrain: a 0.5 km Gaussian hill centred 30 km from the tangent point
    zs = 0.5 * np.exp(-((S_GRID - 30.0) / 15.0) ** 2)
    Ft = RT.Field2D.from_function(lambda S, Z: N0 * np.exp(-Z / H0) + 0.0 * S, R, S_GRID, zgrid(), z_surface=zs)
    zt2 = np.round(np.arange(0.04, 1.5 + 1e-9, 0.02), 10)
    rt = RT.trace_plane(Ft, zt2, h)
    terr = (rt["flags"] & RT.FLAGS["TERRAIN"]) != 0
    surf_any = (rt["flags"] & (RT.FLAGS["TERRAIN"] | RT.FLAGS["NEAR_SURFACE"])) != 0
    finite_flagged = int(np.isfinite(res["alpha"][res["flags"] != 0]).sum() + np.isfinite(rt["alpha"][rt["flags"] != 0]).sum())
    return {"n_no_tangent": int(got_nt.sum()), "n_trapped": int(got_tr.sum()),
            "no_tangent_range_km": f"{z_t[got_nt].min():.2f}..{z_t[got_nt].max():.2f}" if got_nt.any() else "",
            "trapped_range_km": f"{z_t[got_tr].min():.2f}..{z_t[got_tr].max():.2f}" if got_tr.any() else "",
            "mismatch_no_tangent": int(mis_nt.sum()), "mismatch_trapped": int(mis_tr.sum()),
            "terrain_all_flagged_le_0.3km": bool(terr[zt2 <= 0.3].all()),
            "terrain_none_flagged_ge_0.6km": bool(not surf_any[zt2 >= 0.6].any()),
            "terrain_highest_flagged_km": float(zt2[terr].max()) if terr.any() else np.nan,
            "finite_alpha_on_flagged": finite_flagged,
            "surface_flag_all_le_0.3km": bool(surf_any[zt2 <= 0.3].all()),
            "launch_near_surface_max_km": float(zt2[~rt["go"]].max()) if (~rt["go"]).any() else np.nan}


# ------------------------------------------------------------------------------------------------- main
def rays_table(res):
    R = res["R"]
    df = pd.DataFrame({"z_t_km": res["z_t"], "h_at_km": res["a_t"] - R, "h_aT_km": res["a_T"] - R,
                       "h_aR_km": res["a_R"] - R, "h_amean_km": res["a_mean"] - R, "alpha_rad": res["alpha"],
                       "alpha_r_rad": res["alpha_r"], "flags": res["flags"]})
    for k in RT.INDICES:
        df[f"mono_{k}"] = res[f"mono_{k}"].astype(int)
    return df


def index_spread(df, plane):
    """Per band of z_t (unflagged rays): max |a_T - a_t|, |a_R - a_t|, |a_mean - a_t| [m] and max |alpha - alpha_r|/alpha."""
    rows = []
    ok = df["flags"] == 0
    for lo, hi in ((1, 5), (5, 10), (10, 20), (20, 60.01)):
        k = ok & (df.z_t_km >= lo) & (df.z_t_km < hi)
        rows.append({"plane": plane, "band_km": f"{lo}-{int(hi)}", "n_rays": int(k.sum()),
                     "max_abs_aT_minus_at_m": 1e3 * np.abs(df.h_aT_km - df.h_at_km)[k].max(),
                     "max_abs_aR_minus_at_m": 1e3 * np.abs(df.h_aR_km - df.h_at_km)[k].max(),
                     "max_abs_amean_minus_at_m": 1e3 * np.abs(df.h_amean_km - df.h_at_km)[k].max(),
                     "rms_amean_minus_at_m": 1e3 * np.sqrt(np.mean((df.h_amean_km - df.h_at_km)[k] ** 2)),
                     "max_horizontal_term_share": np.abs(1 - df.alpha_r_rad / df.alpha_rad)[k].max()})
    return rows


def main():
    pd.set_option("display.width", 200)
    rows = []

    def add(test, quantity, value, limit, ok):
        rows.append({"test": test, "quantity": quantity, "value": value, "limit": limit, "pass": bool(ok)})
        print(f"{test:4s} {quantity:34s} {value!s:>24s}  limit {limit!s:>10s}  {'PASS' if ok else 'FAIL'}")

    pl = load_plane("L137")
    R = float(pl.attrs["R_ref_km"])
    timing = []

    r = t17_constant(R)
    add("T17", "max |alpha| (rad)", f"{r['max_abs_alpha_rad']:.3e}", 1e-12, r["max_abs_alpha_rad"] <= 1e-12)
    add("T17", "max cross-track path dev (km)", f"{r['max_path_cross_dev_km']:.3e}", 1e-8, r["max_path_cross_dev_km"] <= 1e-8)
    add("T17", "max along-track path dev (km)", f"{r['max_path_along_dev_km']:.3e}", 1e-8, r["max_path_along_dev_km"] <= 1e-8)
    add("T17", "max |a_T - a_t| (km)", f"{r['max_abs_aT_minus_at_km']:.3e}", 1e-9, r["max_abs_aT_minus_at_km"] <= 1e-9)
    add("T17", "max |a_R - a_t| (km)", f"{r['max_abs_aR_minus_at_km']:.3e}", 1e-9, r["max_abs_aR_minus_at_km"] <= 1e-9)

    r = t18a_exponential(R)
    add("T18a", "exponential: max rel vs Part 1", f"{r['max_rel_alpha']:.3e}", 1e-7, r["max_rel_alpha"] <= 1e-7)
    add("T24", "exponential: max |a - a_t| (km)", f"{r['max_da_along_ray_km']:.3e}", 1e-8, r["max_da_along_ray_km"] <= 1e-8)

    sph = t18b_spherical_era5(pl)
    sph.to_csv(RES / "raytrace_spherical.csv", index=False, float_format="%.10g")
    v = np.abs(sph.rel_diff).max() if (sph["flags"] == 0).all() else np.inf    # no flagged ray may drop out
    add("T18b", "L137 s=0 sym: max rel vs Part 1", f"{v:.3e}", 2e-5, v <= 2e-5)
    v = sph.max_da_along_ray_km.max()
    add("T24", "L137 s=0 sym: max |a - a_t| (km)", f"{v:.3e}", 2e-5, v <= 2e-5)

    r = t18c_columns(pl)
    add("T18c", "column = column_model: ln n", f"{r['max_rel_lnn']:.3e}", 1e-12, r["max_rel_lnn"] <= 1e-12)
    add("T18c", "column = column_model: dln n/dz", f"{r['max_rel_dlnn_dz']:.3e}", 1e-12, r["max_rel_dlnn_dz"] <= 1e-12)

    r = t19_displaced(R)
    add("T19", "displaced centre analytic: max rel", f"{r['analytic_max_rel']:.3e}", 1e-6, r["analytic_max_rel"] <= 1e-6)
    add("T19", "displaced centre gridded: max rel", f"{r['gridded_max_rel']:.3e}", 1e-4, r["gridded_max_rel"] <= 1e-4)
    r19b = t19b_centre_invariant(R)
    add("T19b", "(post review) |b_c - b| along ray (km)", f"{r19b['max_dev_km']:.3e}", 1e-8, r19b["max_dev_km"] <= 1e-8)
    print(f"     (diagnostic) T19b max |a_T - a_t| = {r19b['aT_minus_at_max_m']:.1f} m is fixed by the conserved b_c")
    print(f"     (diagnostic) T19 horizontal-term share max {r['horizontal_term_share_max']:.3e}, "
          f"max |a_T - a_R| {r['aT_minus_aR_max_km']:.4f} km")

    F = RT.Field2D.from_plane(pl)
    r = t20_reverse(F)
    add("T20", "reverse: max rel alpha", f"{r['max_rel_alpha']:.3e}", 1e-7, r["max_rel_alpha"] <= 1e-7)
    add("T20", "reverse: max |a_rev - a_R| (km)", f"{r['max_abs_exit_a_km']:.3e}", 1e-6, r["max_abs_exit_a_km"] <= 1e-6)
    print(f"     (diagnostic) T20 exit direction difference {r['max_abs_exit_dir_rad']:.3e} rad")

    conv, base = t21_convergence(F)
    conv.to_csv(RES / "raytrace_convergence.csv", index=False, float_format="%.10g")
    k = (conv.z_t_km >= 1.0) & (conv.flags_h == 0) & (conv.flags_h2 == 0)
    v = np.abs(conv.rel_diff[k]).max()
    add("T21", "h 0.25 vs 0.125: max rel (z_t>=1)", f"{v:.3e}", 2e-5, v <= 2e-5)
    v = max(np.abs(conv.d_aT_km[k]).max(), np.abs(conv.d_aR_km[k]).max())
    add("T21", "h 0.25 vs 0.125: max |d a_T,R| (km)", f"{v:.3e}", 1e-4, v <= 1e-4)
    print(f"     (diagnostic) flags identical at both steps: {bool((conv.flags_h == conv.flags_h2).all())}")

    r = t22_refinement(R)
    add("T22", "refinement: error 5km/20m", f"{r['5km_20m']:.3e}", "-", True)
    add("T22", "refinement: error 2.5km/10m", f"{r['2.5km_10m']:.3e}", "-", True)
    add("T22", "refinement: error ratio", f"{r['ratio']:.2f}", ">= 2", r["ratio"] >= 2.0)
    print("     T22 note: both errors are ~2 ulp of beta ~ pi/2 relative to alpha(60 km) (float64 floor; RK4 truncation is "
          "common to grid and reference): the displaced exponential is represented almost exactly, so interpolation "
          "error is invisible. Supplementary T22b below was added after this failure.")
    r = t22b_structured(R)
    add("T22b", "(post hoc) structured: err 5km/20m", f"{r['5km_20m']:.3e}", "-", True)
    add("T22b", "(post hoc) structured: err 2.5km/10m", f"{r['2.5km_10m']:.3e}", "-", True)
    add("T22b", "(post hoc) structured: error ratio", f"{r['ratio']:.2f}", ">= 2", r["ratio"] >= 2.0)

    r = t23_domain(pl, base)
    add("T23", "z_top 140: max rel (1<=z_t<=45)", f"{r['ztop140_max_rel_le45']:.3e}", 1e-5, r["ztop140_max_rel_le45"] <= 1e-5)
    add("T23", "z_top 140: max rel (z_t<=60, report)", f"{r['ztop140_max_rel_le60']:.3e}", "-", True)
    add("T23", "s_max 1000: max rel (1<=z_t<=60)", f"{r['smax1000_max_rel']:.3e}", 1e-6, r["smax1000_max_rel"] <= 1e-6)

    r = t25_flags(R)
    print(f"     T25 duct: NO_TANGENT {r['n_no_tangent']} rays ({r['no_tangent_range_km']} km), TRAPPED "
          f"{r['n_trapped']} ({r['trapped_range_km']} km); terrain flagged up to {r['terrain_highest_flagged_km']} km")
    add("T25", "duct: NO_TANGENT mismatches", r["mismatch_no_tangent"], 0, r["mismatch_no_tangent"] == 0)
    add("T25", "duct: TRAPPED mismatches", r["mismatch_trapped"], 0, r["mismatch_trapped"] == 0)
    add("T25", "duct: TRAPPED set non-empty", r["n_trapped"], "> 0", r["n_trapped"] > 0)
    add("T25", "terrain: all z_t <= 0.3 km TERRAIN", r["terrain_all_flagged_le_0.3km"], True, r["terrain_all_flagged_le_0.3km"])
    add("T25", "terrain: none flagged z_t >= 0.6 km", r["terrain_none_flagged_ge_0.6km"], True,
        r["terrain_none_flagged_ge_0.6km"])
    print(f"     T25 terrain note: rays z_t <= {r['launch_near_surface_max_km']} km are flagged NEAR_SURFACE at launch (a "
          "sub-surface fill node of the s = +5 km column enters the s-derivative at s = 0) and are not traced, so they "
          f"cannot also be TERRAIN; all z_t <= 0.3 km carry a surface flag (TERRAIN or NEAR_SURFACE): "
          f"{r['surface_flag_all_le_0.3km']}")
    add("T25", "finite alpha on flagged rays", r["finite_alpha_on_flagged"], 0, r["finite_alpha_on_flagged"] == 0)

    # traced G11 planes: baseline L137 (= base, h = 0.25 km) and 37PL sensitivity; runtime per plane
    summ, spread = [], []
    for name in ("L137", "37PL"):
        p = pl if name == "L137" else load_plane(name)
        t0 = time.perf_counter()
        Fp = RT.Field2D.from_plane(p)
        t_build = time.perf_counter() - t0
        res = RT.trace_plane(Fp)
        timing.append({"plane": name, "n_rays": res["z_t"].size, "h_km": res["h"], "build_s": t_build,
                       "trace_s": res["runtime_s"], "total_s": t_build + res["runtime_s"]})
        rt = rays_table(res)
        rt.to_csv(RES / f"raytrace_rays_G11_{name}.csv", index=False, float_format="%.10g")
        spread += index_spread(rt, name)
        sm = RT.plane_summary(res)
        sm.pop("runtime_s")
        summ.append({"plane": name, **sm})
        h_in, a_in = RT.abel_input(res, "a_t", 1.0, gate=True)           # gate (raises if violated)
        h_m, _ = RT.abel_input(res, "a_mean", 1.0, gate=True)
        add("gate", f"{name}: rays z_t>=1 km usable", f"{h_in.size} (a_t), {h_m.size} (a_mean)", "all", True)
    pd.DataFrame(summ).to_csv(RES / "raytrace_plane_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(spread).to_csv(RES / "raytrace_index_spread.csv", index=False, float_format="%.6g")
    print("\nIndex spread (unflagged rays):\n" + pd.DataFrame(spread).to_string(index=False, float_format="%.4g"))
    pd.DataFrame(timing).to_csv(RES / "raytrace_runtime.csv", index=False, float_format="%.3f")
    print("\nPlane summaries:\n" + pd.DataFrame(summ).T.to_string())
    print("\nRuntime per plane (this machine, one process):\n" + pd.DataFrame(timing).round(2).to_string(index=False))

    out = pd.DataFrame(rows)
    out.to_csv(RES / "raytrace_validation.csv", index=False)
    nf = int((~out["pass"]).sum())
    print(f"\n{len(out) - nf}/{len(out)} criteria passed")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
