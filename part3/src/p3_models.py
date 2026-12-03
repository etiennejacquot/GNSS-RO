"""Part 3: models, spatial-block CV, metrics and the cluster bootstrap.

A model predicts eps_hat(z) for a case; the corrected retrieval is N_Abel / (1 + eps_hat), so its error vs R0 is
    e = (1 + eps) / (1 + eps_hat) - 1 (eps the uncorrected error, the target).
Statistical and ML models are fitted on 1-10 km (heights thinned to 0.25 km) and give eps_hat = 0 above 10 km. The physical correction (p3_physcorr) has no fitted
parameter: its error is the stored eps of Abel(alpha - d alpha_lin); where that retrieval failed the case
is left uncorrected (e = eps) and counted.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402

from sklearn.compose import TransformedTargetRegressor  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

FIT_LO, FIT_HI, THIN_KM = 1.0, 10.0, 0.25
SEED = 20261129
N_BOOT = 2000
SHUFFLE_SEED = 7
PHYS_VARIANTS = ("own", "oth", "smo")
FROZEN = K.RES / "p3_frozen_config.json"


# ============================================================================================ feature sets
def features(fset, k="at"):
    """Column lists. 'A': observation only (8). 'B_<v>': z + the 5 background features of variant v
    (own, oth, smo, shuf = own shuffled across cases at fixed height, h7 = own with sigma from H = 7 km).
    'AB_<v>': A + B (13). Ridge uses 'AB10_<v>': z, cos2A, sin2A, d lnN/dz, d ln alpha/da + B."""
    A = ["xa_z", "xa_lat0", "xa_cos2az", "xa_sin2az", f"xa_lnN_{k}", f"xa_dlnNdz_{k}", f"xa_lnalpha_{k}",
         f"xa_dlnalpha_da_{k}"]
    if fset == "A":
        return A
    kind, v = fset.split("_")
    B = [f"xb_{n}_{v}" for n in K.B_NAMES]
    if kind == "B":
        return ["xa_z"] + B
    if kind == "AB":
        return A + B
    if kind == "AB10":
        return ["xa_z", "xa_cos2az", "xa_sin2az", f"xa_dlnNdz_{k}", f"xa_dlnalpha_da_{k}"] + B
    raise ValueError(fset)


# ============================================================================================ data
def load(day):
    """Included profile rows of one day with the physical-correction columns and the sigma-H7 / shuffled B."""
    prof = pd.read_csv(K.PROC / f"p3_{day}_profiles.csv.gz")
    prof = prof[prof.meta_include].reset_index(drop=True)
    tags = ("00-13", "13-26", "26-38")
    ph = pd.concat([pd.read_csv(K.CHUNKS / f"phys_{day}_{t}_profiles.csv.gz") for t in tags], ignore_index=True)
    ch = pd.concat([pd.read_csv(K.CHUNKS / f"phys_{day}_{t}_checks.csv.gz", keep_default_na=False)
                    for t in tags], ignore_index=True)
    prof["xa_z"] = np.round(prof.xa_z, 6)
    ph["xa_z"] = np.round(ph.xa_z, 6)
    df = prof.merge(ph, on=["case_id", "xa_z"], how="left", validate="one_to_one")
    if df[[c for c in ph.columns if c.startswith("xb_")]].isna().all(axis=1).any() or len(df) != len(prof):
        raise ValueError(f"{day}: physical-correction rows missing")
    geo = K.case_geometries().set_index("geometry_id")
    df["ref_point"] = [f"{geo.loc[g, 'lat0']:.3f},{geo.loc[g, 'lon0']:.3f}" for g in df.geometry_id]
    df["azim_deg"] = [float(geo.loc[g, "azim_deg"]) for g in df.geometry_id]
    shuffle_B(df)
    fails = ch[ch.band == "n_no_correction"].set_index("case_id")
    return df, fails


def shuffle_B(df):
    """xb_*_shuf: the own-field B rows permuted across cases independently at each height (seeded); keeps the
    per-height marginal distribution, destroys the case-to-background link."""
    rng = np.random.default_rng(SHUFFLE_SEED)
    cols = [f"xb_{n}_own" for n in K.B_NAMES]
    out = np.empty((len(df), len(cols)))
    X, pts = df[cols].values, df.ref_point.values
    for _, idx in df.groupby("xa_z").indices.items():
        # cases sorted by reference point, then a random cyclic shift large enough that no case receives the B of
        # a case through its own tangent point
        idx = idx[np.argsort(pts[idx], kind="stable")]
        n, big = idx.size, int(pd.Series(pts[idx]).value_counts().max())
        if n < 2 * big + 1:
            raise ValueError("too few reference points to shuffle across them")
        src = idx[np.roll(np.arange(n), -int(rng.integers(big, n - big + 1)))]
        if np.any(pts[src] == pts[idx]):
            raise AssertionError("shuffle kept a case's own reference point")
        out[idx] = X[src]
    for j, n in enumerate(K.B_NAMES):
        df[f"xb_{n}_shuf"] = out[:, j]


def fit_rows(df, k="at"):
    z = df.xa_z.values
    on = np.isclose(np.mod(np.round((z - FIT_LO) / 0.05), round(THIN_KM / 0.05)), 0)
    return df[(z >= FIT_LO - 1e-9) & (z <= FIT_HI + 1e-9) & on & np.isfinite(df[f"y_eps_{k}"].values)]


def in_fit_range(df):
    return (df.xa_z.values >= FIT_LO - 1e-9) & (df.xa_z.values <= FIT_HI + 1e-9)


# ============================================================================================ models
def to_percent(y):
    return 100.0 * y


def from_percent(y):
    return y / 100.0


def estimator(family, hp):
    if family == "ridge":
        reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=hp["alpha"]))
    elif family == "histgb":
        reg = HistGradientBoostingRegressor(max_depth=hp["max_depth"], max_iter=hp["max_iter"],
                                            learning_rate=hp["learning_rate"], min_samples_leaf=200,
                                            early_stopping=False, random_state=0)
    elif family == "mlp":
        reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=(hp["hidden"],), alpha=hp["alpha"], solver="lbfgs",
                                         max_iter=3000, random_state=0))
    else:
        raise ValueError(family)
    # target in percent (eps ~ 1e-2): well-scaled for all families; module-level functions
    return TransformedTargetRegressor(reg, func=to_percent, inverse_func=from_percent, check_inverse=False)


GRIDS = {
    "ridge": [{"alpha": a} for a in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)],
    "histgb": [{"max_depth": d, "max_iter": n, "learning_rate": lr}
               for d in (2, 3) for n in (50, 100, 200) for lr in (0.05, 0.1)],
    "mlp": [{"hidden": h, "alpha": a} for h in (4, 8) for a in (1e-2, 1e-1, 1.0)],
}


def fit_predict(spec, train, test, k="at"):
    """eps_hat on the rows of test (0 outside 1-10 km) for a fitted model spec {family, fset, hp}."""
    fam = spec["family"]
    pred = np.zeros(len(test))
    m = in_fit_range(test)
    tr = fit_rows(train, k)
    y = tr[f"y_eps_{k}"].values
    if fam == "none":
        return pred
    if fam == "const":
        pred[m] = y.mean()
        return pred
    if fam == "height":
        mh = tr.groupby("xa_z")[f"y_eps_{k}"].mean()
        pred[m] = np.interp(test.xa_z.values[m], mh.index.values, mh.values)
        return pred
    cols = features(spec["fset"], k)
    est = estimator(fam, spec["hp"])
    est.fit(tr[cols].values, y)
    pred[m] = est.predict(test.loc[m, cols].values)
    return pred


def corrected_error(df, spec, pred, k="at", fails=None):
    """Error of the corrected retrieval vs R0 on every row."""
    y = df[f"y_eps_{k}"].values
    if spec["family"] == "phys":
        e = df[f"y_phys_{spec['variant']}_{k}"].values.copy()
        nofix = ~np.isfinite(e) & np.isfinite(y)          # failed case (or row) -> uncorrected
        e[nofix] = y[nofix]
        return e
    return (1.0 + y) / (1.0 + pred) - 1.0


# ============================================================================================ CV
def folds():
    f = pd.read_csv(K.RES / "p3_folds.csv")
    return {b: (set(d[d.role == "train"].geometry_id), set(d[d.role == "val"].geometry_id))
            for b, d in f.groupby("fold")}


def cv_predict(df, spec, k="at"):
    """Leave-one-block-out predictions with the 422 km buffer: every case is predicted once, by a model that
    saw neither its block nor the buffer around it."""
    pred = np.full(len(df), np.nan)
    if spec["family"] in ("none", "phys"):
        return np.zeros(len(df))
    for b, (tr_g, va_g) in folds().items():
        tr = df[df.geometry_id.isin(tr_g)]
        va = df.geometry_id.isin(va_g).values
        if tr.geometry_id.isin(va_g).any():
            raise AssertionError("validation geometry in training fold")
        pred[va] = fit_predict(spec, tr, df[va], k)
    if np.isnan(pred).any():
        raise AssertionError("a case was not predicted in CV")
    return pred


def rms_1_10(df, e, k="at"):
    m = in_fit_range(df) & np.isfinite(df[f"y_eps_{k}"].values)       # same rows for every model
    return float(np.sqrt(np.mean(e[m] ** 2)))


# ============================================================================================ metrics
def band_of(z):
    """Band label per height, half-open [lo, hi) as Part 2 band_metrics (heights are on the exact 50 m grid)."""
    z = np.round(np.asarray(z, float), 6)
    out = np.full(z.size, "", dtype=object)
    for lo, hi in K.BANDS:
        out[(z >= lo) & (z < hi)] = f"{lo:g}-{hi:g}"
    return out


def metrics(df, errs, k="at", seed=SEED, n_boot=N_BOOT):
    """Per model and band: bias, RMS, MAE, RMS gain over no correction, 95 % cluster-bootstrap intervals (reference
    points resampled with replacement) for RMS and the gain. errs: {model: error array} incl. 'none'."""
    y = errs["none"]
    band = band_of(df.xa_z.values)
    pts = df.ref_point.values
    up = np.unique(pts)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, up.size, size=(n_boot, up.size))
    rows = []
    for b in [f"{lo:g}-{hi:g}" for lo, hi in K.BANDS]:
        mb = (band == b) & np.isfinite(y)
        # sums per reference point for fast bootstrap
        pi = np.searchsorted(up, pts[mb])
        cnt = np.bincount(pi, minlength=up.size).astype(float)
        sq0 = np.bincount(pi, weights=y[mb] ** 2, minlength=up.size)
        C = cnt[draws].sum(1)
        r0b = np.sqrt(sq0[draws].sum(1) / C)
        for name, e in errs.items():
            ee = e[mb]
            if not np.isfinite(ee).all():
                raise AssertionError(f"{name}: non-finite corrected error where the target is finite")
            sq = np.bincount(pi, weights=ee ** 2, minlength=up.size)
            rb = np.sqrt(sq[draws].sum(1) / C)
            rms, rms0 = float(np.sqrt(np.mean(ee ** 2))), float(np.sqrt(np.mean(y[mb] ** 2)))
            rows.append({"model": name, "idx": k, "band": b, "n_rows": int(mb.sum()),
                         "n_cases": int(df.case_id.values[mb].size and np.unique(df.case_id.values[mb]).size),
                         "n_ref_points": int(up.size), "bias": float(ee.mean()), "rms": rms,
                         "mae": float(np.abs(ee).mean()), "rms_lo": float(np.percentile(rb, 2.5)),
                         "rms_hi": float(np.percentile(rb, 97.5)), "gain": rms0 - rms,
                         "gain_lo": float(np.percentile(r0b - rb, 2.5)),
                         "gain_hi": float(np.percentile(r0b - rb, 97.5))})
    return pd.DataFrame(rows)


def paired_gain(df, e_ref, e_new, band, seed=SEED, n_boot=N_BOOT, cluster="ref_point"):
    """RMS(e_ref) - RMS(e_new) in a band with its 95 % cluster-bootstrap interval (same resamples as metrics).
    cluster='ref_point' or 'block' (5 spatial blocks: sensitivity check, since neighbouring
    reference points, 2.5 deg apart, are closer than the 422 km footprint scale and not independent)."""
    bnd = band_of(df.xa_z.values)
    m = (bnd == band) & np.isfinite(df[f"y_eps_at"].values)
    pts = df[cluster].values
    up = np.unique(pts)
    draws = np.random.default_rng(seed).integers(0, up.size, size=(n_boot, up.size))
    pi = np.searchsorted(up, pts[m])
    cnt = np.bincount(pi, minlength=up.size).astype(float)[draws].sum(1)
    a = np.sqrt(np.bincount(pi, weights=e_ref[m] ** 2, minlength=up.size)[draws].sum(1) / cnt)
    b = np.sqrt(np.bincount(pi, weights=e_new[m] ** 2, minlength=up.size)[draws].sum(1) / cnt)
    g = float(np.sqrt(np.mean(e_ref[m] ** 2)) - np.sqrt(np.mean(e_new[m] ** 2)))
    return g, float(np.percentile(a - b, 2.5)), float(np.percentile(a - b, 97.5))


def floor_rms(df, k="at"):
    """Median over control cases of the per-case band RMS of eps0."""
    c = df[np.isfinite(df[f"ref_eps0_{k}"])].copy()
    c["band"] = band_of(c.xa_z.values)
    r = c[c.band != ""].groupby(["case_id", "band"])[f"ref_eps0_{k}"].apply(lambda x: np.sqrt(np.mean(x ** 2)))
    return r.groupby("band").median().to_dict()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
