"""Part 3: data pools, block x day folds, the hybrid model, metrics with (day, block) clusters.

Reuses p3_models (estimators, grids, feature sets, fit rows, metrics, paired gain) and p3_common; only what changes
is defined here:
  - pools: the 16 added 2023 days + the training day at 2024-01-01 00 UTC (training), the 4 days of 2022 (test),
    July 2024-07-01 00 UTC (secondary, already seen); index a_t only;
  - folds: 5 spatial blocks x 5 day-groups (training days sorted, rank mod 5): validation
    (b, d) = block b on day-group d; training = blocks != b beyond the buffer AND day-groups != d;
  - hybrid: e_phys = error after the physical correction; a ridge or HistGB on
    B_own is fitted to e_phys; corrected error = (1 + e_phys)/(1 + e_hat) - 1 (e_hat = 0 outside 1-10 km).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_common as K  # noqa: E402
import p3_multiday_download as DL  # noqa: E402
import p3_models as Mo  # noqa: E402

MD_PROC = K.PROC / "p3_multiday"
OLD_TRAIN = ("train", "20240101T00", "2024-01-01")
OLD_JULY = ("test", "20240701T00", "2024-07-01")
N_DAY_GROUPS = 5
COLS = (["case_id", "geometry_id", "day", "block", "y_eps_at", "y_phys_own_at", "ref_eps0_at"]
        + Mo.features("A") + [f"xb_{n}_own" for n in K.B_NAMES])
FROZEN = K.RES / "p3_multiday_frozen_config.json"

NON_ML = ["const", "height", "ridge:A", "ridge:B_own", "ridge:AB10_own", "phys:own", "hybrid_ridge:B_own"]
ML = ["histgb:A", "histgb:B_own", "histgb:AB_own", "mlp:A", "mlp:B_own", "mlp:AB_own", "hybrid_histgb:B_own"]


def train_dates():
    return sorted(DL.dates("train") + [OLD_TRAIN[2]])


def day_groups():
    """ training days sorted by date, group = rank mod 5."""
    return {d: i % N_DAY_GROUPS for i, d in enumerate(train_dates())}


def specs():
    out = [{"name": "none", "family": "none"}, {"name": "const", "family": "const"},
           {"name": "height", "family": "height"}]
    for fam, sets in {"ridge": ("A", "B_own", "AB10_own"), "histgb": ("A", "B_own", "AB_own"),
                      "mlp": ("A", "B_own", "AB_own")}.items():
        out += [{"name": f"{fam}:{s}", "family": fam, "fset": s} for s in sets]
    out.append({"name": "phys:own", "family": "phys", "variant": "own"})
    out += [{"name": f"hybrid_{fam}:B_own", "family": fam, "fset": "B_own", "hybrid": True}
            for fam in ("ridge", "histgb")]
    return out


# ============================================================================================ pools
def _finish(df, date):
    geo = K.case_geometries().set_index("geometry_id")
    df = df.copy()
    df["day"] = date
    df["xa_z"] = np.round(df.xa_z, 6)
    df["ref_point"] = [f"{geo.loc[g, 'lat0']:.3f},{geo.loc[g, 'lon0']:.3f}" for g in df.geometry_id]
    df["cluster"] = df.day + "|" + df.block
    e = df.y_phys_own_at.values.copy()
    y = df.y_eps_at.values
    nofix = ~np.isfinite(e) & np.isfinite(y)                   # failed -> uncorrected
    e[nofix] = y[nofix]
    df["y_hyb_at"] = e
    return df.reset_index(drop=True)


def load_new(date):
    p = pd.read_csv(MD_PROC / f"{date.replace('-', '')}_profiles.csv.gz")
    p = p[p.meta_include]
    return _finish(p[COLS], date)


def load_old(which):
    day, hour, date = which
    df, _ = Mo.load(day)
    return _finish(df[df.hour == hour][COLS], date)


def pool(kind):
    if kind == "train":
        parts = [load_new(d) for d in DL.dates("train")] + [load_old(OLD_TRAIN)]
    elif kind == "test":
        parts = [load_new(d) for d in DL.dates("test")]
    elif kind == "july":
        parts = [load_old(OLD_JULY)]
    else:
        raise ValueError(kind)
    df = pd.concat(parts, ignore_index=True)
    if kind == "train":
        df["day_group"] = df.day.map(day_groups())
    return df


def input_files(kind):
    if kind == "train":
        new = DL.dates("train")
        old = [K.PROC / "p3_train_profiles.csv.gz"] + sorted(K.CHUNKS.glob("phys_train_*"))
    elif kind == "test":
        new, old = DL.dates("test"), []
    else:
        new, old = [], [K.PROC / "p3_test_profiles.csv.gz"] + sorted(K.CHUNKS.glob("phys_test_*"))
    return [MD_PROC / f"{d.replace('-', '')}_{s}.csv.gz" for d in new for s in ("cases", "profiles")] + old


# ============================================================================================ folds
def block_day_folds(df):
    """{(block, group): (train mask, val mask)} over the rows of the training pool."""
    blocks = Mo.folds()
    out = {}
    for b, (tr_g, va_g) in blocks.items():
        for d in range(N_DAY_GROUPS):
            tr = df.geometry_id.isin(tr_g).values & (df.day_group.values != d)
            va = df.geometry_id.isin(va_g).values & (df.day_group.values == d)
            if (tr & va).any() or set(df.day[tr]) & set(df.day[va]) or set(df.geometry_id[tr]) & va_g:
                raise AssertionError("fold overlap")
            out[(b, d)] = (tr, va)
    cnt = np.zeros(len(df), int)
    for _, va in out.values():
        cnt += va
    if not (cnt == 1).all():
        raise AssertionError("every training-pool row must be validated exactly once")
    return out


# ============================================================================================ models
def target_col(spec):
    return "y_hyb_at" if spec.get("hybrid") else "y_eps_at"


def fit(spec, train):
    """Fitted estimator (or the constant / height table) for a spec on the training rows."""
    fam = spec["family"]
    tr = Mo.fit_rows(train)
    y = tr[target_col(spec)].values
    if fam == "const":
        return float(y.mean())
    if fam == "height":
        mh = tr.groupby("xa_z")[target_col(spec)].mean()
        return (mh.index.values, mh.values)
    est = Mo.estimator(fam, spec["hp"])
    est.fit(tr[Mo.features(spec["fset"])].values, y)
    return est


def predict(spec, model, test):
    pred = np.zeros(len(test))
    if spec["family"] in ("none", "phys"):
        return pred
    m = Mo.in_fit_range(test)
    if spec["family"] == "const":
        pred[m] = model
    elif spec["family"] == "height":
        pred[m] = np.interp(test.xa_z.values[m], *model)
    else:
        pred[m] = model.predict(test.loc[m, Mo.features(spec["fset"])].values)
    return pred


def corrected_error(df, spec, pred):
    if spec["family"] == "none":
        return df.y_eps_at.values.copy()
    if spec["family"] == "phys":
        return df.y_hyb_at.values.copy()                      # phys error, failed cases uncorrected
    base = df[target_col(spec)].values
    return (1.0 + base) / (1.0 + pred) - 1.0


def cv_pred(df, spec, folds):
    pred = np.full(len(df), np.nan)
    if spec["family"] in ("none", "phys"):
        return np.zeros(len(df))
    for tr, va in folds.values():
        pred[va] = predict(spec, fit(spec, df[tr]), df[va])
    if np.isnan(pred).any():
        raise AssertionError("a row was not predicted")
    return pred


# ============================================================================================ metrics
def metrics(df, errs):
    """p3_models.metrics with (day, block) clusters."""
    return Mo.metrics(df.assign(ref_point=df.cluster), {k: v for k, v in errs.items()}, "at")


def gain(df, e_ref, e_new, band, cluster="cluster"):
    return Mo.paired_gain(df, e_ref, e_new, band, cluster=cluster)


def n_eff_by_day(df):
    """ n_eff per field (day): eps a_t, 1-10 km every 0.5 km, across-case demeaned profiles."""
    zsel = np.round(np.arange(1.0, 10.0 + 1e-9, 0.5), 6)
    out = {}
    for day, d in df[np.isin(df.xa_z.values, zsel)].groupby("day"):
        Y = d.pivot(index="case_id", columns="xa_z", values="y_eps_at")
        Y = Y.loc[:, Y.notna().all(axis=0)]
        X = Y.values - Y.values.mean(0, keepdims=True)
        rho = np.corrcoef(X)
        n = X.shape[0]
        out[day] = {"n_cases": int(n), "n_heights": int(X.shape[1]),
                    "n_eff": float(n * n / np.clip(rho, 0, None).sum())}
    return out
