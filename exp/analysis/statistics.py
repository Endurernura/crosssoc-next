"""Fixed-prediction uncertainty, with explicit dependence limitations."""
import itertools

import numpy as np
from scipy.stats import t


def metric(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    e = p - y
    assert np.isfinite(e).all()
    return dict(mae=float(abs(e).mean()), rmse=float(np.sqrt((e * e).mean())),
                bias=float(e.mean()), median_residual=float(np.median(e)))


def interval(df, col):
    """Country-cluster bootstrap interval for a paired mean effect."""
    z = df.groupby("country")[col].agg(["sum", "count"])
    n = len(z)
    if n < 4:
        return dict(low=None, high=None, countries=n)
    rng = np.random.default_rng(20261023)
    ix = rng.integers(0, n, (999, n))
    v = z["sum"].to_numpy()[ix].sum(1) / z["count"].to_numpy()[ix].sum(1)
    return dict(low=float(np.quantile(v, .025)), high=float(np.quantile(v, .975)), countries=n)


def bh(values):
    p = np.asarray(values, float)
    ok = np.flatnonzero(np.isfinite(p))
    out = np.full(len(p), np.nan)
    order = ok[np.argsort(p[ok])]
    if len(order):
        out[order] = np.minimum(1, np.minimum.accumulate(
            (p[order] * len(order) / np.arange(1, len(order) + 1))[::-1])[::-1])
    return out


def cv_inference(values, ratio):
    """Exploratory Nadeau-Bengio correction; folds are not independent refits."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    k = len(v)
    if k < 2:
        return dict(delta=float(v.mean()) if k else np.nan, folds=k, p_cv_corrected=np.nan)
    delta = float(v.mean())
    sd = float(v.std(ddof=1))
    se = float(np.sqrt((1 / k + ratio) * sd ** 2))
    rad = float(t.ppf(.975, k - 1) * se)
    if k > 20:
        raise ValueError("Exact fold sign-flip is limited to 20 folds")
    signs = np.array(list(itertools.product([-1, 1], repeat=k)))
    return dict(delta=delta, delta_sd=sd, folds=k, test_train_ratio=ratio,
                cv_corrected_se=se, ci95_low=delta - rad, ci95_high=delta + rad,
                p_cv_corrected=float(2 * t.sf(abs(delta / se), k - 1)) if se else float(delta == 0),
                p_fold_signflip=float(np.mean(abs(signs @ v) >= abs(v.sum()) - 1e-12)))


def score(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    if len(y) == 0:
        return dict(n=0, r2=np.nan, rmse=np.nan, mae=np.nan, bias=np.nan, pearson=np.nan)
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite observations")
    e = p - y
    ss = float(np.sum((y - y.mean()) ** 2))
    return dict(n=len(y), r2=float(1 - np.sum(e * e) / ss) if len(y) > 1 and ss else np.nan,
                rmse=float(np.sqrt(np.mean(e * e))), mae=float(np.mean(abs(e))),
                bias=float(e.mean()),
                pearson=float(np.corrcoef(y, p)[0, 1])
                if len(y) > 1 and np.std(y) > 0 and np.std(p) > 0 else np.nan)
