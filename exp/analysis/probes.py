"""Cross-group transfer probes, nested readouts and original-head residuals.

These produce the statistics behind Figure 5c (transfer MAE), Figure 5d (nested
readouts) and Figure 5e (signed errors of the frozen model).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from .statistics import metric, interval, score
from .io import atomic_json

ALPHAS = [.1, 1., 10., 100., 1000., 10000.]


def fit_readout(x, y, g, alpha, kind):
    """Common slope, group intercept, or group intercept plus group-specific slope.

    Interaction features are divided by sqrt(10) so that the shared ridge penalty
    corresponds to a tenfold relative penalty on the interaction block.
    """
    if kind == "common":
        model = Ridge(alpha=alpha).fit(x, y)
        return lambda xx, gg: model.predict(xx)

    def design(xx, gg):
        return xx if kind == "intercept" else np.c_[xx, xx * (2 * gg[:, None] - 1) / np.sqrt(10.)]

    xx = design(x, g)
    means = np.stack([xx[g == v].mean(0) for v in [0, 1]])
    ym = np.array([y[g == v].mean() for v in [0, 1]])
    model = Ridge(alpha=alpha, fit_intercept=False).fit(xx - means[g], y - ym[g])
    offsets = ym - means @ model.coef_
    return lambda zz, gg: design(zz, gg) @ model.coef_ + offsets[gg]


def readouts(x, d, pairs, stage, mode, seed, tr, va, te):
    a, b = pairs[:, :2].astype(int).T
    ix = np.r_[a, b]
    g = np.r_[np.zeros(len(a), int), np.ones(len(b), int)]
    y = d.OC_gkg.to_numpy()[ix]
    xx = x[ix]
    train = np.r_[tr, tr + len(a)]
    val = np.r_[va, va + len(a)]
    test = np.r_[te, te + len(a)]
    assert not (set(train) & set(test)) and not (set(val) & set(test))
    sc = StandardScaler().fit(xx[train])
    zz = sc.transform(xx).astype(np.float64)
    if stage != "final_native":
        pca = PCA(n_components=min(64, len(train) - 2, zz.shape[1]),
                  svd_solver="randomized", random_state=seed)
        pca.fit(zz[train])
        zz = pca.transform(zz)
        zz = StandardScaler().fit(zz[train]).transform(zz)
    rows = []
    predictions = []
    for kind in ["common", "intercept", "interaction"]:
        best = None
        for alpha in ALPHAS:
            model = fit_readout(zz[train], y[train], g[train], alpha, kind)
            err = float(np.mean((model(zz[val], g[val]) - y[val]) ** 2))
            if best is None or err < best[0]:
                best = (err, alpha, model)
        pred = best[2](zz[test], g[test])
        for label, mask in [("all", np.ones(len(test), bool)),
                            ("A", g[test] == 0), ("B", g[test] == 1)]:
            rows.append(dict(stage=stage, split=mode, seed=seed, readout=kind, target=label,
                             alpha=best[1], n_train=len(train), n_test=int(sum(mask)),
                             **score(y[test][mask], pred[mask])))
        for q, j in enumerate(test):
            predictions.append(dict(stage=stage, split=mode, seed=seed, readout=kind,
                                    point_id=int(d.POINT_ID.iloc[ix[j]]), group=int(g[j]),
                                    country=d.country.iloc[ix[j]], truth=float(y[j]),
                                    prediction=float(pred[q])))
    return rows, predictions


def cross_environment(row, cache, d, pair, sp, a, b, out):
    """Fit a readout on one group and score it on the other (Figure 5c)."""
    with np.load(cache) as z:
        assert np.array_equal(z["ids"], d.POINT_ID)
        x = z["final"].astype(float)
    assert x.shape[1] == 256
    y = d.OC_gkg.to_numpy(float)
    records = []
    predictions = []
    for (mode, seed), ss in sp.groupby(["split", "seed"]):
        tr, va, te = [ss[ss.part == part].pair_index.to_numpy(int)
                      for part in ["train", "validation", "test"]]
        # Use recorded order as well as membership; no independent split reconstruction.
        sources = {"A": (a[tr], a[va]), "B": (b[tr], b[va])}
        for rep in ("native256", "pca64"):
            for source, (train, val) in sources.items():
                sc = StandardScaler().fit(x[train])
                xx = sc.transform(x)
                if rep == "pca64":
                    pca = PCA(n_components=min(64, len(train) - 1, 256),
                              svd_solver="randomized", random_state=int(seed)).fit(xx[train])
                    xx = pca.transform(xx)
                    xx = StandardScaler().fit(xx[train]).transform(xx)
                best = None
                for alpha in ALPHAS:
                    model = Ridge(alpha=alpha).fit(xx[train], y[train])
                    loss = float(np.mean((model.predict(xx[val]) - y[val]) ** 2))
                    if best is None or loss < best[0]:
                        best = (loss, alpha, model)
                for target, ix in [("A", a[te]), ("B", b[te])]:
                    pred = best[2].predict(xx[ix])
                    base = dict(dataset=row["dataset"], split=mode, seed=int(seed),
                                representation=rep, source=source, target=target)
                    records.append(dict(**base, alpha=best[1], n_train=len(train),
                                        n_test=len(te), **metric(y[ix], pred)))
                    for q, index in enumerate(ix):
                        predictions.append(dict(**base, pair_index=int(te[q]),
                                                point_id=int(d.POINT_ID.iloc[index]),
                                                country=d.country.iloc[index],
                                                truth=float(y[index]), prediction=float(pred[q])))
    m = pd.DataFrame(records)
    p = pd.DataFrame(predictions)
    p.to_csv(out / "e3_predictions.csv", index=False)
    m.to_csv(out / "e3_metrics.csv", index=False)
    # Recompute saved metrics from prediction rows independently.
    keys = ["dataset", "split", "seed", "representation", "source", "target"]
    for key, z in p.groupby(keys):
        ref = m
        for col, val in zip(keys, key):
            ref = ref[ref[col] == val]
        assert len(ref) == 1
        for k, v in metric(z.truth, z.prediction).items():
            assert np.isclose(v, ref.iloc[0][k])
    p["error"] = abs(p.prediction - p.truth)
    pp = p.pivot(index=["dataset", "split", "seed", "representation", "target",
                        "pair_index", "point_id", "country", "truth"],
                 columns="source", values="error").reset_index()
    # Positive cross_cost means the readout transferred from the other group is worse.
    pp["cross_cost"] = np.where(pp.target == "A", pp.B - pp.A, pp.A - pp.B)
    pp.to_csv(out / "e3_paired_errors.csv", index=False)
    rows = []
    for key, z in pp.groupby(["split", "representation", "target"]):
        rows.append(dict(split=key[0], representation=key[1], target=key[2],
                         effect="cross_cost", mean=float(z["cross_cost"].mean()),
                         **interval(z, "cross_cost")))
    pd.DataFrame(rows).to_csv(out / "e3_uncertainty.csv", index=False)
    return len(m)


def residuals(job, pair, out):
    """Signed errors of the frozen model on every matched pair (Figure 5e)."""
    old = pd.read_csv(job / "original_residuals.csv").set_index("POINT_ID")
    rows = []
    for label, ids in [("A", pair.point_id_A), ("B", pair.point_id_B)]:
        z = old.loc[ids]
        assert np.isfinite(z.prediction).all()
        rows.append(dict(group=label, n=len(z), soc_mean=float(z.OC_gkg.mean()),
                         soc_median=float(z.OC_gkg.median()),
                         **metric(z.OC_gkg, z.prediction)))
    aa = old.loc[pair.point_id_A].reset_index()
    bb = old.loc[pair.point_id_B].reset_index()
    ea = aa.prediction - aa.OC_gkg
    eb = bb.prediction - bb.OC_gkg
    pp = pd.DataFrame(dict(pair_index=np.arange(len(pair)), country=pair.country,
                           bias_B_minus_A=eb - ea, abs_error_B_minus_A=abs(eb) - abs(ea)))
    pp.to_csv(out / "e5_paired_residuals.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "e5_summary.csv", index=False)
    atomic_json(out / "e5_uncertainty.json",
                {k: dict(mean=float(pp[k].mean()), **interval(pp, k))
                 for k in ("bias_B_minus_A", "abs_error_B_minus_A")})
