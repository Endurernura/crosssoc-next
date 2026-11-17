"""Audit and aggregate the frozen-representation cohorts; create portable figures."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .statistics import score, metric, interval
from .io import sha, atomic_json

TABLES = ["geometry", "readouts", "probe_predictions", "e3_metrics",
          "e3_paired_errors", "e5_summary", "e5_paired_residuals"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--include-smoke", action="store_true",
                   help="Only for explicitly diagnostic synthetic/smoke directories")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)
    root = a.results_root
    tables = {}
    coverage = []
    e4pairs = []
    budgets = set()
    pca_jobs = []
    for file in sorted((root / "cohorts").glob("*/complete.json")):
        done = json.loads(file.read_text())
        coverage.append(done)
        if done.get("smoke") and not a.include_smoke:
            raise ValueError("Refusing smoke artifacts in formal report")
        if done["status"] == "insufficient":
            continue
        job = file.parent
        manifest = root / "manifests" / (done["dataset"] + ".json")
        expected_predictions = None
        if manifest.exists():
            info = json.loads(manifest.read_text())
            if info["checkpoint_sha256"] != done["checkpoint_sha256"]:
                raise ValueError("Mixed checkpoint cohort/features")
            if info.get("training_epoch_budget") is not None:
                budgets.add(info["training_epoch_budget"])
            with np.load(root / "features" / info["features"]) as feature:
                expected_predictions = pd.Series(feature["prediction"], index=feature["ids"])
                pca_jobs.append((done, feature["final"].astype(float), feature["ids"]))
            residual = pd.read_csv(job / "original_residuals.csv")
            expected = expected_predictions.loc[residual.POINT_ID].to_numpy()
            if not np.allclose(expected, residual.prediction, rtol=1e-6, atol=2e-5):
                raise ValueError("Feature prediction mismatch")
            if not np.allclose(residual.prediction - residual.OC_gkg, residual.residual,
                               rtol=1e-6, atol=2e-5):
                raise ValueError("Residual mismatch")
        elif not done.get("smoke"):
            raise ValueError(f"Missing extraction manifest: {manifest}")
        if sha(job / "pairs.csv") != done["pairing_sha256"]:
            raise ValueError(f"Changed cohort artifacts: {job}")
        if sha(job / "splits.csv") != done["splits_sha256"]:
            raise ValueError(f"Changed split artifacts: {job}")
        pair = pd.read_csv(job / "pairs.csv")
        sp = pd.read_csv(job / "splits.csv")
        if len(set(pair.point_id_A) | set(pair.point_id_B)) != 2 * len(pair):
            raise ValueError("Repeated matching ID")
        for (mode, seed), g in sp.groupby(["split", "seed"]):
            tr, va, te = [g[g.part == part].pair_index.to_numpy(int)
                          for part in ["train", "validation", "test"]]
            if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
                raise ValueError("Split overlap")
            if set(tr) | set(va) | set(te) != set(range(len(pair))):
                raise ValueError("Split coverage differs")
            if mode == "country_blocked" and (
                    set(pair.country.iloc[tr]) & set(pair.country.iloc[te])
                    or set(pair.country.iloc[va]) & set(pair.country.iloc[te])):
                raise ValueError("Country leakage")
        family = "spatial_2009" if done["scenario"] == "l09_spatial5" else f"transfer_{done['year']}"
        meta = {k: done[k] for k in ["dataset", "scenario", "fold", "year", "contrast"]}
        meta["family"] = family
        for name in TABLES:
            z = pd.read_csv(job / (name + ".csv"))
            for k, v in meta.items():
                z[k] = v
            tables.setdefault(name, []).append(z)
        pp = pd.read_csv(job / "probe_predictions.csv")
        mm = pd.read_csv(job / "readouts.csv")
        for key, g in pp.groupby(["stage", "split", "seed", "readout"]):
            select = mm
            for col, v in zip(["stage", "split", "seed", "readout"], key):
                select = select[select[col] == v]
            for label, gg in [("all", g), ("A", g[g.group == 0]), ("B", g[g.group == 1])]:
                ref = select[select.target == label]
                if len(ref) != 1:
                    raise ValueError("Missing/duplicate readout metric")
                for k, v in score(gg.truth, gg.prediction).items():
                    if k in ["r2", "mae", "rmse"] and not np.isclose(
                            v, ref.iloc[0][k], rtol=1e-6, atol=1e-6, equal_nan=True):
                        raise ValueError("Readout metric mismatch")
        e3 = pd.read_csv(job / "e3_predictions.csv")
        e3m = pd.read_csv(job / "e3_metrics.csv")
        for key, g in e3.groupby(["split", "seed", "representation", "source", "target"]):
            ref = e3m
            for col, v in zip(["split", "seed", "representation", "source", "target"], key):
                ref = ref[ref[col] == v]
            if len(ref) != 1:
                raise ValueError("Missing/duplicate transfer metric")
            for k, v in metric(g.truth, g.prediction).items():
                if not np.isclose(v, ref.iloc[0][k], rtol=1e-6, atol=1e-6):
                    raise ValueError("Transfer metric mismatch")
        pivot = pp.pivot(index=["stage", "split", "seed", "point_id", "group", "country", "truth"],
                         columns="readout", values="prediction").reset_index()
        pivot["intercept_gain"] = abs(pivot.common - pivot.truth) - abs(pivot.intercept - pivot.truth)
        pivot["interaction_gain"] = abs(pivot.intercept - pivot.truth) - abs(pivot.interaction - pivot.truth)
        for k, v in meta.items():
            pivot[k] = v
        e4pairs.append(pivot)
    if len(budgets) > 1:
        raise ValueError(f"Mixed training budgets {budgets}; use separate roots")
    if not tables:
        raise ValueError("No sufficient completed cohorts found")
    tables = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
    for name, z in tables.items():
        z.to_csv(root / (name + "_all.csv"), index=False)

    geo = tables["geometry"]
    g = geo.pivot(index=["dataset", "family", "contrast", "fold"], columns="stage",
                  values="direction_cosine").reset_index()
    if {"tokenizer", "final"}.issubset(g.columns):
        g["final_minus_tokenizer"] = g["final"] - g["tokenizer"]
        g.to_csv(root / "figure5_cosine_by_fold.csv", index=False)
        g.groupby(["family", "contrast"])[["tokenizer", "final", "final_minus_tokenizer"]].agg(
            ["mean", "std", "count"]).to_csv(root / "figure5_cosine_summary.csv")
    e4 = (tables["readouts"].query('target=="all"')
          .groupby(["family", "contrast", "fold", "stage", "split", "readout"]).mae.mean()
          .unstack("readout").reset_index())
    e4["intercept_gain"] = e4.common - e4.intercept
    e4["interaction_gain"] = e4.intercept - e4.interaction
    e4.to_csv(root / "figure5_readout_fold_gains.csv", index=False)
    e4.groupby(["family", "contrast", "stage", "split"])[
        ["common", "intercept", "interaction", "intercept_gain", "interaction_gain"]
    ].mean().reset_index().to_csv(root / "figure5_readout_macro.csv", index=False)
    ep = tables["e3_paired_errors"]
    e3fold = ep.groupby(["family", "contrast", "fold", "split", "representation", "target"])[
        ["cross_cost"]].mean().reset_index()
    e3fold.to_csv(root / "figure5_transfer_fold_effects.csv", index=False)
    e3fold.groupby(["family", "contrast", "split", "representation", "target"])[
        ["cross_cost"]].mean().to_csv(root / "figure5_transfer_macro.csv")
    rows = []
    for key, frame in {"e3": ep, "e4": pd.concat(e4pairs)}.items():
        cols = ["cross_cost"] if key == "e3" else ["intercept_gain", "interaction_gain"]
        keys = (["family", "contrast", "split", "representation", "target"] if key == "e3"
                else ["family", "contrast", "stage", "split"])
        for keyv, gg in frame.groupby(keys):
            for col in cols:
                rows.append(dict(zip(keys, keyv)) | dict(effect=col, mean=float(gg[col].mean()),
                                                         **interval(gg, col)))
    pd.DataFrame(rows).to_csv(root / "country_intervals.csv", index=False)
    tables["e5_summary"].groupby(["family", "contrast", "group"])[
        ["mae", "rmse", "bias", "median_residual"]].mean().to_csv(root / "figure5_error_macro.csv")
    atomic_json(root / "coverage.json", coverage)
    atomic_json(root / "audit.json", dict(
        valid=True, training_budgets=sorted(budgets), cohorts=len(coverage),
        sufficient=len(e4pairs),
        insufficient=sum(x["status"] == "insufficient" for x in coverage),
        uncertainty="999 country resamples conditional on fitted probes; no refit uncertainty. "
                    "Repeated folds/splits/years are not independent.",
        exclusions="Insufficient cohorts remain in coverage, never silently replaced."))
    if not a.no_plots:
        plot(root, geo, e4, pca_jobs)
    print(f"Audited {len(e4pairs)} sufficient cohorts; wrote {root}")


def plot(root, geo, e4, pca_jobs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = ["raw", "tokenizer", "block2", "block4", "final"]
    for contrast in geo.contrast.unique():
        fig, ax = plt.subplots(figsize=(7, 4))
        for family, g in geo[geo.contrast == contrast].groupby("family"):
            means = g.groupby("stage").direction_cosine.mean().reindex(stages)
            ax.plot(stages, means, "-o", label=family)
        ax.set(ylim=(-1.05, 1.05), ylabel="SOC direction cosine",
               title=contrast + " (fold-equal descriptive means)")
        ax.legend(); fig.tight_layout()
        fig.savefig(root / ("figure5_cosine_" + contrast + ".png"), dpi=180); plt.close(fig)
    for (family, contrast), g in e4.query('stage=="final_native" and split=="pair_random"').groupby(
            ["family", "contrast"]):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["common", "intercept", "interaction"],
               g[["common", "intercept", "interaction"]].iloc[0])
        ax.set(ylabel="Test MAE (g/kg)", title=f"{family}: {contrast}")
        fig.tight_layout()
        fig.savefig(root / f"figure5_readouts_{family}_{contrast}.png", dpi=180); plt.close(fig)
    # PCA projection of the final representation, fitted on the matched cohort.
    from sklearn.decomposition import PCA
    for done, features, ids in pca_jobs:
        job = root / "cohorts" / (done["dataset"] + "_" + done["contrast"])
        if not (job / "pairs.csv").exists():
            continue
        pair = pd.read_csv(job / "pairs.csv")
        lookup = {int(v): i for i, v in enumerate(ids)}
        a = np.array([lookup[int(v)] for v in pair.point_id_A if int(v) in lookup])
        b = np.array([lookup[int(v)] for v in pair.point_id_B if int(v) in lookup])
        if not len(a) or not len(b):
            continue
        z = PCA(n_components=2, svd_solver="randomized", random_state=0).fit_transform(features[np.r_[a, b]])
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ax.scatter(z[:len(a), 0], z[:len(a), 1], s=9, alpha=.55, label="group A")
        ax.scatter(z[len(a):, 0], z[len(a):, 1], s=9, alpha=.55, label="group B")
        ax.set(xlabel="PC1", ylabel="PC2",
               title=f"{done['dataset']} {done['contrast']} (final representation)")
        ax.legend(); fig.tight_layout()
        fig.savefig(root / f"figure5_pca_{done['dataset']}_{done['contrast']}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
