"""Run the frozen-representation analyses for one NEXT checkpoint and year.

One invocation builds one matched cohort (texture or land cover) from a single
held-out fold and writes the representation geometry, the transfer probes, the
nested readouts and the residuals of the frozen model. Aggregate the cohorts
with ``python -m exp.analysis.report_behavior``.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exp import protocol as P
from .features import STAGES, extract
from .matching import matched, splits, geometry, CONTRASTS
from .probes import readouts, cross_environment, residuals
from .io import atomic_json, sha


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--scenario", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--year", type=int, choices=[2009, 2015], required=True)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Trusted NEXT best.pt from the same training budget")
    p.add_argument("--reference", type=Path,
                   help="Optional same-year predictions.npz for precision replay comparison")
    p.add_argument("--results-root", type=Path, default=Path("results/behavior"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--contrasts", nargs="+", choices=CONTRASTS, default=list(CONTRASTS))
    p.add_argument("--smoke", action="store_true",
                   help="Bound extraction to 128 held-out rows; diagnostic only")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    if a.smoke and a.results_root == Path("results/behavior"):
        p.error("--smoke requires a separate --results-root")
    a.results_root.mkdir(parents=True, exist_ok=True)
    manifest = a.results_root / "manifests" / f"{a.scenario}_fold{a.fold}_{a.year}.json"
    if manifest.exists():
        raise FileExistsError(
            f"Dataset already extracted: {manifest}. Choose a new results root to avoid "
            f"mixing checkpoints.")
    z, d, s, info = extract(a.data_root, a.scenario, a.fold, a.year, a.checkpoint,
                            a.results_root / "features", a.device, a.batch_size,
                            a.reference, 128 if a.smoke else None)
    atomic_json(a.results_root / "manifests" / (info["dataset"] + ".json"), info)
    atomic_json(a.results_root / "protocol.json", dict(
        encoder_training=False, epochs=P.EPOCHS, patience=P.PATIENCE,
        output="scalar SOC regression head",
        split="three paired 60/20/20 plus country-blocked when >=4 countries and >=8 pairs per part",
        probes="source-train scaling/PCA; validation-only ridge selection; no test fitting",
        limitations=[
            "Observed SOC is used for conditional matching, not deployment.",
            "2015 texture is a 2009 same-point proxy.",
            "Within-year evaluation folds also served encoder early stopping.",
            "Overlapping folds, years and repeated pair splits are not independent replications.",
            "Pooled layer geometry is descriptive, not causal or mineral-specific."]))
    coverage = []
    for contrast in a.contrasts:
        job = a.results_root / "cohorts" / (info["dataset"] + "_" + contrast)
        job.mkdir(parents=True, exist_ok=True)
        pairs, balance, counts = matched(d, contrast)
        aa, bb = pairs[:, :2].astype(int).T
        pair = pd.DataFrame(dict(point_id_A=d.POINT_ID.to_numpy()[aa],
                                 point_id_B=d.POINT_ID.to_numpy()[bb],
                                 country=d.country.to_numpy()[aa],
                                 SOC_A=d.OC_gkg.to_numpy()[aa],
                                 SOC_B=d.OC_gkg.to_numpy()[bb]))
        pair.to_csv(job / "pairs.csv", index=False)
        pd.DataFrame(balance).to_csv(job / "balance.csv", index=False)
        row = dict(smoke=a.smoke, dataset=info["dataset"], scenario=a.scenario, fold=a.fold,
                   year=a.year, contrast=contrast, n_pairs=len(pair),
                   n_countries=int(pair.country.nunique()), **counts)
        coverage.append(row)
        if len(pair) < 50:
            atomic_json(job / "complete.json", dict(**row, status="insufficient"))
            continue
        if len(set(aa) | set(bb)) != 2 * len(pair):
            raise ValueError("Matching repeats a point")
        available = splits(pairs, d)
        sp = pd.DataFrame([dict(split=mode, seed=seed, part=part, pair_index=int(q))
                           for mode, seed, tr, va, te in available
                           for part, ix in [("train", tr), ("validation", va), ("test", te)]
                           for q in ix])
        sp.to_csv(job / "splits.csv", index=False)
        geo = []
        metrics = []
        predictions = []
        for stage in STAGES:
            g, _, _ = geometry(z[stage], d, pairs)
            geo.append(dict(stage=stage, **g))
            for split in available:
                mm, pp = readouts(z[stage], d, pairs, stage, *split)
                metrics += mm
                predictions += pp
        for split in available:
            mm, pp = readouts(z["final"], d, pairs, "final_native", *split)
            metrics += mm
            predictions += pp
        pd.DataFrame(geo).to_csv(job / "geometry.csv", index=False)
        pd.DataFrame(metrics).to_csv(job / "readouts.csv", index=False)
        pd.DataFrame(predictions).to_csv(job / "probe_predictions.csv", index=False)
        cross_environment(row, a.results_root / "features" / (info["dataset"] + ".npz"),
                          d, pair, sp, aa, bb, job)
        residual = d.iloc[np.r_[aa, bb]].copy()
        residual["group"] = np.r_[np.zeros(len(aa), int), np.ones(len(bb), int)]
        residual["residual"] = residual.prediction - residual.OC_gkg
        residual.to_csv(job / "original_residuals.csv", index=False)
        residuals(job, pair, job)
        atomic_json(job / "complete.json", dict(**row, status="complete",
                   checkpoint_sha256=info["checkpoint_sha256"],
                   pairing_sha256=sha(job / "pairs.csv"),
                   splits_sha256=sha(job / "splits.csv")))
        print(f"Completed {job.name}: {len(pair)} pairs", flush=True)
    atomic_json(a.results_root / "coverage" / (info["dataset"] + ".json"), coverage)


if __name__ == "__main__":
    main()
