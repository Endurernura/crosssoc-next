"""Fold-equal summaries and paired variant-minus-reference differences."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .predictions import read_runs
from .statistics import cv_inference, bh
from .io import atomic_json

METRICS = ["r2", "rmse", "mae", "pearson"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", default="full")
    a = p.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in read_runs(a.results_root, a.data_root):
        rows.append(dict(scenario=r["scenario"], fold=r["fold"], budget=r["budget"],
                         variant=r["variant"], test_train_ratio=r["test_train_ratio"],
                         **r["metrics"], params=r["report"].get("params"),
                         runtime_s=r["report"].get("runtime_s"),
                         epochs_run=r["report"].get("epochs_run"),
                         prediction_sha256=r["source_sha256"]))
    if not rows:
        raise ValueError("No completed non-smoke predictions found")
    f = pd.DataFrame(rows)
    f.to_csv(a.output / "fold_metrics.csv", index=False)
    summary = f.groupby(["budget", "scenario", "variant"])[
        METRICS + ["params", "runtime_s"]].agg(["mean", "std", "count"])
    summary.columns = ["_".join(k) for k in summary.columns]
    summary.to_csv(a.output / "macro_summary.csv")
    tests = []
    paired = []
    for (budget, scenario), g in f.groupby(["budget", "scenario"]):
        for metric_name in METRICS:
            wide = g.pivot(index="fold", columns="variant", values=metric_name)
            if a.reference not in wide:
                continue
            for variant in wide.columns:
                if variant == a.reference:
                    continue
                v = (wide[variant] - wide[a.reference]).dropna()
                for fold, value in v.items():
                    paired.append(dict(budget=budget, scenario=scenario, fold=fold,
                                       variant=variant, metric=metric_name, delta=value))
                tests.append(dict(budget=budget, scenario=scenario, variant=variant,
                                  metric=metric_name,
                                  **cv_inference(v, g.test_train_ratio.mean())))
    pd.DataFrame(paired).to_csv(a.output / "paired_fold_differences.csv", index=False)
    t = pd.DataFrame(tests)
    if len(t):
        for _, idx in t.groupby("budget").groups.items():
            t.loc[idx, "q_bh"] = bh(t.loc[idx, "p_cv_corrected"])
    t.to_csv(a.output / "paired_significance.csv", index=False)
    atomic_json(a.output / "audit.json", dict(
        valid=True, runs=len(f), reference=a.reference,
        uncertainty="Fold-equal sample SD; approximate CV correction and sign-flip sensitivity, "
                    "not independent training replicates.",
        timing="Saved wall time is environment dependent; not a normalized throughput benchmark.",
        direction="All deltas are variant minus reference; positive R2/correlation is favorable, "
                  "positive errors unfavorable."))
    print(f"Validated {len(f)} runs; wrote {a.output}")


if __name__ == "__main__":
    main()
