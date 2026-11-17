"""Aggregate fresh complete folds; macro mean/std, never pool predictions silently."""
import argparse
import json
from pathlib import Path

import pandas as pd

from exp import protocol as P
from .validate import validate_run

METRICS = ["r2", "rmse", "mae", "bias", "pearson", "spearman"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    rows = []
    for f in sorted(a.results.glob("*/*/fold*/metrics.json")):
        v = validate_run(f.parent, a.data_root)
        c = json.loads((f.parent / "config.json").read_text())
        if c.get("epochs") != P.EPOCHS or c.get("variant") != "full":
            raise ValueError(
                "Main-performance aggregation requires the 50-epoch full NEXT runs; "
                "use exp.analysis.compare_results for ablations")
        rows.append({k: v[k] for k in ["scenario", "model", "fold"]} | v["metrics"])
    if not rows:
        raise ValueError("No completed formal runs")
    df = pd.DataFrame(rows)
    if df.duplicated(["scenario", "model", "fold"]).any():
        raise ValueError("Duplicate fold identities")
    a.output.mkdir(parents=True)
    df.to_csv(a.output / "fold_metrics.csv", index=False)
    df.groupby(["scenario", "model"])[METRICS].agg(["mean", "std", "count"]).to_csv(
        a.output / "summary.csv")


if __name__ == "__main__":
    main()
