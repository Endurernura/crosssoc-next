"""Run the 15 checkpoint-year datasets sequentially, without schedulers.

Five 2009 spatial-held-out checkpoints are each applied to their own held-out
2009 rows, and the same five 2009-to-2015 checkpoints are applied to both the
source-2009 and target-2015 spectra of the held-out revisited points:
5 + 5 x 2 = 15 datasets.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from exp import protocol as P


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--checkpoints-root", type=Path, required=True)
    p.add_argument("--results-root", type=Path, default=Path("results/behavior"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--training-budget", type=int, default=P.EPOCHS)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if any(f < 0 or f > 4 for f in a.folds):
        p.error("Behavior scenarios use folds 0-4")
    for scenario, years in [("l09_spatial5", [2009]), ("transfer_09_to_15", [2009, 2015])]:
        for fold in a.folds:
            checkpoint = a.checkpoints_root / scenario / "next" / f"fold{fold}" / "best.pt"
            if not a.dry_run:
                cfg = json.loads(checkpoint.with_name("config.json").read_text(encoding="utf-8"))
                if cfg.get("smoke") or cfg.get("epochs") != a.training_budget or cfg.get("variant") != "full":
                    raise ValueError(f"Wrong checkpoint protocol: {checkpoint}")
            for year in years:
                cmd = [sys.executable, "-m", "exp.analysis.behavior",
                       "--data-root", str(a.data_root), "--scenario", scenario,
                       "--fold", str(fold), "--year", str(year),
                       "--checkpoint", str(checkpoint), "--results-root", str(a.results_root),
                       "--device", a.device]
                print(subprocess.list2cmdline(cmd), flush=True)
                if not a.dry_run:
                    subprocess.run(cmd, check=True)
    cmd = [sys.executable, "-m", "exp.analysis.report_behavior",
           "--results-root", str(a.results_root)]
    print(subprocess.list2cmdline(cmd), flush=True)
    if not a.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
