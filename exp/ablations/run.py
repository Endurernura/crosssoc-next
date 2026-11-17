"""Run the component-ablation matrix sequentially, with dry-run support.

5 variants x 3 distribution-shift settings x 5 folds = 75 matched runs, all at
the main training budget. Use --variants / --scenarios / --folds for a subset.
"""
import argparse
import subprocess
import sys
from pathlib import Path
from exp import protocol as P
from .variants import VARIANTS

SCENARIOS = ("l09_spatial5", "transfer_09_to_15", "transfer_15_to_09")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--results-root", type=Path, default=Path("results/ablations"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=P.EPOCHS)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    if any(f < 0 or f > 4 for f in a.folds):
        p.error("These controlled scenarios have folds 0 through 4")
    for scenario in a.scenarios:
        for fold in a.folds:
            for variant in a.variants:
                cmd = [sys.executable, "-m", "exp.performance.train", "--variant", variant,
                       "--scenario", scenario, "--fold", str(fold),
                       "--data-root", str(a.data_root), "--results", str(a.results_root),
                       "--epochs", str(a.epochs), "--patience", str(P.PATIENCE),
                       "--batch-size", str(P.BATCH_SIZE), "--device", a.device]
                if a.smoke:
                    cmd.append("--smoke")
                print(subprocess.list2cmdline(cmd), flush=True)
                if not a.dry_run:
                    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
