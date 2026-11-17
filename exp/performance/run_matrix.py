"""List or run the full main-performance matrix sequentially (45 folds)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from exp import protocol as P
from .data import SCENARIOS, fold_count

MAIN_VARIANT = "full"
MAIN_LABEL = "next"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=("all",) + tuple(SCENARIOS), default="all")
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--results", type=Path, default=Path("results/performance"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--skip-complete", action="store_true")
    a = p.parse_args()
    jobs = []
    for s in (SCENARIOS if a.scenario == "all" else [a.scenario]):
        for fold in range(fold_count(s, a.data_root)):
            cmd = [sys.executable, "-m", "exp.performance.train", "--scenario", s,
                   "--variant", MAIN_VARIANT, "--fold", str(fold),
                   "--data-root", str(a.data_root), "--results", str(a.results),
                   "--device", a.device]
            out = a.results / s / MAIN_LABEL / f"fold{fold}"
            if a.skip_complete and (out / "metrics.json").exists():
                from .validate import validate_run
                validate_run(out, a.data_root)
                c = json.loads((out / "config.json").read_text())
                expected = {"scenario": s, "model": MAIN_LABEL, "variant": MAIN_VARIANT,
                            "fold": fold, "seed": P.SEED_BASE + fold, "epochs": P.EPOCHS,
                            "batch_size": P.BATCH_SIZE, "patience": P.PATIENCE}
                if any(c.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Existing result has a different protocol: {out}")
                continue
            jobs.append(cmd)
    print(json.dumps({"jobs": len(jobs), "execute": a.execute, "commands": jobs}, indent=2))
    if a.execute:
        for cmd in jobs:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
