"""Validate and read portable training outputs before any statistical analysis."""
import json
from pathlib import Path

import numpy as np

from exp.performance.data import load_scenario, fold_indices
from .statistics import score
from .io import sha

MAIN_LABEL = "next"


def read_runs(results_root, data_root, variant=None, include_smoke=False):
    seen = set()
    cache = {}
    for path in sorted(Path(results_root).rglob("predictions.npz")):
        cfgpath = path.parent / "config.json"
        if not cfgpath.exists():
            continue
        cfg = json.loads(cfgpath.read_text(encoding="utf-8"))
        if cfg.get("smoke") and not include_smoke:
            continue
        run_variant = cfg.get("variant", "full")
        if variant and run_variant != variant:
            continue
        scenario = cfg["scenario"]
        fold = int(cfg["fold"])
        budget = int(cfg["epochs"])
        label = MAIN_LABEL if run_variant == "full" else run_variant
        key = (scenario, run_variant, budget, fold)
        if key in seen:
            raise ValueError(f"Duplicate run identity {key}; choose a narrower root")
        seen.add(key)
        if scenario not in cache:
            cache[scenario] = load_scenario(scenario, data_root)
        data = cache[scenario]
        tr, _, ev = fold_indices(data, fold)
        with np.load(path, allow_pickle=False) as z:
            ids, y, pred = z["point_ids"], z["y_true_soc"], z["y_pred_soc"]
        if not np.array_equal(ids, data["ids"][ev]):
            raise ValueError(f"IDs differ from evaluation fold: {path}")
        if not np.allclose(y, data["target_y"][ev], rtol=0, atol=2e-5):
            raise ValueError(f"Truth mismatch: {path}")
        if y.shape != (len(ev),) or pred.shape != y.shape:
            raise ValueError(f"Invalid prediction array shape: {path}")
        mm = score(y, pred)
        saved = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
        for name in ["r2", "rmse", "mae", "pearson"]:
            if name in saved["metrics"] and not np.isclose(
                    mm[name], saved["metrics"][name], rtol=1e-6, atol=1e-6, equal_nan=True):
                raise ValueError(f"Saved metric mismatch {name}: {path}")
        yield dict(scenario=scenario, fold=fold, budget=budget, model=label,
                   variant=run_variant, config=cfg, source=path,
                   source_sha256=sha(path), ids=ids, truth=y, prediction=pred,
                   data=data, metrics=mm, report=saved["report"],
                   test_train_ratio=len(ev) / len(tr))
