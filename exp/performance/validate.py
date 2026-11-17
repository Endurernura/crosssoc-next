"""Validate a completed run by IDs, target labels, and recalculated metrics."""
import argparse
import json
from pathlib import Path

import numpy as np

from exp import protocol as P
from .data import load_scenario, fold_indices, metrics


def validate_run(path, data_root=Path("Data"), allow_smoke=False):
    p = Path(path)
    c = json.loads((p / "config.json").read_text())
    v = json.loads((p / "metrics.json").read_text())
    label = "next" if c.get("variant", "full") == "full" else c["variant"]
    if p.name != f"fold{c['fold']}" or p.parent.name != label or p.parent.parent.name != c["scenario"]:
        raise ValueError("Directory identity differs from run configuration")
    if c.get("seed") != P.SEED_BASE + c["fold"]:
        raise ValueError("Unexpected fold seed")
    for key in ["scenario", "model", "variant", "fold", "seed", "batch_size", "smoke"]:
        if v["report"].get(key) != c.get(key):
            raise ValueError(f"Report identity mismatch: {key}")
    if c.get("smoke") and not allow_smoke:
        raise ValueError("Smoke output is not a formal experiment")
    s = load_scenario(c["scenario"], data_root)
    _, _, ev = fold_indices(s, c["fold"])
    if c.get("smoke"):
        ev = ev[:64]
    with np.load(p / "predictions.npz", allow_pickle=False) as z:
        assert np.array_equal(z["point_ids"], s["ids"][ev]), "Wrong evaluation IDs"
        assert np.array_equal(z["y_true_soc"], s["target_y"][ev].astype(np.float32)), "Wrong labels"
        assert np.isfinite(z["y_pred_soc"]).all()
        calc = metrics(z["y_true_soc"], z["y_pred_soc"])
    for k, x in calc.items():
        assert np.isclose(x, v["metrics"][k], equal_nan=True, rtol=1e-7, atol=1e-7), (k, x, v["metrics"][k])
    for name in ["best.pt", "history.csv"]:
        assert (p / name).is_file(), name
    return {"valid": True, "scenario": c["scenario"], "model": c["model"],
            "fold": c["fold"], "metrics": calc}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--allow-smoke", action="store_true")
    a = p.parse_args()
    print(json.dumps(validate_run(a.run, a.data_root, a.allow_smoke), indent=2))


if __name__ == "__main__":
    main()
