"""Reproduce one scenario/variant/fold. Run as python -m exp.performance.train.

``--variant full`` (the default) trains the complete NEXT model reported in the
paper; the other names select one of the component ablations.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from exp import protocol as P
from exp.ablations.variants import VARIANTS, training_flags
from . import engine
from .data import SCENARIOS, load_scenario, fold_indices, metrics, atomic_json

MODEL_NAME = "next"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=SCENARIOS, required=True)
    p.add_argument("--variant", choices=VARIANTS, default="full")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--results", type=Path, default=Path("results/performance"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=P.EPOCHS)
    p.add_argument("--patience", type=int, default=P.PATIENCE)
    p.add_argument("--batch-size", type=int, default=P.BATCH_SIZE)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if a.epochs < 1 or a.batch_size < 2 or a.num_workers < 0 or a.patience < 1:
        raise ValueError("Invalid training argument")
    a.use_schedule = training_flags(a.variant)["use_schedule"]
    a.use_clip = training_flags(a.variant)["use_clip"]
    s = load_scenario(a.scenario, a.data_root)
    if f"fold_val_{a.fold}" not in s["folds"]:
        raise ValueError("Fold out of range")
    tr, stop, ev = fold_indices(s, a.fold)
    label = MODEL_NAME if a.variant == "full" else a.variant
    out = a.results / a.scenario / label / f"fold{a.fold}"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}. Choose a new results directory.")
    out.mkdir(parents=True)
    cfg = {"scenario": a.scenario, "model": MODEL_NAME, "variant": a.variant, "fold": a.fold,
           "seed": P.SEED_BASE + a.fold,
           "epochs": a.epochs, "patience": a.patience, "batch_size": a.batch_size,
           "num_workers": a.num_workers, "device": a.device, "smoke": a.smoke,
           "n_train": len(tr), "n_early_stop": len(stop), "n_eval": len(ev),
           "input": "common_raw_representation_no_one_sided_conversion",
           "optimizer": "AdamW", "lr": P.LR, "weight_decay": P.WEIGHT_DECAY,
           "schedule": "3pct_warmup_cosine" if a.use_schedule else "constant",
           "clip": P.CLIP_NORM if a.use_clip else None,
           "precision": "BF16_autocast_FP32_loss" if a.device.startswith("cuda") else "FP32",
           "selection": "within-year held-out fold also selects checkpoint; transfer source-only 10% stop subset",
           "metric_units": "SOC g/kg (R2 and correlation dimensionless)",
           "source_year": s["source"], "target_year": s["target"]}
    for name, idx in [("train", tr), ("stop", stop), ("eval", ev)]:
        cfg[name + "_ids_sha256"] = hashlib.sha256(s["ids"][idx].tobytes()).hexdigest()
    atomic_json(out / "config.json", cfg)
    used, pred, report = engine.fit_neural(a, s, tr, stop, ev, out)
    truth = s["target_y"][used].astype(np.float32)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    np.savez_compressed(out / "predictions.npz", point_ids=s["ids"][used],
                        y_true_soc=truth, y_pred_soc=pred)
    report.update(model=MODEL_NAME, variant=a.variant, scenario=a.scenario, fold=a.fold,
                  seed=P.SEED_BASE + a.fold, batch_size=a.batch_size, n_eval=len(used),
                  smoke=a.smoke)
    value = {"report": report, "metrics": metrics(truth, pred)}
    atomic_json(out / "metrics.json", value)
    print(json.dumps(value, indent=2))
    return out


if __name__ == "__main__":
    main()
