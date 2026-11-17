"""Frozen NEXT feature extraction, CPU/CUDA portable."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exp.ablations.variants import build
from exp.performance.data import load_scenario, fold_indices
from .io import atomic_json, sha

STAGES = ("raw", "tokenizer", "block2", "block4", "final")


def load_checkpoint(path, device="cpu"):
    # Only load your own or otherwise trusted PyTorch checkpoints.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build(ck.get("variant", "full"))
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    return model, ck


def metadata(data_root, year, ids):
    root = Path(data_root) / "processed"
    d = pd.read_csv(root / f"LUCAS{year}" / "features.csv").set_index("POINT_ID").loc[ids].reset_index()
    if year == 2015:
        # 2015 texture is a same-point 2009 proxy; it is never imputed.
        proxy = pd.read_csv(root / "LUCAS2009" / "features.csv").set_index("POINT_ID").reindex(ids)
        for k in ["sand_pct", "clay_pct", "silt_pct"]:
            d[k] = proxy[k].to_numpy()
    d["texture_year"] = 2009
    d["cover"] = d[f"LC1_{year}"].fillna("").astype(str)
    return d


def extract(data_root, scenario, fold, year, checkpoint, out, device="cpu", batch_size=64,
            reference=None, max_samples=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{scenario}_fold{fold}_{year}"
    s = load_scenario(scenario, data_root)
    _, _, ev = fold_indices(s, fold)
    if str(year) not in (s["source"], s["target"]):
        raise ValueError("Year is not part of this scenario")
    if max_samples is not None:
        ev = ev[:max_samples]
    ids = s["ids"][ev]
    source = s["source_spectra"] if str(year) == s["source"] else s["target_spectra"]
    x = np.asarray(source[ev], np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite spectra")
    d = metadata(data_root, year, ids)
    m, ck = load_checkpoint(checkpoint, device)
    arrays = {k: [] for k in STAGES[1:]}
    pred = []
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def pool(a):
        return torch.cat([a.mean(1), a.amax(1)], -1)

    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[start:start + batch_size], device=device)
            a = m.patch_embed(batch)
            arrays["tokenizer"].append(pool(a).cpu().numpy())
            a = a + m.pos_embed
            for k, b in enumerate(m.blocks):
                a = a + b["token_mixer"](b["norm1"](a))
                a = a + b["mlp"](b["norm2"](a))
                if k in (1, 3):
                    arrays[f"block{k + 1}"].append(pool(a).cpu().numpy())
            a = m.norm(a)
            pooled = pool(a)
            arrays["final"].append(pooled.cpu().numpy())
            y = m.head(pooled).squeeze(-1) * ck["std"] + ck["mean"]
            pred.append(y.cpu().numpy())
            direct = m(batch) * ck["std"] + ck["mean"]
            if not torch.allclose(y, direct, rtol=1e-5, atol=1e-4):
                raise ValueError("Manual feature path differs")
    z = {k: np.concatenate(v) for k, v in arrays.items()}
    z.update(raw=x, ids=ids, prediction=np.concatenate(pred))
    if not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError("Nonfinite extracted feature")
    reproduction = {}
    if reference is not None:
        with np.load(reference) as r:
            if not np.array_equal(r["point_ids"], ids):
                raise ValueError("Reference IDs differ")
            reproduction = dict(max_abs=float(np.max(abs(r["y_pred_soc"] - z["prediction"]))))
    file = out / (name + ".npz")
    np.savez_compressed(file, **z)
    d.to_csv(out / (name + "_metadata.csv"), index=False)
    cfgpath = Path(checkpoint).parent / "config.json"
    cfg = json.loads(cfgpath.read_text(encoding="utf-8")) if cfgpath.exists() else {}
    info = dict(smoke=max_samples is not None, training_epoch_budget=cfg.get("epochs"),
                checkpoint_epoch=ck.get("epoch"), dataset=name, scenario=scenario, fold=fold,
                year=year, n=len(ids), checkpoint_sha256=sha(checkpoint), features=file.name,
                precision="FP32 TF32 disabled", manual_forward_verified=True,
                reference_reproduction=reproduction,
                feature_summary="mean+max token pooling; full token geometry not retained")
    atomic_json(out / (name + "_extraction.json"), info)
    d["prediction"] = z["prediction"]
    return z, d, s, info
