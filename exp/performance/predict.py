"""Predict from a trusted local checkpoint and [N,4200] float32 NPY."""
import argparse
from pathlib import Path

import numpy as np
import torch

from exp.ablations.variants import build


def load_checkpoint(path, device="cpu"):
    # Only load your own or otherwise trusted PyTorch checkpoints.
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck.get("variant", "full"))
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    return model, ck


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--spectra", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()
    if a.output.suffix.lower() != ".npy":
        p.error("--output must end with .npy")
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(1)
    model, ck = load_checkpoint(a.checkpoint, a.device)
    x = np.load(a.spectra, mmap_mode="r", allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 4200:
        raise ValueError("Expected [N,4200]")
    preds = []
    with torch.inference_mode():
        for i in range(0, len(x), a.batch_size):
            t = torch.as_tensor(np.array(x[i:i + a.batch_size], dtype=np.float32), device=a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=a.bf16 and a.device.startswith("cuda")):
                z = model(t)
            preds.append((z * ck["std"] + ck["mean"]).float().cpu().numpy())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.output, np.concatenate(preds))


if __name__ == "__main__":
    main()
