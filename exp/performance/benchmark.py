"""Measure NEXT latency, throughput, parameters, conv/linear FLOPs and GPU memory.

The FLOP estimate counts Conv1d/Linear multiply-adds as two FLOPs, excluding
normalization, nonlinearities and reductions. It is a documented lower bound,
NOT an exact whole-model FLOP total: divide by two for the multiply-accumulate
count quoted in the paper.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from exp.ablations.variants import build


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if min(a.iterations, a.batch_size) < 1 or a.warmup < 0:
        raise ValueError("Invalid counts")
    torch.set_num_threads(1)
    device = torch.device(a.device)
    torch.manual_seed(0)
    model = build("full").to(device).eval()
    x = torch.randn(a.batch_size, 4200, device=device)
    count = [0]
    hooks = []

    def hook(module, inputs, output):
        if isinstance(module, torch.nn.Conv1d):
            k = module.in_channels // module.groups * module.kernel_size[0]
        else:
            k = module.in_features
        count[0] += 2 * output.numel() * k

    for layer in model.modules():
        if isinstance(layer, (torch.nn.Conv1d, torch.nn.Linear)):
            hooks.append(layer.register_forward_hook(hook))
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and a.bf16):
            model(x)
    for h in hooks:
        h.remove()
    times = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for i in range(a.warmup + a.iterations):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and a.bf16):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t
            if i >= a.warmup:
                times.append(elapsed)
    median = float(np.median(times))
    row = dict(batch_size=a.batch_size, latency_ms_batch=median * 1000,
               throughput_samples_s=a.batch_size / median,
               parameters=sum(q.numel() for q in model.parameters()),
               conv_linear_flops_per_sample=count[0] // a.batch_size,
               conv_linear_macs_per_sample=count[0] // a.batch_size // 2,
               peak_allocated_mib=(torch.cuda.max_memory_allocated(device) / 2 ** 20
                                   if device.type == "cuda" else None),
               device=str(device),
               precision="bf16" if a.bf16 and device.type == "cuda" else "fp32",
               torch=torch.__version__)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
