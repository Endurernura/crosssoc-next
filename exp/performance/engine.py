"""Run one NEXT ablation/fold with the frozen CrossSOC performance protocol."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from exp import protocol as P


class SpectraDataset:
    def __init__(self, spectra, y, indices):
        self.spectra, self.y = spectra, np.asarray(y, np.float32)
        self.indices = np.asarray(indices, np.int64)

    def __len__(self): return len(self.indices)

    def __getitem__(self, i):
        import torch
        j = self.indices[i]
        return torch.from_numpy(np.array(self.spectra[j], dtype=np.float32)), torch.tensor(self.y[j])


def build_model(variant: str):
    """Build one NEXT variant. Imported lazily so `model/` stays dependency-free."""
    from exp.ablations.variants import build
    return build(variant)


def fit_neural(a, s, train_idx, stop_idx, eval_idx, out):
    import torch
    from torch.utils.data import DataLoader
    device = torch.device(a.device)
    seed = P.SEED_BASE + a.fold
    torch.set_num_threads(a.torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # May already be configured by a calling analysis process.
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    use_schedule = getattr(a, "use_schedule", True)
    use_clip = getattr(a, "use_clip", True)
    epochs = a.epochs or P.EPOCHS
    patience = a.patience or P.PATIENCE
    if a.smoke:
        epochs, patience = 1, 1
        train_idx, stop_idx, eval_idx = train_idx[:max(a.batch_size, 64)], stop_idx[:64], eval_idx[:64]
    y_source = s["source_y"]
    mean, std = float(y_source[train_idx].mean()), float(y_source[train_idx].std())
    std = std if std >= 1e-8 else 1.0
    model = build_model(getattr(a, "variant", "full"))
    model.to(device)

    def y_for(indices, source=True):
        y = s["source_y"] if source else s["target_y"]
        return ((y - mean) / std).astype(np.float32)

    train_ds = SpectraDataset(s["source_spectra"], y_for(train_idx), train_idx)
    stop_ds = SpectraDataset(s["source_spectra"], y_for(stop_idx), stop_idx)
    eval_ds = SpectraDataset(s["target_spectra"], y_for(eval_idx, source=False), eval_idx)
    kw = dict(batch_size=a.batch_size, pin_memory=True, num_workers=a.num_workers,
              persistent_workers=a.num_workers > 0)
    gen = torch.Generator().manual_seed(seed)
    if len(train_ds) > a.batch_size and len(train_ds) % a.batch_size == 1:
        # BatchNorm-based tokenizers cannot train on a singleton final batch.
        # Merge that one sample into the preceding batch instead of dropping it,
        # preserving the complete training fold and deterministic shuffle order.
        class MergeSingletonBatchSampler:
            def __init__(self, dataset_size, batch_size, generator):
                self.dataset_size = dataset_size
                self.batch_size = batch_size
                self.generator = generator

            def __iter__(self):
                indices = torch.randperm(
                    self.dataset_size, generator=self.generator).tolist()
                split = self.dataset_size - (self.batch_size + 1)
                for start in range(0, split, self.batch_size):
                    yield indices[start:start + self.batch_size]
                yield indices[split:]

            def __len__(self):
                return self.dataset_size // self.batch_size

        batch_sampler = MergeSingletonBatchSampler(len(train_ds), a.batch_size, gen)
        loader_kw = dict(pin_memory=True, num_workers=a.num_workers,
                         persistent_workers=a.num_workers > 0)
        train_ld = DataLoader(train_ds, batch_sampler=batch_sampler, **loader_kw)
    else:
        train_ld = DataLoader(train_ds, shuffle=True, generator=gen, **kw)
    stop_ld = DataLoader(stop_ds, shuffle=False, **kw)
    eval_ld = DataLoader(eval_ds, shuffle=False, **kw)
    opt = torch.optim.AdamW(model.parameters(), lr=P.LR, weight_decay=P.WEIGHT_DECAY)
    total_steps = max(1, epochs * len(train_ld))
    warm_steps = int(P.WARMUP_FRACTION * total_steps)

    def lr_factor(step):
        if not use_schedule:
            return 1.0
        if warm_steps and step < warm_steps:
            return (step + 1) / warm_steps
        progress = (step - warm_steps) / max(1, total_steps - warm_steps)
        return 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    def loss(z, y):
        return torch.nn.functional.mse_loss(z, y)

    hist = out / "history.csv"
    with hist.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "stop_mse", "is_best", "epoch_seconds"])
    best, best_epoch, since = float("inf"), -1, 0
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(epochs):
        te = time.time()
        model.train()
        losses = []
        for x, y in train_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
                z = model(x)
            l = loss(z.float(), y.float())
            l.backward()
            if use_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), P.CLIP_NORM)
            opt.step(); sched.step(); losses.append(float(l.detach()))
        model.eval()
        sq, count = 0.0, 0
        with torch.no_grad():
            for x, y in stop_ld:
                x, y = x.to(device), y.to(device)
                with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
                    p = model(x).float()
                p, y = p * std + mean, y * std + mean
                sq += float(torch.square(p - y).sum()); count += len(y)
        score = sq / count
        improved = score < best - 1e-6
        if improved:
            best, best_epoch, since = score, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "mean": mean, "std": std,
                        "variant": getattr(a, "variant", "full")}, out / "best.pt")
        else:
            since += 1
        with hist.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, np.mean(losses), score, int(improved), time.time() - te])
        print(json.dumps(dict(epoch=epoch, train_loss=float(np.mean(losses)), stop_mse=score,
                              epoch_seconds=time.time() - te, best_epoch=best_epoch)), flush=True)
        if not np.isfinite(score):
            raise ValueError("nonfinite early-stop score")
        if since >= patience:
            break
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"]); model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in eval_ld:
            with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
                p = model(x.to(device)).float().cpu().numpy()
            preds.append(p)
    pred = np.concatenate(preds) * std + mean
    return eval_idx, pred.astype(np.float32), dict(
        variant=getattr(a, "variant", "full"),
        protocol="scheduled_SOC_regression" if use_schedule else "constant_SOC_regression",
        use_schedule=use_schedule, use_clip=use_clip,
        epochs_run=epoch + 1, best_epoch=best_epoch,
        runtime_s=time.time() - t0, train_mean=mean, train_std=std,
        peak_gpu_allocated_gib=(torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0),
        peak_gpu_reserved_gib=(torch.cuda.max_memory_reserved() / 2 ** 30 if device.type == "cuda" else 0),
        params=sum(p.numel() for p in model.parameters()))
