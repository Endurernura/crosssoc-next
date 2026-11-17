"""Small synthetic CPU checks; generated numbers are not scientific evidence."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from exp.ablations.variants import VARIANTS, build, training_flags
from model.next import build_next
from .matching import matched, splits, geometry, common_support
from .probes import readouts, cross_environment, residuals
from .statistics import cv_inference, bh
from .io import atomic_json, sha
from .report_behavior import main as report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.output.exists():
        raise FileExistsError("Choose a new diagnostic output directory")
    a.output.mkdir(parents=True)
    torch.set_num_threads(1)
    rng = np.random.default_rng(8)
    checks = []
    torch.manual_seed(42)
    state = build_next().state_dict()
    for variant in VARIANTS:
        torch.manual_seed(42)
        m = build(variant)
        for k, v in state.items():
            if k in m.state_dict() and not k.startswith("patch_embed."):
                assert torch.equal(v, m.state_dict()[k]), (variant, k)
        m.train()
        z = m(torch.randn(2, 4200))
        z.square().mean().backward()
        assert tuple(z.shape) == (2,) and bool(torch.isfinite(z).all())
        checks.append(dict(variant=variant,
                           parameters=sum(q.numel() for q in m.parameters()),
                           **training_flags(variant)))
    n = 60
    y = np.linspace(8, 110, n)
    countries = np.tile(np.array(["A", "B", "C", "D", "E", "F"]), 10)
    d = pd.DataFrame(dict(POINT_ID=np.arange(120), OC_gkg=np.r_[y, y + .2],
                          country=np.r_[countries, countries],
                          pH_H2O=np.full(120, 6.),
                          sand_pct=np.r_[np.full(n, 75.), np.full(n, 20.)],
                          clay_pct=np.r_[np.full(n, 10.), np.full(n, 45.)],
                          CaCO3_gkg=np.full(120, 10.)))
    pairs, balance, _ = matched(d, "texture")
    assert len(pairs) == 60
    # The cover contrast matches on texture, so the synthetic cohort needs one
    # common texture level for both cover groups.
    d_cover = d.copy()
    d_cover["sand_pct"] = 40.
    d_cover["clay_pct"] = 20.
    d_cover["cover"] = np.r_[np.full(n, "B1"), np.full(n, "E1")]
    assert len(matched(d_cover, "crop_grass")[0]) == 60
    d = d_cover
    aa, bb = pairs[:, :2].astype(int).T
    available = splits(pairs, d)
    assert len(available) == 4
    for mode, seed, tr, va, te in available:
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
        if mode == "country_blocked":
            assert not set(d.country.iloc[aa[tr]]) & set(d.country.iloc[aa[te]])
    x = rng.normal(size=(120, 256))
    x[:, 0] = d.OC_gkg / 20 + rng.normal(size=120)
    d["prediction"] = d.OC_gkg + rng.normal(size=120)
    geo, _, _ = geometry(x, d, pairs)
    assert np.isfinite(geo["direction_cosine"])
    root = a.output / "synthetic_behavior"
    job = root / "cohorts" / "fixture_texture"
    job.mkdir(parents=True)
    pair = pd.DataFrame(dict(point_id_A=d.POINT_ID.iloc[aa].to_numpy(),
                             point_id_B=d.POINT_ID.iloc[bb].to_numpy(),
                             country=d.country.iloc[aa].to_numpy(),
                             SOC_A=d.OC_gkg.iloc[aa].to_numpy(),
                             SOC_B=d.OC_gkg.iloc[bb].to_numpy()))
    pair.to_csv(job / "pairs.csv", index=False)
    pd.DataFrame(balance).to_csv(job / "balance.csv", index=False)
    sp = pd.DataFrame([dict(split=mode, seed=seed, part=part, pair_index=int(q))
                       for mode, seed, tr, va, te in available
                       for part, ix in [("train", tr), ("validation", va), ("test", te)]
                       for q in ix])
    sp.to_csv(job / "splits.csv", index=False)
    cache = root / "features" / "fixture.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=d.POINT_ID, final=x)
    row = dict(dataset="fixture_texture", scenario="l09_spatial5", fold=0, year=2009,
               contrast="texture")
    cross_environment(row, cache, d, pair, sp, aa, bb, job)
    mm = []
    pp = []
    gg = []
    for stage in ["raw", "tokenizer", "block2", "block4", "final", "final_native"]:
        for split in available:
            r, pred = readouts(x, d, pairs, stage, *split)
            mm += r
            pp += pred
        if stage != "final_native":
            gg.append(dict(stage=stage, **geo))
    pd.DataFrame(mm).to_csv(job / "readouts.csv", index=False)
    pd.DataFrame(pp).to_csv(job / "probe_predictions.csv", index=False)
    pd.DataFrame(gg).to_csv(job / "geometry.csv", index=False)
    res = d.iloc[np.r_[aa, bb]].copy()
    res["group"] = np.r_[np.zeros(n, int), np.ones(n, int)]
    res["residual"] = res.prediction - res.OC_gkg
    res.to_csv(job / "original_residuals.csv", index=False)
    residuals(job, pair, job)
    atomic_json(job / "complete.json", dict(**row, smoke=True, status="complete",
               n_pairs=n, pairing_sha256=sha(job / "pairs.csv"),
               splits_sha256=sha(job / "splits.csv")))
    report(["--results-root", str(root), "--include-smoke", "--no-plots"])
    assert np.isfinite(cv_inference([1, 2, 3, 2, 1], .25)["p_cv_corrected"])
    assert np.allclose(bh([.01, .04]), [.02, .04])
    q = pd.DataFrame(dict(truth=d.OC_gkg, pred=d.prediction, country=d.country,
                          POINT_ID=np.arange(len(d))))
    q["sand"] = np.arange(120) < 60
    q["clay"] = ~q.sand
    q["soc_bin"] = np.floor(q.truth)
    chosen, _ = common_support(q, ["sand", "clay"], 1.)
    assert len(chosen["sand"]) == len(chosen["clay"])
    atomic_json(a.output / "checks.json", dict(
        passed=True, synthetic_only=True, variants=checks,
        tests=["variant shared states and scalar outputs",
               "matching and country-disjoint splits",
               "representation geometry", "transfer probes, nested readouts and residuals",
               "independent behavior report audit", "CV/BH helpers",
               "coarsened common support"]))
    print("SYNTHETIC CPU CHECKS PASSED")


if __name__ == "__main__":
    main()
