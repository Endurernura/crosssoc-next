"""Out-of-fold subgroup contrasts with SOC and country common support.

Produces the fold-level sand-minus-clay and grass-minus-crop MAE contrasts of
Figure 2c,d, before and after matching SOC levels and country composition.
Matching uses country x 1 g/kg SOC cells with equal counts per cell; it never
uses predictions.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .predictions import read_runs
from .matching import common_support
from .statistics import score, cv_inference, bh
from .io import atomic_json

GROUPS = ("sand", "clay", "crop", "grass")
DESIGNS = (("full", list(GROUPS), None),
           ("four_common", list(GROUPS), 1.),
           ("texture_pair", ["sand", "clay"], 1.),
           ("cover_pair", ["crop", "grass"], 1.))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("Data"))
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variant", default="full")
    a = p.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    features = {str(y): pd.read_csv(a.data_root / "processed" / f"LUCAS{y}" / "features.csv")
                .set_index("POINT_ID") for y in [2009, 2015]}
    records = []
    coverage = []
    balances = []
    match_rows = []
    sources = []
    ratios = {}
    seen = {}
    for r in read_runs(a.results_root, a.data_root, a.variant):
        year = r["data"]["target"]
        meta = features[year].loc[r["ids"]]
        proxy = features["2009"].reindex(r["ids"])
        d = pd.DataFrame(dict(POINT_ID=r["ids"], truth=r["truth"].astype(float),
                              pred=r["prediction"].astype(float),
                              country=meta.country.to_numpy()))
        cover = meta[f"LC1_{year}"].fillna("").astype(str)
        known = proxy[["sand_pct", "clay_pct"]].notna().all(axis=1).to_numpy()
        d["sand"] = known & (proxy.sand_pct.to_numpy() >= 65)
        d["clay"] = known & (proxy.clay_pct.to_numpy() >= 30)
        d["crop"] = cover.str.startswith("B1").to_numpy()
        d["grass"] = cover.str.startswith(("E1", "E2")).to_numpy()
        if (d.sand & d.clay).any() or (d.crop & d.grass).any():
            raise ValueError("Within-contrast group overlap")
        key = dict(budget=r["budget"], scenario=r["scenario"], model=r["model"], fold=r["fold"])
        ratios.setdefault((r["budget"], r["scenario"], r["model"]), []).append(r["test_train_ratio"])
        seen.setdefault((r["budget"], r["scenario"], r["model"]), []).extend(r["ids"].tolist())
        sources.append(dict(**key, prediction_sha256=r["source_sha256"]))
        for design, groups, width in DESIGNS:
            if width is None:
                chosen = {g: d[d[g]].copy() for g in groups}
            else:
                d["soc_bin"] = np.floor(d.truth / width).astype(int)
                chosen, matches = common_support(d, groups, width)
                match_rows.extend(dict(**key, design=design, **m) for m in matches)
            for group, q in chosen.items():
                coverage.append(dict(**key, design=design, group=group,
                                     eligible=int(d[group].sum()), n=len(q)))
                records.append(dict(**key, design=design, group=group,
                                    soc_mean=q.truth.mean(), soc_sd=q.truth.std(ddof=1),
                                    **score(q.truth, q.pred)))
            if width is not None:
                for x, y in itertools.combinations(groups, 2):
                    u, v = chosen[x], chosen[y]
                    if min(len(u), len(v)) < 2:
                        continue
                    sd = np.sqrt((u.truth.var(ddof=1) + v.truth.var(ddof=1)) / 2)
                    balances.append(dict(**key, design=design, A=x, B=y, n=len(u),
                                         soc_smd=(u.truth.mean() - v.truth.mean()) / sd if sd else np.nan,
                                         soc_ks=float(ks_2samp(u.truth, v.truth, method="asymp").statistic),
                                         country_counts_exact=u.groupby("country").size()
                                         .equals(v.groupby("country").size())))
    if not records:
        raise ValueError("No matching completed runs")
    f = pd.DataFrame(records)
    f.to_csv(a.output / "fold_metrics.csv", index=False)
    sm = f.groupby(["budget", "scenario", "model", "design", "group"])[
        ["n", "r2", "rmse", "mae"]].agg(["mean", "std", "count"])
    sm.columns = ["_".join(k) for k in sm.columns]
    counts = f.groupby(["budget", "scenario", "model", "design", "group"]).agg(
        n_total=("n", "sum"), n_fold_min=("n", "min"), n_fold_max=("n", "max"),
        folds=("fold", "nunique"))
    sm.join(counts).to_csv(a.output / "summary.csv")
    tests = []
    gaps = []
    for (budget, scenario, model, design), g in f.groupby(["budget", "scenario", "model", "design"]):
        for metric in ["r2", "rmse", "mae"]:
            wide = g.pivot(index="fold", columns="group", values=metric)
            contrasts = {}
            if {"sand", "clay"}.issubset(wide):
                contrasts["texture_gap"] = wide.sand - wide.clay
            if {"crop", "grass"}.issubset(wide):
                contrasts["cover_gap"] = wide.grass - wide.crop
            if len(contrasts) == 2:
                contrasts["signed_gap_difference"] = contrasts["texture_gap"] - contrasts["cover_gap"]
                contrasts["absolute_gap_difference"] = abs(contrasts["texture_gap"]) - abs(contrasts["cover_gap"])
            for name, v in contrasts.items():
                for fold, value in v.items():
                    gaps.append(dict(budget=budget, scenario=scenario, model=model, design=design,
                                     metric=metric, contrast=name, fold=fold, value=value))
                tests.append(dict(budget=budget, scenario=scenario, model=model, design=design,
                                  metric=metric, contrast=name,
                                  **cv_inference(v, float(np.mean(ratios[(budget, scenario, model)])))))
    t = pd.DataFrame(tests)
    # Original full-gap test families are 21 tests per contrast with all 7 scenarios.
    # Matched signed contrasts are grouped together (63 for common four).
    t["family"] = np.where(t.design.eq("full"), t.contrast,
                           np.where(t.contrast.eq("absolute_gap_difference"), "absolute", "signed"))
    for _, idx in t.groupby(["budget", "model", "design", "family"]).groups.items():
        t.loc[idx, "q_bh"] = bh(t.loc[idx, "p_cv_corrected"])
    t.to_csv(a.output / "significance.csv", index=False)
    pd.DataFrame(gaps).to_csv(a.output / "fold_gaps.csv", index=False)
    for name, data in [("coverage", coverage), ("balance", balances),
                       ("matched_sets", match_rows), ("prediction_sources", sources)]:
        pd.DataFrame(data).to_csv(a.output / (name + ".csv"), index=False)
    atomic_json(a.output / "audit.json", dict(
        valid=True, prediction_files=len(sources),
        scope="Uses only available completed folds; inspect coverage and fold counts.",
        repeated_oof_ids={str(k): len(v) - len(set(v)) for k, v in seen.items()},
        definitions="Texture: 2009 proxy sand>=65 / clay>=30. Cover: target-year B1 versus E1/E2.",
        matching="Country x 1 g/kg SOC cells, four-way common support plus pairwise support.",
        caveats=["R2 uses subgroup-specific SOC variance.",
                 "Groups from different contrasts may overlap.",
                 "Matching uses SOC, never predictions.",
                 "CV-corrected t tests are exploratory for spatial/group/transfer folds.",
                 "No causal group effect, no independent refits, no exact type-I-error guarantee."]))
    print(f"Wrote {len(f)} subgroup metric rows to {a.output}")


if __name__ == "__main__":
    main()
