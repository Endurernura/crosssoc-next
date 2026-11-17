"""Outcome-blind deterministic same-country matching and pair splits.

Two contrasts are supported, matching the cohorts reported in the paper:
``texture`` (sand >= 65% versus clay >= 30%) and ``crop_grass`` (annual-crop
cover B1 versus grass cover E1/E2). SOC is an observed matching covariate, so
these are conditional descriptive cohorts, not deployment-time groups or
estimates of causal effects.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

SEEDS = [20261020, 20261021, 20261022]
CONTRASTS = ("texture", "crop_grass")


def _scale(controls, mask):
    scale = np.std(controls[mask], 0) if mask.any() else np.ones(controls.shape[1])
    scale[scale < 1e-6] = 1
    return scale


def _pair(g0, g1, controls, scale, valid_fn, countries):
    """Deterministic greedy nearest pairs within country, without replacement."""
    candidates = []
    for country in sorted(pd.unique(countries[~pd.isna(countries)])):
        a = np.flatnonzero(g0 & (countries == country))
        b = np.flatnonzero(g1 & (countries == country))
        if not len(a) or not len(b):
            continue
        cost = cdist(controls[a] / scale, controls[b] / scale)
        ai, bi = np.where(valid_fn(a, b))
        candidates.extend((float(cost[i, j]), int(a[i]), int(b[j])) for i, j in zip(ai, bi))
    used = set()
    pairs = []
    for cost, i, j in sorted(candidates):
        if i not in used and j not in used:
            used.update([i, j])
            pairs.append((i, j, cost))
    return np.asarray(pairs, float).reshape(-1, 3)


def _balance(controls, pairs, names, scale):
    out = []
    for k, col in enumerate(names):
        a = controls[pairs[:, 0].astype(int), k] if len(pairs) else np.array([])
        b = controls[pairs[:, 1].astype(int), k] if len(pairs) else np.array([])
        out.append(dict(variable=col,
                        mean_A=float(np.mean(a)) if len(a) else None,
                        mean_B=float(np.mean(b)) if len(b) else None,
                        smd=float((a.mean() - b.mean()) / scale[k]) if len(a) else None))
    return out


def match_texture(d):
    """sandy (sand >= 65%) versus clayey (clay >= 30%), matched within country."""
    soc = d.OC_gkg.to_numpy(float)
    ph = d.pH_H2O.to_numpy(float)
    sand = d.sand_pct.to_numpy(float)
    clay = d.clay_pct.to_numpy(float)
    ca = d.CaCO3_gkg.to_numpy(float)
    controls = np.c_[soc, np.log1p(ca), ph]
    names = ["OC_gkg", "log1p_CaCO3_gkg", "pH_H2O"]
    labels = ["sand>=65%", "clay>=30%"]
    g0, g1 = sand >= 65, clay >= 30
    finite = np.isfinite(controls).all(1) & (soc >= 5) & (soc <= 120)
    g0 &= finite
    g1 &= finite
    scale = _scale(controls, g0 | g1)

    def valid(a, b):
        caliper = np.maximum(3., .10 * (soc[a, None] + soc[b][None, :]) / 2)
        ok = (np.abs(soc[a, None] - soc[b][None, :]) <= caliper)
        ok &= (np.abs(ph[a, None] - ph[b][None, :]) <= 1.0)
        ok &= (np.abs(np.log1p(ca[a, None]) - np.log1p(ca[b][None, :])) <= 1.0)
        return ok

    pairs = _pair(g0, g1, controls, scale, valid, d.country.to_numpy())
    return (pairs, _balance(controls, pairs, names, scale),
            dict(eligible_A=int(sum(g0)), eligible_B=int(sum(g1)), labels=labels))


def match_cover(d):
    """annual-crop cover (B1) versus grass cover (E1/E2), matched within country."""
    soc = d.OC_gkg.to_numpy(float)
    sand = d.sand_pct.to_numpy(float)
    clay = d.clay_pct.to_numpy(float)
    ca = np.log1p(d.CaCO3_gkg.to_numpy(float))
    ph = d.pH_H2O.to_numpy(float)
    controls = np.c_[soc, sand, clay, ca, ph]
    names = ["OC_gkg", "sand_pct", "clay_pct", "log1p_CaCO3_gkg", "pH_H2O"]
    labels = ["annual_crop_cover_B1", "grass_cover_E1_E2"]
    cover = d.cover.astype(str)
    g0 = np.array(cover.str.startswith("B1"), dtype=bool)
    g1 = np.array(cover.str.startswith(("E1", "E2")), dtype=bool)
    finite = np.isfinite(controls).all(1) & (soc >= 5) & (soc <= 120)
    g0 &= finite
    g1 &= finite
    scale = _scale(controls, g0 | g1)

    def valid(a, b):
        caliper = np.maximum(3., .10 * (soc[a, None] + soc[b][None, :]) / 2)
        ok = (np.abs(soc[a, None] - soc[b][None, :]) <= caliper)
        ok &= (np.abs(sand[a, None] - sand[b][None, :]) <= 15)
        ok &= (np.abs(clay[a, None] - clay[b][None, :]) <= 10)
        ok &= (np.abs(ca[a, None] - ca[b][None, :]) <= 1)
        ok &= (np.abs(ph[a, None] - ph[b][None, :]) <= .5)
        return ok

    pairs = _pair(g0, g1, controls, scale, valid, d.country.to_numpy())
    return (pairs, _balance(controls, pairs, names, scale),
            dict(eligible_A=int(sum(g0)), eligible_B=int(sum(g1)), labels=labels))


def matched(d, contrast):
    if contrast == "texture":
        return match_texture(d)
    if contrast == "crop_grass":
        return match_cover(d)
    raise ValueError(f"Unknown contrast {contrast}; choose {CONTRASTS}")


def cosine(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def slope(x, y):
    y = y - y.mean()
    return y @ x / max(float(y @ y), 1e-10)


def geometry(x, d, pairs, seed=20261019):
    """Between-group SOC-direction cosine, paired bootstrap and pair-swap test."""
    a, b = pairs[:, :2].astype(int).T
    y = d.OC_gkg.to_numpy(float)
    # One coordinate scale for both groups, never separate group standardisation.
    sc = StandardScaler().fit(x[np.r_[a, b]])
    u = sc.transform(x[a])
    v = sc.transform(x[b])
    sa = slope(u, y[a])
    sb = slope(v, y[b])
    obs = cosine(sa, sb)
    rng = np.random.default_rng(seed)
    boots = []
    perms = []
    for _ in range(299):
        ix = rng.integers(0, len(a), len(a))
        boots.append(cosine(slope(u[ix], y[a][ix]), slope(v[ix], y[b][ix])))
        swap = rng.random(len(a)) < .5
        uu = np.where(swap[:, None], v, u)
        vv = np.where(swap[:, None], u, v)
        ya = np.where(swap, y[b], y[a])
        yb = np.where(swap, y[a], y[b])
        perms.append(cosine(slope(uu, ya), slope(vv, yb)))
    # Descriptive centroid trajectory in shared SOC cells, no causal interpretation.
    edges = np.array([5, 10, 20, 40, 80, 120.0001])
    centers = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ia = (y[a] >= lo) & (y[a] < hi)
        ib = (y[b] >= lo) & (y[b] < hi)
        if min(sum(ia), sum(ib)) >= 8:
            centers.append((lo, hi, int(sum(ia)), int(sum(ib)), u[ia].mean(0), v[ib].mean(0)))
    direction_scale = .5 * (np.linalg.norm(sa) + np.linalg.norm(sb)) * (
        np.percentile(y[np.r_[a, b]], 75) - np.percentile(y[np.r_[a, b]], 25))
    gap = np.linalg.norm(u.mean(0) - v.mean(0)) / max(direction_scale, 1e-10)
    return dict(direction_cosine=obs,
                cosine_boot_low=float(np.quantile(boots, .025)),
                cosine_boot_high=float(np.quantile(boots, .975)),
                unscaled_direction_cosine=cosine(slope(x[a], y[a]), slope(x[b], y[b])),
                pair_swap_p=float((1 + sum(np.asarray(perms) <= obs)) / 300),
                offset_to_soc_IQR_ratio=float(gap),
                n_trajectory_cells=len(centers)), centers, sc


def splits(pairs, d):
    n = len(pairs)
    out = []
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(n)
        tr, va, te = np.split(order, [int(.6 * n), int(.8 * n)])
        out.append(("pair_random", seed, tr, va, te))
    groups = d.country.to_numpy()[pairs[:, 0].astype(int)]
    if len(np.unique(groups)) >= 4:
        # Allocation depends on countries and counts only; never select by model results.
        for attempt in range(50):
            seed = 20261020 + attempt
            tv, te = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed)
                          .split(np.arange(n), groups=groups))
            tr0, va0 = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed + 77)
                            .split(tv, groups=groups[tv]))
            tr, va = tv[tr0], tv[va0]
            if min(len(tr), len(va), len(te)) >= 8:
                assert not (set(groups[tr]) & set(groups[te]))
                assert not (set(groups[va]) & set(groups[te]))
                out.append(("country_blocked", seed, tr, va, te))
                break
    return out


def common_support(d, groups, width):
    """Coarsened exact matching; equal counts per cell in all named groups.

    Evenly spaced order statistics select each cell's SOC distribution, with
    POINT_ID breaking ties. No prediction/residual enters selection.
    """
    tables = {g: d[d[g]].groupby(["country", "soc_bin"], sort=True) for g in groups}
    cells = set(tables[groups[0]].groups)
    for g in groups[1:]:
        cells &= set(tables[g].groups)
    selected = {g: [] for g in groups}
    matches = []
    for cell in sorted(cells):
        blocks = {g: tables[g].get_group(cell).sort_values(["truth", "POINT_ID"]) for g in groups}
        n = min(len(x) for x in blocks.values())
        chosen = {}
        for g, block in blocks.items():
            ranks = np.floor((np.arange(n) + .5) * len(block) / n).astype(int)
            picked = block.iloc[ranks]
            chosen[g] = picked
            selected[g].extend(picked.index.tolist())
        for j in range(n):
            r = {"country": cell[0], "soc_bin": cell[1], "match": len(matches)}
            for g in groups:
                r[g + "_id"] = int(chosen[g].iloc[j].POINT_ID)
            vals = [float(chosen[g].iloc[j].truth) for g in groups]
            r["soc_range"] = max(vals) - min(vals)
            assert r["soc_range"] < width + 1e-7
            matches.append(r)
    return {g: d.loc[ix].copy() for g, ix in selected.items()}, matches
