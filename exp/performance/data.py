"""Shared data, split, metric and artifact helpers for the performance matrix.

Split assets shipped with the package are index-only (``fold_val_*`` row
indices). A reader-supplied ``<data-root>/processed/<dataset>/splits/<name>.npz``
takes precedence and may additionally carry ``point_ids``; both forms are
validated against the arrays before use.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from exp import protocol as P

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = Path(__file__).resolve().parent / "splits"

SCENARIOS = {
    "l09_random5": ("LUCAS2009", "random5.npz", "within", "2009", "2009"),
    "l15_random5": ("LUCAS2015", "random5.npz", "within", "2015", "2015"),
    "l09_spatial5": ("LUCAS2009", "spatial5.npz", "within", "2009", "2009"),
    "l15_spatial10": ("LUCAS2015", "spatial10.npz", "within", "2015", "2015"),
    "l15_country10": ("LUCAS2015", "country10.npz", "within", "2015", "2015"),
    "transfer_09_to_15": ("LUCAS2009_2015_revisit", "random5.npz", "transfer", "2009", "2015"),
    "transfer_15_to_09": ("LUCAS2009_2015_revisit", "random5.npz", "transfer", "2015", "2009"),
}


def array_digest(array) -> str:
    """SHA256 of an array in row chunks, matching the packaged identity record."""
    array = np.asarray(array)
    h = hashlib.sha256()
    for start in range(0, len(array), 512):
        h.update(np.ascontiguousarray(array[start:start + 512]).tobytes())
    return h.hexdigest()


def identity_contract() -> dict:
    """Frozen row counts and POINT_ID digests for the three experiment datasets."""
    return json.loads((SPLIT_DIR / "manifest.json").read_text(encoding="utf-8"))["datasets"]


def _read_split_file(path: Path, n_rows: int) -> dict:
    with np.load(path, allow_pickle=False) as z:
        folds = {key: np.asarray(z[key], dtype=np.int64)
                 for key in z.files if key.startswith("fold_val_")}
        point_ids = np.asarray(z["point_ids"]) if "point_ids" in z.files else None
    keys = sorted(folds, key=lambda name: int(name.rsplit("_", 1)[1]))
    if not keys:
        raise ValueError(f"{path}: no fold_val_* arrays")
    if keys != [f"fold_val_{i}" for i in range(len(keys))]:
        raise ValueError(f"{path}: fold keys must be consecutive fold_val_0 ...")
    joined = np.concatenate([folds[key] for key in keys])
    if len(joined) != n_rows or not np.array_equal(np.sort(joined), np.arange(n_rows)):
        raise ValueError(f"{path}: folds must partition the {n_rows} rows exactly once")
    return {"folds": folds, "point_ids": point_ids}


def load_splits(base: Path, dataset: str, split_name: str, ids: np.ndarray) -> dict:
    """Load and validate the fold indices that apply to ``ids``.

    A packaged index-only asset is used unless the data root supplies its own
    copy. The POINT_ID order recorded in ``splits/manifest.json`` is enforced
    when ``point_ids.npy`` is present, because the shipped folds index rows.
    """
    local = base / "splits" / split_name
    packaged = SPLIT_DIR / f"{dataset}__{split_name}"
    path = local if local.exists() else packaged
    if not path.exists():
        raise FileNotFoundError(
            f"Missing split definition for {dataset}/{split_name}. "
            f"Expected {local} or {packaged}.")
    out = _read_split_file(path, len(ids))
    expected = identity_contract()[dataset]["point_ids_sha256"]
    if array_digest(ids.astype("<i8")) != expected:
        raise ValueError(
            f"{dataset}: POINT_ID array differs from the ordering that the frozen "
            f"folds index (expected sha256 {expected[:12]}...). Rebuild the arrays "
            f"with the retention rules in README, or supply your own splits.")
    if out["point_ids"] is not None and not np.array_equal(out["point_ids"], ids):
        raise ValueError(f"{path}: split point_ids do not match the dataset")
    return out["folds"]


def load_scenario(name: str, data_root=None):
    dataset, split_name, kind, source, target = SCENARIOS[name]
    base = (Path(data_root) if data_root is not None else ROOT / "Data") / "processed" / dataset
    ids = np.load(base / "point_ids.npy")
    waves = np.load(base / "wavelengths.npy")
    if kind == "within":
        features = pd.read_csv(base / "features.csv")
        spectra = np.load(base / "spectra.npy", mmap_mode="r")
        y = features["OC_gkg"].to_numpy(np.float32)
        source_spectra = target_spectra = spectra
        source_y = target_y = y
    else:
        f09 = pd.read_csv(base / "features_2009.csv")
        f15 = pd.read_csv(base / "features_2015.csv")
        s09 = np.load(base / "spectra_2009.npy", mmap_mode="r")
        s15 = np.load(base / "spectra_2015.npy", mmap_mode="r")
        # The paired 2009/2015 arrays are already in the same representation.
        # Applying R=10**(-A) to 2015 alone reverses their spectral shapes.
        by_year_s = {"2009": s09, "2015": s15}
        by_year_y = {"2009": f09["OC_gkg"].to_numpy(np.float32),
                     "2015": f15["OC_gkg"].to_numpy(np.float32)}
        source_spectra, target_spectra = by_year_s[source], by_year_s[target]
        source_y, target_y = by_year_y[source], by_year_y[target]
    folds = load_splits(base, dataset, split_name, ids)
    for table in ([features] if kind == "within" else [f09, f15]):
        if "POINT_ID" not in table or not np.array_equal(table["POINT_ID"].to_numpy(), ids):
            raise ValueError("Feature table POINT_ID order differs from spectra IDs")
    if len(source_y) != len(ids) or len(target_y) != len(ids):
        raise ValueError("Label/ID length mismatch")
    if source_spectra.shape != (len(ids), 4200) or target_spectra.shape != (len(ids), 4200):
        raise ValueError("Expected 4200 bands and exact point-ID coverage")
    return dict(name=name, base=base, ids=ids, waves=waves, folds=folds,
                kind=kind, source=source, target=target,
                source_spectra=source_spectra, target_spectra=target_spectra,
                source_y=source_y, target_y=target_y)


def fold_indices(scenario, fold: int):
    val = np.asarray(scenario["folds"][f"fold_val_{fold}"], dtype=np.int64)
    mask = np.ones(len(scenario["ids"]), dtype=bool)
    mask[val] = False
    train = np.flatnonzero(mask)
    if scenario["kind"] == "transfer":
        # Fixed, reproducible early-stop subset selected only from source-train IDs.
        rng = np.random.default_rng(P.TRANSFER_STOP_SEED + fold)
        shuffled = train.copy()
        rng.shuffle(shuffled)
        n_stop = max(1, int(round(P.TRANSFER_STOP_FRACTION * len(shuffled))))
        stop, train = np.sort(shuffled[:n_stop]), np.sort(shuffled[n_stop:])
    else:
        stop = val
    return train, stop, val


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, np.float64)
    y_pred = np.asarray(y_pred, np.float64)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    resid = y_true - y_pred
    ss_tot = float(np.square(y_true - y_true.mean()).sum())
    out = {
        "n": int(len(y_true)),
        "r2": 1.0 - float(np.square(resid).sum()) / ss_tot if ss_tot else float("nan"),
        "rmse": float(np.sqrt(np.mean(np.square(resid)))),
        "mae": float(np.mean(np.abs(resid))),
        "bias": float(np.mean(-resid)),
        "pearson": float("nan"), "spearman": float("nan"),
    }
    if len(y_true) > 1 and y_true.std() and y_pred.std():
        out["pearson"] = float(pearsonr(y_true, y_pred).statistic)
        out["spearman"] = float(spearmanr(y_true, y_pred).statistic)
    return out


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def fold_count(name, data_root=None):
    return sum(k.startswith("fold_val_") for k in load_scenario(name, data_root)["folds"])
