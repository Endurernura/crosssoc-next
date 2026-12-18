# Frozen performance partitions

Six compressed assets contain only `fold_val_*` integer row indices, not POINT_IDs, spectra, properties or coordinates. Each archive assigns every row of its dataset to exactly one fold.

| asset | dataset | folds |
|---|---|---|
| `LUCAS2009__random5.npz` | LUCAS2009 | 5 |
| `LUCAS2009__spatial5.npz` | LUCAS2009 | 5 |
| `LUCAS2015__random5.npz` | LUCAS2015 | 5 |
| `LUCAS2015__spatial10.npz` | LUCAS2015 | 10 |
| `LUCAS2015__country10.npz` | LUCAS2015 | 10 |
| `LUCAS2009_2015_revisit__random5.npz` | LUCAS2009_2015_revisit | 5 |

`manifest.json` records, per dataset, the row count, the SHA256 of the ordered `point_ids.npy` array and the expected size of every fold. `exp.performance.data.load_splits` checks the digest, the fold sizes and the exact one-fold-per-row partition before any index is used, so a dataset prepared with a different retention rule or ordering fails loudly instead of silently training on misaligned folds.

The random folds assign locations to five folds per dataset; the spatial folds use k-means (seed 42) on standardised ETRS89-LAEA coordinates, holding out one cluster per fold (2009: 5 clusters, `n_init=10`, [original script](https://github.com/Endurernura/CrossSOC/blob/367ea0629185d26e11542a49e0a22bfca7a84ecb/Main/prepare_spatial_folds.py); 2015: 10 clusters, `n_init=50`); the country folds hold out ten countries. The `k` in `fold_val_k` is the value passed to `--fold` and carries no ordering meaning.
