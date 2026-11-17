# Experiment input contract

The experiment loaders read the following files under `processed/`.

## Spectral and identity arrays

| dataset | arrays | rows |
|---|---|---|
| `LUCAS2009/` | `spectra.npy`, `wavelengths.npy`, `point_ids.npy` | 17,916 |
| `LUCAS2015/` | `spectra.npy`, `wavelengths.npy`, `point_ids.npy` | 21,782 |
| `LUCAS2009_2015_revisit/` | `spectra_2009.npy`, `spectra_2015.npy`, `wavelengths.npy`, `point_ids.npy` | 14,681 |

- Spectral arrays are `float32`, shape `(n, 4200)`, on a `float32` wavelength axis spanning 400.0-2499.5 nm at 0.5 nm intervals. Keep the absorbance values supplied by JRC; both years must use the same representation.
- `point_ids.npy` is `int64`, sorted and unique. Its order defines the row order of every other file and of the frozen folds, and is verified against `exp/performance/splits/manifest.json`.
- The revisit arrays hold the same `point_ids` in both columns, so the two years can be addressed by one row index.

## Feature tables

`LUCAS2009/features.csv`, `LUCAS2015/features.csv`,
`LUCAS2009_2015_revisit/features_2009.csv`, `LUCAS2009_2015_revisit/features_2015.csv`

One row per point, aligned with `point_ids.npy`.

| column | required in | use |
|---|---|---|
| `POINT_ID` | all tables | row identity |
| `OC_gkg` | all tables | regression target |
| `country` | 2009 and 2015 tables | same-country matching and country-held-out folds |
| `pH_H2O` | 2009 and 2015 tables | matching covariate |
| `sand_pct`, `clay_pct`, `silt_pct` | 2009 and 2015 tables | texture groups and matching covariates; the 2015 values must be present because they serve as the same-point 2009 proxy |
| `CaCO3_gkg` | 2009 and 2015 tables | matching covariate |
| `LC1_2009` | 2009 table | land-cover class of the 2009 survey |
| `LC1_2015` | 2015 table | land-cover class of the 2015 survey |
| `x_laea`, `y_laea` | 2009 and 2015 tables | coordinates of the spatial folds, documented for completeness |

Land-cover classes are the LUCAS `LC1` codes; the cover contrast uses `B1` (annual crops) against `E1`/`E2` (grassland). The revisit tables only need `POINT_ID` and `OC_gkg`, because the per-year covariates are read from the corresponding year's table.

## Fold definitions

The seven scenarios use six frozen fold definitions shipped in `../exp/performance/splits/`. The loader resolves them automatically: a `processed/<dataset>/splits/<name>.npz` written by the reader takes precedence over the packaged copy, otherwise the packaged index-only archive is used. Both are validated against the row count before training, and the packaged POINT_ID digest is enforced. See the root README, Section 3.2.

## Sources

LUCAS data are available from the European Soil Data Centre:

- LUCAS 2009 TOPSOIL: <https://esdac.jrc.ec.europa.eu/content/lucas-2009-topsoil-data>
- LUCAS 2015 TOPSOIL: <https://esdac.jrc.ec.europa.eu/content/lucas2015-topsoil-data>

No observation arrays or feature tables are redistributed with this package.
