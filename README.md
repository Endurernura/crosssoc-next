# CrossSOC NEXT

Code for "Machine learning suggests distinct roles for soil texture and land cover in the relationship between soil spectra and organic carbon".

![architecture of CrossSOC NEXT](figure_1.png)

## 1. Install

Use Python 3.11-3.13. Create a virtual environment, then install the dependencies:

```sh
python -m venv .venv
python -m pip install -r requirements.txt
```

For GPU runs, install the appropriate official PyTorch CUDA wheel for your system. `requirements-tested.txt` records the numerical stack used for the package checks.

## 2. Package layout

- `model/`: CrossSOC NEXT implementation (convolutional encoder, bi-channel mixer, scalar SOC head).
- `exp/protocol.py`: the single source of truth for the training budget, optimizer settings and fold seeds.
- `exp/performance/`: training, prediction, metrics, frozen partitions and efficiency measurement.
- `exp/ablations/`: the four component ablations of the complete model.
- `exp/analysis/`: representation geometry, transfer probes, nested readouts, subgroup and common-support analyses.
- `Data/`: location for the reader-supplied experiment inputs (see Section 3).
- `configs/main_performance.json`: the main experimental protocol in machine-readable form.
- [research_data/](research_data/): aggregate results, verification scripts and reproducibility notes for the scalar model.

## 3. Data

LUCAS data are only available at the European Soil Data Centre (ESDAC). We are not permitted to distribute them, so readers can use these official data to regenerate our results:

- LUCAS 2009 TOPSOIL: <https://esdac.jrc.ec.europa.eu/content/lucas-2009-topsoil-data>
- LUCAS 2015 TOPSOIL: <https://esdac.jrc.ec.europa.eu/content/lucas2015-topsoil-data>

### 3.1 Data preparation

The experiment loaders consume prepared arrays. Preparing them is a separate, reader-side stage with four steps. We also strongly suggest that readers use this protocol to implement CrossSOC NEXT on their private datasets to avoid problems.

1. **Download** the 2009 topsoil properties and multispectral absorbance files, and the 2015 topsoil properties (`LUCAS_Topsoil_2015_20200323.csv`) and 2015 multispectral files (`LUCAS2015_spectra.zip`, which nests 28 per-country archives).
2. **Assemble spectra per point.** For 2009, retain REP1 at field duplicates. For 2015, average the valid scans by POINT_ID. Keep the quantity supplied by JRC (absorbance) unchanged; do not apply a one-sided `R = 10**(-A)` conversion to one year, because the 2009 and 2015 arrays must remain in one common representation. Drop non-finite and flat scans, place every spectrum on the fixed axis of 4,200 bands at 0.5 nm from 400.0 to 2499.5 nm, and store as `float32`.
3. **Build the feature tables.** One row per retained point, sorted by ascending `POINT_ID`, with the columns listed in [Data/README.md](Data/README.md). Rows, spectra and POINT_IDs must be in the same order. For 2009, use the corrected survey file, retain REP1 at field duplicates and require complete clay, silt, sand, water pH, SOC, calcium carbonate and cation exchange capacity. For 2015, require measured SOC after averaging valid scans at each site.
4. **Place the files** under `Data/processed/<dataset>/` and run any experiment: the fold definitions are applied automatically, and the loader refuses to run if the row count or the POINT_ID order differs from the frozen definition (Section 3.2).

The three datasets used by the paper are `LUCAS2009` (17,916 points), `LUCAS2015` (21,782 points) and `LUCAS2009_2015_revisit` (14,681 points measured in both years). `LUCAS2009` is also needed for the 2015 texture proxy and for the revisit cohort.

### 3.2 Fold definitions

The seven scenarios use six frozen fold definitions, shipped in `exp/performance/splits/` as index-only archives (fold member indices, no coordinates or observations). They are matched to a dataset by row position, so:

- `Data/processed/<dataset>/point_ids.npy` must reproduce the frozen ordering. `exp/performance/splits/manifest.json` records the row count and the SHA256 of the ordered POINT_ID array per dataset, and the loader verifies it before applying any fold.
- A reader-supplied `Data/processed/<dataset>/splits/<name>.npz` takes precedence over the packaged copy and may additionally carry a `point_ids` array, which is then compared element-wise.

| scenario | dataset | folds |
|---|---|---|
| `l09_random5`, `l09_spatial5` | LUCAS2009 | 5 + 5 |
| `l15_random5`, `l15_spatial10`, `l15_country10` | LUCAS2015 | 5 + 10 + 10 |
| `transfer_09_to_15`, `transfer_15_to_09` | LUCAS2009_2015_revisit | 5 + 5 |

45 folds in total.

## 4. Main performance experiments

We suggest that readers start with a short real-data check. `--smoke` uses one epoch and a bounded subset, and its outputs are explicitly marked as diagnostics:

```sh
python -m exp.performance.train --scenario l09_random5 --fold 0 --data-root Data --results results/smoke --device cpu --smoke
python -m exp.performance.validate results/smoke/l09_random5/next/fold0 --data-root Data --allow-smoke
```

Run a formal fold with the default settings:

```sh
python -m exp.performance.train --scenario l09_random5 --fold 0 --data-root Data --results results/performance --device cuda
```

Run all 45 folds and aggregate the results:

```sh
python -m exp.performance.run_matrix --data-root Data --results results/performance --device cuda --execute --skip-complete
python -m exp.performance.aggregate --results results/performance --data-root Data --output results/performance_summary
```

The model uses AdamW (learning rate 0.0003, weight decay 0.01), a 3% linear warm-up followed by cosine decay, clip norm 1, batch size 256, seed `42+fold`, and standardized SOC MSE on a scalar output. Within-year held-out folds also provide the recorded checkpoint-selection scores. Cross-year experiments reserve a deterministic 10% of source-training IDs for checkpoint selection. Every one of these values is defined once in `exp/protocol.py`; explicit epoch, patience and batch-size overrides are saved in each configuration.

Each run writes `config.json`, `history.csv`, `best.pt`, `predictions.npz`, and `metrics.json`. Metrics include R2, RMSE, MAE, mean bias (prediction minus observation), Pearson and Spearman correlations. SOC errors are in g/kg; aggregation reports mean and standard deviation across folds.

## 5. Prediction

```sh
python -m exp.performance.predict --checkpoint results/performance/l09_random5/next/fold0/best.pt --spectra Data/processed/LUCAS2009/spectra.npy --output results/predicted_soc.npy --device cuda --bf16
```

Use `--bf16` on CUDA to match training-time evaluation precision. Checkpoints written by earlier releases that carried a 25-column output head are not compatible with the scalar head and must be retrained.

## 6. Ablations

```sh
python -m exp.ablations.run --data-root Data --results-root results/ablations --device cuda
python -m exp.analysis.compare_results --data-root Data --results-root results/ablations --output results/ablation_summary
```

Use `--dry-run` to inspect commands, or `--variants`, `--scenarios` and `--folds` for a subset. The four ablations are `linear_patch20` (overlapping CNN tokenizer replaced by shared 20-band affine patches), `no_bandnorm`, `no_token_mixer` and `no_schedule_clip`, each compared with the `full` model at the same budget: 5 variants x 3 distribution-shift settings x 5 folds = 75 matched runs.

[ANALYSIS](docs/ANALYSIS.md) documents the frozen-representation, subgroup, common-support and fold-comparison commands.

## 7. Efficiency

```sh
python -m exp.performance.benchmark --device cuda --bf16 --batch-size 32 --output results/efficiency.csv
```

The script reports latency, throughput, parameter count, peak allocated GPU memory, and convolution/linear FLOPs for NEXT in isolation. Latency is measured after warm-up with explicit GPU synchronization. `conv_linear_flops_per_sample` counts each multiply-add as two operations, excluding normalization, nonlinearities and reductions; `conv_linear_macs_per_sample` gives the multiply-accumulate count quoted in the paper.

## Scalar analysis version

The AC country-resampling analysis uses 999 bootstrap replicates and seed 20261111. The six frozen partition files contain positional indices. Do not publish inputs, sample identifiers, site-level predictions or feature matrices generated during analysis. The original surveys must be obtained under the ESDAC licences. External baseline implementations are not part of this repository.
