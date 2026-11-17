# Ablations and analysis reproduction

All commands below run from the package root. Install `requirements.txt` and follow Section 3 of the root README to prepare the ESDAC LUCAS releases under `Data/processed`. No private result registry, precomputed matching files, remote server, scheduling service, or original research directory is required. No raw LUCAS data, geographic rows, or trained checkpoint is bundled here.

## One budget, one protocol

Every scientific command reads its budget and optimizer settings from `exp/protocol.py`:

- maximum **50 epochs**, early-stopping patience 20, batch size 256, AdamW 3e-4 with weight decay 0.01, 3% warm-up followed by cosine decay, gradient clipping at 1 unless an ablation removes it;
- fold seed `42+fold`;
- a scalar SOC regression head; no softmax, bin expectation, ordinal loss or binned prediction anywhere in the package.

The main-performance runs, the component ablations and the frozen-representation analyses all use this same budget. Ablations are compared with the `full` model trained under the identical protocol, and `compare_results` refuses to mix budget groups.

## Component ablations (Figure 4a-c)

Inspect the sequential job plan without training:

```bash
python -m exp.ablations.run --data-root Data --results-root results/ablations --device cuda --dry-run
```

Remove `--dry-run` to execute 5 variants x 3 scenarios x 5 folds. `--scenarios`, `--folds` and `--variants` select a smaller reproducible subset. `--smoke` forwards the diagnostic option to the training engine; always use a separate results root for smoke runs.

Variants in `exp/ablations/variants.py`:

| Variant | Controlled change |
|---|---|
| `full` | Unmodified NEXT, same-budget reference |
| `linear_patch20` | Replace the three-layer overlapping CNN by a shared 20-band affine projection; retain BandNorm and 210 x 128 tokens |
| `no_bandnorm` | Remove input per-band BatchNorm only, retaining all block LayerNorms |
| `no_token_mixer` | Remove all four token-mixing residual branches and their branch-local pre-LayerNorm |
| `no_schedule_clip` | Jointly remove warm-up/cosine decay and gradient clipping; keep constant AdamW 3e-4 |

The joint training change does not separately identify schedule and clipping effects. Every factory first builds the complete NEXT model and then modifies it, so the shared parameters keep the same initialized values as the reference for a given seed.

Aggregate any newly generated complete result root:

```bash
python -m exp.analysis.compare_results --data-root Data --results-root results/ablations --output results/ablation_summary
```

The command validates prediction IDs against the specified split and labels against the target year, recomputes saved metrics, rejects duplicate run identities, excludes diagnostic training runs, and writes fold metrics, fold-equal means/sample SDs, paired differences, approximate CV-corrected tests and sign-flip sensitivity. Deltas are variant minus reference. Wall times are environment-dependent and are not normalized throughput measurements.

## Main-performance summaries (Figure 2a,b, Figure 3)

Use the main README's performance commands, then:

```bash
python -m exp.analysis.compare_results --data-root Data --results-root results/performance --output results/performance_summary
```

The available completed folds are reported, rather than silently asserting that every scenario is complete. Verify the counts before making a full-matrix claim. `aggregate` is the stricter entry point for the headline table: it refuses anything but the 50-epoch `full` runs.

## Frozen representations (Figure 5)

Prepare the two reference checkpoint families (all five folds):

```bash
python -m exp.ablations.run --variants full --scenarios l09_spatial5 transfer_09_to_15 --data-root Data --results-root results/checkpoints --device cuda
```

Then run the 15 frozen datasets and aggregate:

```bash
python -m exp.analysis.run_behavior --data-root Data --checkpoints-root results/checkpoints --results-root results/behavior --device cuda
```

This uses five spatial-2009 held-out datasets, plus the same five 2009-to-2015 models evaluated on **both** source-2009 and target-2015 spectra at the held-out revisited IDs. It does not concatenate different checkpoints' coordinates. `--dry-run` prints all commands; `--folds 0` is a partial scientific run, not the complete historical experiment. The runner verifies the training budget and rejects smoke checkpoints. A different budget must be requested explicitly with `--training-budget` and kept in a separately named output root.

Single-cohort entry point:

```bash
python -m exp.analysis.behavior --data-root Data --scenario transfer_09_to_15 --fold 0 --year 2015 --checkpoint results/checkpoints/transfer_09_to_15/next/fold0/best.pt --results-root results/behavior --device cuda
python -m exp.analysis.report_behavior --results-root results/behavior
```

Use a new results root for a fresh extraction of an already processed checkpoint-year dataset; the CLI refuses to overwrite its manifest to prevent mixing checkpoint identities.

Only load trusted checkpoints: PyTorch checkpoint loading can execute Python code. `--reference` optionally compares the FP32 replay to a same-year saved prediction file. `--smoke` limits extraction to 128 held-out rows and requires a separate results root; it is tagged as diagnostic and never evidence of scientific reproduction.

### Cohorts and matching

The scripts rebuild matching and pair splits from the prepared feature CSVs. They do not need prior `coverage.json`, `pairs.csv`, or `splits.csv` files.

- **Texture:** sand >= 65% versus clay >= 30%; SOC 5-120 g/kg; same country; SOC difference <= max(3 g/kg, 10% of the pair mean); pH difference <= 1; log1p(CaCO3) difference <= 1.
- **Cover:** target-year B1 annual-crop cover versus E1/E2 grass cover; controls SOC as above, sand <= 15 percentage points, clay <= 10 points, pH <= .5, log1p(CaCO3) <= 1.

Matching is deterministic greedy Euclidean nearest matching on jointly scaled control covariates, within country, without replacement. Predictions never enter matching. 2015 texture is the same-point 2009 proxy and missing proxies are not imputed. At least 50 pairs are required; insufficient contrasts are recorded in coverage, not dropped without explanation.

Three pair-level 60/20/20 train/validation/test splits use seeds 20261020, 20261021, and 20261022. A fourth country-blocked split is added only with >=4 countries and >=8 pairs in each partition. The bounded search for a country allocation uses country membership and counts, never prediction outcomes. Pair order, membership, and fingerprints are saved and reused by every analysis stage.

### What each stage computes

- **Geometry (Figure 5a,b):** pooled mean+max features at the raw spectra, the tokenizer output, blocks 2 and 4, and the final normalization; jointly standardized descriptive SOC-direction cosine, 299 paired bootstrap and pair-swap draws, standardized offset/SOC-IQR ratio. The reporter also writes a PCA projection of the final representation for each cohort, which is the projection panel of Figure 5a. This is pooled representation geometry, not complete token geometry.
- **Transfer probes (Figure 5c):** a readout fitted on one group, scored on the other, on the native 256-dimensional representation with a PCA<=64 capacity control. Every scaler/PCA is fitted only on that source's training rows and alpha is selected only on its validation rows.
- **Nested readouts (Figure 5d):** common readout, group-specific intercept/shared slope, and group intercept plus slope interaction, at alphas .1, 1, 10, 100, 1000, 10000. Interaction features are scaled by 1/sqrt(10), giving a 10x relative ridge penalty. Training rows fit the scaler/PCA; test rows never select a model.
- **Original-head errors (Figure 5e):** frozen-model residuals for **all** matched pairs, per-group error/bias and paired country-resampling intervals. These are not probe predictions.

`report_behavior` independently recomputes the transfer and readout metrics from prediction rows, verifies cohort fingerprints, no pair leakage, country isolation and coverage, then writes aggregate CSVs and PNG figures. It does not assume a predetermined cohort count. Country bootstrap uses 999 draws and is conditional on already fitted probes.

## Subgroup and common-support contrasts (Figure 2c,d)

```bash
python -m exp.analysis.subgroups --data-root Data --results-root results/performance --output results/subgroups
```

Outputs include:

- unfiltered out-of-fold groups (2009 texture proxy; target-year cover);
- four-way common support in country x 1 g/kg SOC cells, deterministic evenly spaced SOC order statistics with POINT_ID tie breaking, plus pairwise texture and cover support;
- fold-equal metrics, sample SD, coverage, matched IDs and balance statistics (SOC SMD, KS statistic, exact country counts);
- texture gap = sand minus clay; cover gap = grass minus crop; signed gap difference and **per-fold** absolute gap difference;
- approximate CV correction `SE = sqrt((1/K + mean(n_test/n_train))*fold_variance)`, df=K-1; exact fold sign flips; BH within declared budget/design families.

These are exploratory extensions for grouped/spatial/transfer folds and nonlinear metrics, not exact type-I-error guarantees. The matching depends only on country, observed SOC, POINT_ID and subgroup membership, so identical folds and covariates give identical matching.

## Interpretation limits

Historical within-year evaluation folds also selected the encoder checkpoint; they are not pristine nested test sets. Frozen probe test sets are independent of probe fitting, not necessarily independent of the encoder's historical selection. Fold overlap, repeated pair splits, and paired years are not independent biological replications. Matching conditions on observed SOC and measured covariates and does not identify causal environment effects. R2 has group-specific denominators and is especially sensitive to subgroup SOC spread. 2015 native texture can be sparse.

## Lightweight verification

```bash
python -m exp.analysis.smoke_test --output results/diagnostic_analysis_new
```

This CPU-only test uses synthetic data, exercises all five ablation forwards, matching, country-disjoint splits, the geometry/transfer/readout/residual stages, the independent reporter, common-support matching and the statistical helpers. Its outputs are explicitly diagnostic, not paper results. The test refuses an existing directory. Full GPU training and complete real-data analyses are separate verification stages.
