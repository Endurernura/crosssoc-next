# Reproduction notes

## 1. Scope and version

The archived aggregates refer to the single-output CrossSOC NEXT model. The reference code revision is 59acb1cca364c86d2b8063621891a359779f342d at https://github.com/endurernura/crosssoc-next. The six partition archives were compared byte for byte with the local experiment inputs. Model and experiment Python files matched after normalizing line endings and applying the country-bootstrap seed correction. This comparison covers the implementation, not data acquisition, external baseline implementations or all orchestration scripts.

The v1.0.0-ac version in this repository already includes the correction. For the 999 country bootstrap replicates use NumPy default_rng(20261111). The earlier revision used 20261023. The change affects interval estimates only. Run the training commands below from the repository root.

## 2. Licensed reconstruction

Obtain both surveys directly from ESDAC. Keep all inputs and record-level outputs in a non-public workspace. Use the repository Data/README.md for array names, column names and ordering. The following constraints supplement the generic preparation instructions there.

1. For the corrected 2009 survey, start with 19,036 records. For 26 duplicated sites keep REP1 and discard REP2. Require valid spectra and complete clay, silt, sand, water pH, SOC, calcium carbonate and cation exchange capacity. Exclude spectra with missing or negative values or a standard deviation below 1e-6. Expected count: 17,916 sites.
2. For 2015, use the table released on 23 March 2020. Require finite scans with a spectral range of at least 1e-6. Average valid rotational scans at each location band by band and require measured SOC. Expected count: 21,782 sites.
3. Preserve source spectral values on the ascending 400.0–2499.5 nm axis with 0.5 nm spacing. Match survey years by site identifier, retaining 14,681 common sites. Validate ordering against the pinned input contract before using the frozen partitions. The two cross-year directions share site assignments. No individual identifier or assignment is included in this archive.
4. Use the training environment described in the pinned repository, separately from the offline verification environment. In that checkout run:

       python -m exp.performance.run_matrix --data-root Data --results results/performance --device cuda --execute --skip-complete
       python -m exp.performance.validate results/performance/l09_random5/next/fold0 --data-root Data
       python -m exp.analysis.subgroups --data-root Data --results-root results/performance --output results/subgroups
       python -m exp.analysis.run_behavior --data-root Data --checkpoints-root results/performance --results-root results/behavior --device cuda

   Follow docs/ANALYSIS.md for ablations and analysis outputs. The archived ablations reuse the corresponding 15 full-model fits from 45 primary fits and add 60 variant fits. Do not count the references as additional independent fits. The public implementation targets NEXT. External model software and the full survey preprocessing pipeline are not included. Hardware and software differences may affect retraining.

## 3. Selection and inference

NEXT uses AdamW, batch size 256, learning rate 0.0003, weight decay 0.01, a 3% warm-up followed by cosine decay, gradient norm clipping at 1, at most 50 epochs and patience 20. Seeds are 42 plus the zero-based fold index. BF16 automatic mixed precision is paired with FP32 loss. Within-year evaluations use the held-out partition for checkpoint selection and scoring. For transfer, the source-year training sites supply a 10% selection subset with seed 10000 plus the fold index. Target-year test labels do not select the checkpoint. SOC standardization uses fitting data only.

For matched contrasts, select equal numbers from all four groups in each eligible country and 1 g kg⁻¹ SOC bin, within each evaluation fold. The corrected SE is the sample SD of signed differences multiplied by sqrt(1/K + mean evaluation-to-training size ratio). Use K−1 degrees of freedom. These exploratory tests include 63 matched hypotheses in one adjustment family.

For Figure 5, use separate one-to-one matched pairs without replacement within countries, with measured SOC between 5 and 120 g kg⁻¹. Maximum SOC difference is the larger of 3 g kg⁻¹ and 10% of the pair mean. Limit the absolute log1p calcium carbonate difference to 1, and the water pH difference to 1 for texture or 0.5 for cover. For cover also limit sand and clay differences to 15 and 10 percentage points. Matching is diagnostic; NEXT receives spectra alone.

The PCA summaries use the illustrated 2009 spatial sample: 201 texture pairs and 453 land-cover pairs. For each contrast and stage, standardize features in the pooled pair sample, project onto the first two right singular vectors, then group by soil class. PCA signs may reverse between implementations. For the transfer and nested regression summaries, use final native features and keep pairs intact in the three 60/20/20 partitions with seeds 20261020–20261022. Average partitions within each fold before equal weighting. Figure 5d reports RMSE. Supplementary Table 2 instead reports MAE gains, also examining country holdout.

For an independent check on a licensed copy of the analysis outputs, run the following from the data archive in the verification environment:

    python check_country.py /path/to/local/results/behavior/probe_predictions_all.csv

This checks counts, MAE estimates and the two interval endpoints in all six rows of Supplementary Table 2. It does not write intermediate files. The check requires the original numerical predictions or equivalent results within tolerance. A newly trained model may differ.

## 4. Limits of verification

verify.py needs only this archive. It cannot infer individual measurements or re-fit models from summary statistics. The aggregate results were checked against the manuscript tables, including the original unrounded PLSR summaries. The remaining eleven comparator models are provided at table precision. No claims of independent retraining of those comparators are made.

