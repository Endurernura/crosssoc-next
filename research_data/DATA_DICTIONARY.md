# Data dictionary

CSV files use UTF-8, decimal points and a header row. All results describe cohorts or evaluations. MAE (mean absolute error), RMSE (root mean squared error), bias and their differences are in g kg⁻¹ of soil organic carbon (SOC). R² and cosine similarity are dimensionless. Means across outer folds use equal weights. std and fields ending in _sd are sample standard deviations with divisor K−1. count or folds denotes the number of evaluation folds, not sites.

## Evaluation settings

| scenario | definition | K |
|---|---|---:|
| l09_random5 | 2009 random | 5 |
| l15_random5 | 2015 random | 5 |
| l09_spatial5 | 2009 spatial | 5 |
| l15_spatial10 | 2015 spatial | 10 |
| l15_country10 | 2015 country holdout | 10 |
| transfer_09_to_15 | 2009 training, 2015 evaluation | 5 |
| transfer_15_to_09 | 2015 training, 2009 evaluation | 5 |

## Prediction and model size

| File | Rows | Definition and manuscript use |
|---|---:|---|
| performance.csv | 91 | Scenario × model. rmse, r2 and corresponding SDs. Figures 2a–b and 3b–f, Supplementary Tables 1 and 3. NEXT and PLSR from numerical summaries. Other baselines retain the published table precision, two decimals for RMSE and three for R². |
| parameters.csv | 6 | Trainable scalar parameter counts (params). Join to performance on model for Figure 4b and Supplementary Tables 8–9. Pareto comparisons cover the six networks in this file only. |
| ablation.csv | 12 | Figure 4a. Paired RMSE change, variant minus full model, summarized over identical partitions. Positive values mean higher error. linear_patch20 replaces the convolutional encoder with a projection on nonoverlapping 20-band patches. no_bandnorm omits per-band input normalization. no_token_mixer removes token mixing. no_schedule_clip removes scheduling and gradient clipping together. |

PLSR denotes partial least squares regression, RF random forest, CNN convolutional neural network, GRU gated recurrent unit and LSTM long short-term memory. GRU and S4D follow the manuscript labels. For the graphical abstract, average scenario-level R² within the random, geographic and cross-year settings. For comparators first use the highest table-precision R² in each scenario. The graphic is descriptive.

## Contrasts in Figure 2c–d

Sandy soils have at least 65% sand and clayey soils at least 30% clay. Texture for 2015 uses the same site's 2009 measurements. Land cover uses survey-year cereal cropland (B1) and grassland (E1/E2). texture_gap is sandy minus clayey. cover_gap is grassland minus cereal. signed_gap_difference subtracts the latter contrast from the former. Raw groups are unmatched. Matched groups use common support across all four groups within each country and 1 g kg⁻¹ SOC stratum of each evaluation fold. Group memberships across the two classification schemes can overlap.

| File | Rows | Definition and manuscript use |
|---|---:|---|
| mae_contrasts.csv | 42 | NEXT scenario × design × signed contrast. mean, std and count. Supplementary Tables 5–6. |
| matched_counts.csv | 7 | n_per_group counts selected observations per group across evaluation folds. Do not add the four groups to estimate unique sites. Supplementary Table 6. |
| matched_inference.csv | 63 | Seven tasks × MAE, RMSE, R² × three contrasts. delta and delta_sd summarize signed differences. test_train_ratio is the mean evaluation/training sample count ratio. cv_corrected_se is the corrected standard error, ci95_low/high the pointwise interval, p_cv_corrected the two-sided t probability and q_bh its Benjamini–Hochberg adjustment over all 63 tests. Supplementary Table 6 reports the MAE subset. |
| plsr_unmatched.csv | 7 | Unmatched PLSR MAE contrasts. Supplementary Table 7. |

## Matched pairs in Figure 5

S09 uses the 2009 spatial model and 2009 spectra. T09 and T15 use the 2009-to-2015 transfer model evaluated with 2009 and 2015 inputs respectively. texture compares sandy and clayey soils. crop_grass compares cereal cropland and grassland. These paired cohorts differ from the four-group samples above.

| File | Rows | Definition and manuscript use |
|---|---:|---|
| pca_summary.csv | 8 | Figure 5a. Per-group counts and means/sample SDs of projected PC1 and PC2, for the illustrated S09 sample. Axes are specific to each contrast and stage. No individual scores or SOC values. |
| feature_cosines.csv | 24 | Figure 5b, Supplementary Table 4. Cosines of group-specific vectors of slopes of standardized features against SOC. tokenizer is the encoder output, block2 and block4 are mixer outputs, final follows layer normalization. |
| transfer_cost.csv | 12 | Figure 5c. cross_cost is the MAE of the regression fitted to the other group minus that fitted to the target group, evaluated on the same target. Final 256 features, random pair partitions. |
| readout_rmse.csv | 18 | Figure 5d. Regression RMSE on the final 256 features. common shares all coefficients, intercept separates intercepts, interaction also permits group-specific slopes. For the graphical abstract, both reductions are relative to common. |
| prediction_bias.csv | 12 | Figure 5e. Original NEXT head, group mean of predicted minus measured SOC. Positive indicates overprediction. |
| country_sensitivity.csv | 6 | Supplementary Table 2, texture only. MAE reduction from intercept to interaction. pair_random keeps pairs together, country_blocked excludes evaluation countries from regression fitting and selection. records counts evaluation appearances, sites unique sites within that row and countries distinct evaluated countries. fold_mean weights folds equally after averaging partitions. record_mean pools appearances. low and high are percentile bounds for the latter, resampling countries with fixed regressions. |

The graphical abstract aggregates the seven task contrasts and averages the paired-cohort estimates across three cohorts. It does not estimate a pooled soil population effect.

