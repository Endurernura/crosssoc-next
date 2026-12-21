# Historical validation record

Validation date: 2026-11-17. This record applies to the scalar-head revision of the NEXT-only package.

## What changed in this revision

- The model now has a plain scalar SOC regression head, `Linear(256,128) -> GELU -> Linear(128,1)`, returning a `(batch,)` tensor. The earlier 25-column output head, its bin-edge checkpoint metadata and the associated legacy branches were removed. NEXT has **327,313 parameters**, matching the paper.
- The dual-axis historical comparison (`C1BD`), the parameter-matched tokenizer controls, the Pareto helper, the spectral-response stage, the RSA summary, the terrain and strict-carbonate contrasts, the duplicate cohort-gap script and the preprocessing scripts were removed. The package now contains the complete model, its four reported ablations and the analyses reported in the paper.
- Training budget, optimizer settings and fold seeds moved into `exp/protocol.py`; every entry point imports it, so the ablation and representation analyses run at the same 50-epoch budget as the main experiments.
- Fold loading no longer depends on a preprocessing step: the packaged index-only split assets are resolved automatically, validated against the row count, and guarded by the frozen POINT_ID digest in `exp/performance/splits/manifest.json`.

## Checks completed for this revision

- Fourteen unit tests passed (`python -m unittest discover -s tests -v`): parameter count 327,313, scalar output shape, shared initialization across all five variants, ablation-local parameter changes, protocol flags, fold provenance for within-year and cross-year scenarios, and the split guard.
- The six packaged split assets partition their datasets exactly once and match the recorded fold sizes; every scenario resolves to an asset; a non-partition and a foreign POINT_ID ordering are both rejected.
- The synthetic analysis test passed (`python -m exp.analysis.smoke_test`), covering all five variant forwards, texture and cover matching, country-disjoint splits, representation geometry, transfer probes, nested readouts, frozen-model residuals, the independent reporter, common-support matching and the statistical helpers.
- An end-to-end synthetic run of `train -> validate -> predict -> benchmark` on CPU produced `config.json`, `history.csv`, `best.pt`, `predictions.npz` and `metrics.json`; the validator recomputed the saved metrics from the prediction file, prediction returned one value per spectrum, and the benchmark reported 327,313 parameters and 53,463,616 multiply-accumulate operations per spectrum.
- The efficiency entry point completed a short CPU check. Its timings are interface checks, not the manuscript's GPU-efficiency results.

## Scope

A complete 45-fold main retraining, the 75-run ablation matrix and a full real-data reproduction of the representation analyses were not run during packaging. See [the scalar analysis results](../research_data/) for the current tables. This historical validation record describes implementation checks only. The training, ablation and analysis paths are exercised by the tests above; the smoke runs are not new performance results.

The experiment commands require the input arrays and tables described in `Data/README.md`. Exact paper results across hardware and software environments are not guaranteed. The checkpoint-selection protocol is preserved.

## Lightweight checks

```sh
python -m unittest discover -s tests -v
python -m exp.analysis.smoke_test --output results/new_synthetic_check
```

Use a fresh output directory. These commands do not need the LUCAS data.

## Test environment

The revision checks above were run on Windows with Python 3.13.12, a CPU-only PyTorch build and NumPy 2.5. `requirements-tested.txt` records the numerical stack used for the recorded paper results and the original package checks; the revision checks did not rerun that stack and launched no training campaign.
