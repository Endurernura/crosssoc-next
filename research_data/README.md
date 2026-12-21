# CrossSOC NEXT | Aggregate results for soil organic carbon prediction

**Related manuscript** — Machine learning suggests distinct roles for soil texture and land cover in the relationship between soil spectra and organic carbon

Bingzheng Wu, Yiming Mao, Jinhao Chen, Sitong Zhang and Qi Wang

Version 1.0.0 · Scalar SOC output · 327,313 trainable parameters · Seven evaluation settings

## What this archive supports

The 13 CSV files in data/ give the numerical results for prediction, model size, ablation, matching, representation analysis, regression transfer and prediction bias. They support all nine supplementary tables and the aggregate comparisons in Figures 2–5. See [Data dictionary](DATA_DICTIONARY.md) for units, contrast directions and precision.

### Verify without LUCAS access

Use Python 3.14 in a separate environment for the supplied verification scripts. The tested versions are Python 3.14.4 and the packages pinned in requirements.txt. With these packages installed, verification is offline.

    python -m pip install -r requirements.txt
    python verify.py
    python verify.py --tables rebuilt

The last command creates a new directory with nine CSV table views and a graphical abstract summary. Use a new directory for each invocation. Numeric columns are kept separate for computation. The journal tables use different rounding and layout. SHA256SUMS covers all distribution files except itself.

The checks test internal consistency, the corrected standard errors, pointwise confidence intervals, 63-test adjustment, group differences and Pareto sets. They do not fit new models. Predictions, individual measurements, spatial locations, site memberships, checkpoints and per-sample representations are excluded. The archive cannot reconstruct point clouds, individual spectra, per-fold boxplots or the original map. Figure 5a is represented by broad group moments only. The graphical abstract summary excludes the example spectrum.

### Code and protocol

The [versioned implementation](https://github.com/Endurernura/crosssoc-next/tree/v1.0.0-ac) includes the manuscript country-bootstrap seed. Run the commands above from research_data/. [Reproduction notes](REPRODUCTION.md) describe the restricted-data route and implementation scope.

### Access and attribution

The European Commission made the LUCAS 2009 and 2015 topsoil datasets available through the European Soil Data Centre (ESDAC), managed by the Joint Research Centre. Obtain the source products separately from [ESDAC 2009](https://esdac.jrc.ec.europa.eu/content/lucas-2009-topsoil-data) and [ESDAC 2015](https://esdac.jrc.ec.europa.eu/content/lucas2015-topsoil-data) under the applicable licences. Access to this archive does not confer any right to obtain or redistribute the original data. No third-party source database is included.

When referring to this work, cite the dataset version and related manuscript as well as the relevant LUCAS sources. The manuscript, archived results and software are distinct research outputs.

