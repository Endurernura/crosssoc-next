"""Optional offline check for authorized users. Never writes input records."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
if not __debug__: raise RuntimeError("Run without optimization flags.")
if len(sys.argv)!=2: raise SystemExit("Usage: python check_country.py PATH_TO_LOCAL_probe_predictions_all.csv")
source=pd.read_csv(sys.argv[1],usecols="family split fold seed point_id country truth readout prediction stage contrast".split())
source=source.query("stage=='final_native' and contrast=='texture'")
data=source.pivot(index=['family','split','fold','seed','point_id','country','truth'],
                  columns='readout',values='prediction').reset_index()
data['gain']=(data.intercept-data.truth).abs()-(data.interaction-data.truth).abs()
assert data.gain.notna().all()
data['cohort']=data.family.map({'spatial_2009':'S09','transfer_2009':'T09','transfer_2015':'T15'})
ref=pd.read_csv(Path(__file__).parent/'data'/'country_sensitivity.csv')
assert len(ref)==6
for row in ref.itertuples():
    sub=data.query('cohort==@row.cohort and split==@row.split')
    stats=sub.groupby('country').gain.agg(['sum','count'])
    n=len(stats)
    assert (len(sub),sub.point_id.nunique(),n,sub.fold.nunique())==(row.records,row.sites,row.countries,row.folds)
    pick=np.random.default_rng(20261111).integers(0,n,(999,n))
    means=stats['sum'].values[pick].sum(1)/stats['count'].values[pick].sum(1)
    fold_mean=sub.groupby(['fold','seed']).gain.mean().groupby(level=0).mean().mean()
    np.testing.assert_allclose([row.low,row.high,row.fold_mean,row.record_mean],
                               [*np.quantile(means,[.025,.975]),fold_mean,sub.gain.mean()],rtol=0,atol=1e-6)
print("PASS: six texture slope-gain summaries, country intervals and sample counts.")

