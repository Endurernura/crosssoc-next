"""Offline consistency checks and optional reconstruction of nine supplementary tables."""
from pathlib import Path
import argparse, hashlib, math, csv
import numpy as np
import pandas as pd
from scipy.stats import t, false_discovery_control

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--tables', type=Path, help='New folder to receive nine unrounded tables and a GA summary')
args = parser.parse_args()
if not __debug__:
    raise RuntimeError('Run without Python optimization flags.')
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ',1)
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, name
def load(name, n, key):
    frame = pd.read_csv(root/'data'/(name+'.csv'))
    assert len(frame)==n and not frame.duplicated(key.split()).any(),name
    assert not frame.isna().any().any() and np.isfinite(frame.select_dtypes('number')).all().all(),name
    return frame
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-9)
tasks=['l09_random5','l15_random5','l09_spatial5','l15_spatial10','l15_country10','transfer_09_to_15','transfer_15_to_09']
perf=load('performance',91,'scenario model')
assert set(perf.scenario)==set(tasks) and perf.model.nunique()==13
size=load('parameters',6,'model').set_index('model')
assert size.loc['NEXT','params']==327313
abl=load('ablation',12,'scenario variant')
assert set(abl.scenario)=={tasks[2],*tasks[5:]} and abl['count'].eq(5).all()
gap=load('mae_contrasts',42,'scenario design contrast')
gm=gap.pivot(index=['scenario','design'],columns='contrast',values='mean')
same(gm.texture_gap-gm.cover_gap,gm.signed_gap_difference)
matched=load('matched_counts',7,'scenario').set_index('scenario')
inf=load('matched_inference',63,'scenario metric contrast')
assert set(inf.metric)=={'r2','mae','rmse'}
se=inf.delta_sd*np.sqrt(1/inf.folds+inf.test_train_ratio)
same(se,inf.cv_corrected_se)
pval=2*t.sf(abs(inf.delta/se),inf.folds-1)
same(pval,inf.p_cv_corrected)
same(false_discovery_control(pval),inf.q_bh)
margin=t.ppf(.975,inf.folds-1)*se
same(inf.delta-margin,inf.ci95_low)
same(inf.delta+margin,inf.ci95_high)
mae=inf.query("metric=='mae'")
wide=mae.pivot(index='scenario',columns='contrast',values=['delta','ci95_low','ci95_high','q_bh'])
same(wide.delta,gm.xs('matched',level='design')[wide.delta.columns])
assert (wide.q_bh.signed_gap_difference<.05).sum()==4
wide.columns=['_'.join(col) for col in wide.columns]
plsr=load('plsr_unmatched',7,'scenario').set_index('scenario')
sens=load('country_sensitivity',6,'cohort split')
assert (sens.low<=sens.high).all() and (sens.records>=sens.sites).all()
pc=load('pca_summary',8,'contrast stage group')
assert pc.n.min()>=200
same(pc.groupby(['contrast','stage'])[['pc1_mean','pc2_mean']].sum(),0)
cos=load('feature_cosines',24,'cohort contrast stage')
assert cos['mean'].abs().le(1).all()
tr=load('transfer_cost',12,'cohort contrast target')
rm=load('readout_rmse',18,'cohort contrast readout')
bias=load('prediction_bias',12,'cohort contrast group')
for df in (cos,tr,rm,bias):
    assert set(df.cohort)=={'S09','T09','T15'} and set(df.contrast)=={'texture','crop_grass'}
for df in (cos,rm,bias):
    assert df['count'].eq(5).all()
r2=perf.pivot(index='model',columns='scenario',values='r2')
for task in tasks[2:]:
    scores=r2.loc[size.sort_values('params').index,task]
    assert set(scores[scores.eq(scores.cummax())].index)=={'NEXT','DSCformer'}
front=perf[perf.model.isin(['NEXT','DSCformer'])].pivot(index='scenario',columns='model',values=['r2','r2_sd'])
front.columns=['_'.join(col) for col in front.columns]
def metric_table(keys):
    df=perf.pivot(index='model',columns='scenario',values=['rmse','rmse_sd','r2','r2_sd'])
    df=df.loc[:,[(v,k) for k in keys for v in ['rmse','rmse_sd','r2','r2_sd']]]
    df.columns=[k+'_'+v for v,k in df.columns]
    return df
tables=[metric_table(tasks[2:]),sens.set_index(['cohort','split']),metric_table(tasks[:2]),
        cos.pivot(index=['cohort','contrast'],columns='stage',values='mean')[['tokenizer','final']],
        gm.xs('raw',level='design').loc[tasks,['texture_gap','cover_gap']],
        matched.join(wide).loc[tasks],plsr.loc[tasks],size.join(r2[tasks[2:5]]),front.loc[tasks[2:]]]
ga=[]
for k,ss in [('random',tasks[:2]),('geographic',tasks[2:5]),('cross_year',tasks[5:])]:
    ga.extend([('mean_r2',k,'NEXT',r2.loc['NEXT',ss].mean()),
               ('mean_r2',k,'best_comparator',r2.drop('NEXT')[ss].round(3).max().mean())])
for (design,ct),df in gap.groupby(['design','contrast']):
    if ct!='signed_gap_difference':
        ga.append(('mae_gap',design,ct,df['mean'].mean()))
for (ct,target),df in tr.groupby(['contrast','target']):
    ga.append(('transfer_mae_increase',ct,target,df.cross_cost.mean()))
rr=rm.pivot(index=['contrast','cohort'],columns='readout',values='mean')
for ct,df in rr.groupby(level=0):
    for k in ['intercept','interaction']:
        ga.append(('rmse_reduction',ct,k,(df.common-df[k]).mean()))
if args.tables:
    args.tables.mkdir(parents=True,exist_ok=False)
    for i,df in enumerate(tables,1):
        df.to_csv(args.tables/f'Supplementary_Table_{i}.csv')
    pd.DataFrame(ga,columns=['metric','context','series','value']).to_csv(args.tables/'GA_summary.csv',index=False)
print('PASS: archive hashes, 13 aggregate files, corrected tests, BH family, Pareto sets and nine table views.')

