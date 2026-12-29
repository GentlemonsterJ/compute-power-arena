"""Changing accounting assumptions after the fact is a diagnostic only, never a policy input."""
from engine import ROOT,DESIGN
import json
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
def inspect(p):
    meta=json.loads(p.read_text())
    key={k:meta[k] for k in ('arm','dataset','offset','seed')}
    j=pd.read_parquet(p.parent/'jobs.parquet')
    j=j[j.arrival>=meta['warm']]
    work=j.gpu*j.actual
    feasible=(j.arrival+j.actual<=j.due+1e-9)
    masks={'impossible':~feasible,'feasible_unstarted':feasible&j.start.isna(),
       'feasible_failed':feasible&j.start.notna()&~j.success,
       'feasible_late':feasible&j.success&~j.on_time,'ontime':j.on_time}
    assert (sum(m.astype(int) for m in masks.values())==1).all()
    assert np.isclose(work.sum(),meta['reference_h'])
    for name,m in masks.items():
        key[name+'_work_pct']=100*work[m].sum()/work.sum()
        key[name+'_pct']=100*m.mean()
        key[name+'_fines']=j.fine[m].sum()
    key['load_pct']=100*work.sum()/(meta['hours']*meta['total_gpu'])
    key['failed_gross']=j.customer[~j.success].sum()
    key['profit_per_dc']=meta['profit']
    key['pay_success_only']=meta['profit']-key['failed_gross']/4
    key['positive_failure_count']=int((~j.success & (j.customer>j.fine)).sum())
    key['received_on_time_fraction']=100*j.customer[j.on_time].sum()/j.customer.sum()
    key['arrivals']=len(j)
    key['offload']=j.outsourced.sum()
    key['transfer_ontime']=(j.outsourced & j.on_time).sum()
    key['transfer_late']=(j.outsourced & j.success & ~j.on_time).sum()
    key['transfer_terminated']=(j.outsourced & ~j.success).sum()
    return key
if __name__=='__main__':
    p=ROOT/'checks';p.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        rows=pd.DataFrame(pool.map(inspect,sorted((ROOT/'runs').glob('*/*/*/metrics.json'))))
    assert len(rows)==20*len(DESIGN["arms"])
    rows.to_csv(p/'loss.csv',index=False)
    rows.groupby(['arm','dataset','offset']).mean(numeric_only=True).to_csv(p/'loss_by_window.csv')
    d=rows.groupby(['arm','dataset']).mean(numeric_only=True)
    d.to_csv(p/'loss_means.csv')
    print(d.loc[['v26','v26base']].round(2).to_string())
