"""Offline correctness checks, actual externalities and cohort decomposition."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import t
from stats import LAND,MAIN,ROOT,STEPS,PROTO
from evolve import taskpath

def read(p):
    s=json.loads((p/'ok.json').read_text())
    interval=slice(s['w'],s['end'])
    j=pd.read_parquet(p/'jobs.parquet')
    j=j[j.arrival>=s['w']].set_index('job_id').sort_index()
    with np.load(p/'grid.npz') as z:
        h={k:z[k][interval] for k in ['price','mw','peaker','base','flow']}
    return j,h

def electricity():
    results=[]
    for ds,offs in PROTO['offsets'].items():
        for off in offs:
            for seed in PROTO['seeds']:
                j,f=read(taskpath('V6_D',ds,off,seed))
                for ref in ['V6_Local','V6_Doff']:
                    k,g=read(taskpath(ref,ds,off,seed))
                    assert j.index.equals(k.index)
                    assert np.allclose(f['base'],g['base'])
                    assert np.allclose(j[['owner','actual','est','due','hard','customer']],k[['owner','actual','est','due','hard','customer']])
                    d=f['price']-g['price']; change=f['mw']-g['mw']
                    swing=f['peaker']-g['peaker']
                    ot=(j.start.notna()!=k.start.notna())|((j.start-k.start).abs()>1e-6)
                    results.append(dict(dataset=ds,offset=off,seed=seed,ref=ref,
                        assigned_changed_pct=(j.executor!=k.executor).mean()*100,
                        start_changed_pct=ot.mean()*100,work_start_pct=100*j.actual[ot].sum()/j.actual.sum(),
                        avg_site_price_abs=np.abs(d).mean(),max_abs_price=np.abs(d).max(),
                        hours_gt_1aud_pct=100*(np.abs(d).max(axis=1)>1).mean(),
                        binding_changed_pct=100*((f['peaker']>1e-10)!=(g['peaker']>1e-10)).mean(),
                        mean_abs_total_kw=1000*np.abs(change.sum(axis=1)).mean(),
                        mean_abs_site_kw=1000*np.abs(change).mean(),
                        mean_abs_feeder_flow_kw=1000*np.mean(abs(f['flow'][:,-5]-g['flow'][:,-5])),
                        peaker_delta_mwh=swing.sum(),peak_delta_kw=1000*(f['mw'].sum(axis=1).max()-g['mw'].sum(axis=1).max())))
    a=pd.DataFrame(results)
    a.to_csv(LAND/'electricity_pairs.csv',index=False)
    b=a.drop(columns='offset').groupby(['dataset','ref','seed']).mean()
    m=b.groupby(['dataset','ref']).mean().stack().rename('value')
    sd=b.groupby(['dataset','ref']).std().stack().rename('sd')
    w=sd*t.ppf(.975,4)/np.sqrt(5)
    z=pd.concat([m,sd,(m-w).rename('low'),(m+w).rename('high')],axis=1)
    z.index.names=['dataset','ref','metric']
    z.to_csv(LAND/'electricity_ci.csv')

def decompositions():
    r=pd.read_parquet(LAND/'runs.parquet')
    assert (r.unsettled_end==0).all() and (r.missing_h==0).all()
    rows=[]
    for state in ('test','original'):
        a=pd.read_csv(ROOT/'Diagnostic'/f'{state}_raw.csv')
        for k,b in a.groupby(['dataset','offset','seed']):
            ref=b.set_index('tag').loc['Reference']
            zero=b.set_index('tag').loc['Zero']
            d=dict(panel=state,dataset=k[0],offset=k[1],seed=k[2])
            for col in ('sla_n','sla_h','sla_penalty'):
                d[col+'_at_zero']=zero[col]
                d[col+'_base']=ref[col]
                d[col+'_extra']=ref[col]-zero[col]
            d['already_late_actual_fines']=ref.zero_late_fines
            d['fines_on_unstarted']=ref.unstarted_fines
            rows.append(d)
    a=pd.DataFrame(rows)
    a.to_csv(LAND/'infeasible.csv',index=False)
    a=a.groupby(['panel','dataset']).mean(numeric_only=True).drop(columns=['offset','seed'])
    for col in ['sla_n','sla_h','sla_penalty']:
        a[col+'_floor_pct']=100*a[col+'_at_zero']/a[col+'_base']
    a['already_late_fines_pct']=100*a.already_late_actual_fines/a.sla_penalty_base
    a['unstarted_fines_pct']=100*a.fines_on_unstarted/a.sla_penalty_base
    a.to_csv(LAND/'infeasible_mean.csv')
    b=pd.concat([pd.read_parquet(ROOT/v/'strata.parquet') for v in STEPS])
    b=b[b.tag.isin(MAIN)]
    # Cohort-weighted strata by pooling both windows. No invented rows for empty bins.
    sk=['dataset','tag','stratum','label']
    a=b.groupby(sk)[['jobs','reference_h','ontime_n','ontime_h','zero_n','zero_h','sla_penalty','unstarted_n','over_n','under_n']].sum()/len(PROTO['seeds'])
    for field,num,den in [('ontime_pct','ontime_n','jobs'),('ontime_work_pct','ontime_h','reference_h'),('zero_pct','zero_n','jobs'),('zero_work_pct','zero_h','reference_h')]:
        a[field]=100*a[num]/a[den]
    a['work_share_pct']=100*a.reference_h/a.groupby(level=[0,1,2]).reference_h.transform('sum')
    a.to_csv(LAND/'strata_pooled.csv')
    assert np.allclose(r.sold,r.bought)
    assert np.allclose(r.sla_h+r.ontime_h,r.reference_h)
    assert (r.ontime_h<=r.zero_h+1e-8).all()
    assert (r.post_h<=r.worked_h+1e-8).all()
    assert np.allclose(r.total_profit,r.customer-r.electricity-r.sla_penalty-r.transfer-r.auction)
    # Main and alternate cuts under the same protocol.
    take=r[r.tag.isin(MAIN)].groupby(['dataset','tag','offset']).mean(numeric_only=True)
    take.to_csv(LAND/'windows.csv')
    x=pd.read_parquet(LAND/'centers.parquet')
    x=x[x.tag.isin(MAIN)].drop(columns='offset').groupby(['dataset','tag','dc','seed']).mean(numeric_only=True)
    x.groupby(['dataset','tag','dc']).mean().to_csv(LAND/'dc_mean.csv')
    x.groupby(['dataset','tag','dc']).std().to_csv(LAND/'dc_sd.csv')

if __name__=='__main__':
    electricity()
    decompositions()
