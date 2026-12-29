"""Separate the fate of arrivals from the cash flows booked at each physical time."""
from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parent/'results'
k=['dataset','offset','seed','method','round']
keys=[s for s in k if s!='method']
r=pd.read_csv(p/'rounds.csv').query("phase=='test'").set_index(k)
j=pd.read_parquet(p/'jobs.parquet')
j['round']=j.arrival_round
j['ontime']=j.status=='on_time'
j['lost']=j.status=='terminated'
j['ontime_h']=j.ontime*j.actual
j['ever_started']=j.start.notna()
j['wait']=j.start-j.arrival
g=j.groupby(k).agg(jobs=('owner','size'),ever_started=('ever_started','sum'),delegated=('outsourced','sum'),delayed=('delay','sum'),
    eventual_ontime=('ontime','sum'),eventual_lost=('lost','sum'),actual_h=('actual','sum'),eventual_ontime_h=('ontime_h','sum'),
    wait_started_h=('wait','mean'),final_fines=('fine','sum'),final_payment=('payment','sum'),last_settle_round=('settle_round','max')).reindex(r.index)
for c in g:
    if c not in ['wait_started_h','last_settle_round']:g[c]=g[c].fillna(0)
g['eventual_ontime_pct']=100*g.eventual_ontime/g.jobs.replace(0,np.nan)
g['eventual_coverage_pct']=100*g.eventual_ontime_h/g.actual_h.replace(0,np.nan)
assert (g.jobs==r.arrivals).all() and (g.delegated==r.trades).all()
g.to_csv(p/'arrival_cohorts.csv')
a=r[['arrivals','trades','deferred','price','backlog','profit','converged','planned_shift_h','plan_trade_h','util_pct']].join(g[['eventual_ontime','eventual_lost','eventual_coverage_pct']])
matrix=a.unstack('method')
matrix.columns=[b+'_'+a for a,b in matrix.columns]
matrix.to_csv(p/'hourly_side_by_side.csv')
records=[]
for m,n in [('P2P-CSM','P2P-Local'),('NDANE','P2P-Local'),('P2P-CSM','NDANE')]:
    def part(m):
        return j[j.method==m].set_index(['dataset','offset','seed','job_id']).sort_index()
    x,y=part(m),part(n)
    assert x.index.is_unique and x.index.equals(y.index) and (x.owner==y.owner).all()
    both=x.start.notna()&y.start.notna()
    metrics=pd.DataFrame(dict(orders=1,change_executor=x.executor!=y.executor,change_delay=x.delay!=y.delay,
        change_status=x.status!=y.status,one_unstarted=x.start.isna()!=y.start.isna(),started_both=both,
        changed_start=both&((x.start-y.start).abs()>1/3600),delta_fine=x.fine-y.fine))
    metrics['round']=x['round']
    metrics=metrics.reset_index().groupby(keys).agg({c:'sum' for c in metrics.columns if c!='round'})
    xx=r.xs(m,level='method');yy=r.xs(n,level='method')
    z=metrics.reindex(xx.index).fillna(0)
    for c in ['profit','electricity','fines','transfer','price','busy_h','backlog','deferred']:
        z['delta_'+c+'_cash_hour']=xx[c]-yy[c]
    z['both_ok']=xx.converged*yy.converged
    z['left']=m;z['right']=n
    records.append(z.reset_index())
pd.concat(records).to_csv(p/'hourly_pairs.csv',index=False)
print('PASS paired outcomes',len(matrix),len(g))
print(records[0].groupby('offset')[['orders','change_executor','change_delay','change_status','one_unstarted','started_both','changed_start']].sum().to_string())
