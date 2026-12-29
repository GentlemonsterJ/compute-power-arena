"""Offline paired check of cost scale vs price step. Frozen offers, registers and draws.
Runs in the coupled/benchmark_v2 environment. No bill or job is modified.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import pandas as pd
import numpy as np
from arena_v5.recent.fp import solve_fp
from arena_v6.half_market.four_fp import solve_four
HERE=Path(__file__).resolve().parent
BASE=HERE/'runs/A'
OPTIONS=json.loads(next(BASE.glob('design*')).read_text())
settings=OPTIONS['pricing']['fp']
OUT=HERE/'results/competition'
def evaluate(opts):
    factor,step,n=opts
    cfg=dict(settings,costs=tuple(factor*x for x in settings['costs']),bids=tuple(i/100 for i in range(10,151,step)))
    table=solve_four(**cfg) if n==4 else solve_fp(n,**cfg)
    return opts,(np.asarray(table.policy).cumsum(axis=2),np.asarray(table.costs),np.asarray(table.bids))
def main():
    scales=[1.,OPTIONS['base']['prior_price']]
    steps=[10,5,1]
    with ProcessPoolExecutor(8) as pool:
        tables=dict(pool.map(evaluate,[(s,g,n) for s in scales for g in steps for n in (2,3,4)]))
    inputs=[]
    for run,path in enumerate(sorted(BASE.glob('*/*/*/fp'))):
        q=pd.read_parquet(path/'quotes.parquet',columns=['public','n_registered','job_id','dc','draw','observation','unit_price'])
        q=q.query('public and n_registered>=2').copy()
        job=pd.read_parquet(path/'jobs.parquet',columns=['job_id','budget','contract']).set_index('job_id')
        q['cap']=q.job_id.map(job.budget/job.contract)
        q['run']=run
        inputs.append(q)
    x=pd.concat(inputs,ignore_index=True)
    x['cost']=[json.loads(s)['slot'][2] for s in x.observation]
    k=['run','job_id']
    x=x.sort_values(k+['dc']).reset_index(drop=True)
    x['rank']=x.groupby(k).cumcount()
    assert len(inputs)==20 and x.groupby(k).ngroups==6919
    rows=[]; bygroup=[]; wins=[]
    for scale in scales:
        for step in steps:
            parts=[]
            for n,group in x.groupby('n_registered'):
                cum,costs,prices=tables[scale,step,n]
                d=group.copy()
                c=np.abs(d.cost.values[:,None]-costs).argmin(1)
                d['bin']=costs[c]
                d['price']=prices[(cum[d['rank'].values,c]<=(d.draw.values[:,None])).sum(1).clip(max=len(prices)-1)]
                parts.append(d)
            y=pd.concat(parts)
            if step==10 and scale==1: np.testing.assert_allclose(y.price,y.unit_price,atol=1.e-9,rtol=0)
            p=y.groupby(k).price.transform('min')
            w=y[p.eq(y.price)&p.le(y.cap+1e-9)].groupby(k).size()
            y['min_quote']=p
            y['nlow']=p.eq(y.price).groupby([y.run,y.job_id]).transform('sum')
            y['win']=p.eq(y.price) & y.nlow.eq(1) & p.le(y.cap+1e-9)
            y['same']=y.groupby(k).bin.transform('nunique').eq(1)
            y['same_type']=y.groupby(k).bin.transform('max').eq(costs[0])
            is_same=y.groupby(k).same.first()
            for (n,rank),sg in y[y.same_type].groupby(['n_registered','rank']):
                bygroup.append(dict(cost_scale=scale,price_step=step/100,registered=n,rank=rank+1,n=len(sg),unique_wins=sg.win.sum(),mean_quote=sg.price.mean(),mode_price=sg.price.mode().iloc[0],modal_pct=sg.price.value_counts(normalize=True).iloc[0]*100))
            for n,sg in y.groupby('n_registered'):
                per=sg.groupby(k).price
                spread=per.max()-per.min()
                sep=sg.groupby(k).price.nsmallest(2).groupby(level=[0,1]).max()-per.min()
                wins.append(dict(cost_scale=scale,price_step=step/100,registered=n,n=len(spread),same_bin_unique=((sep>0)&is_same.reindex(sep.index)).sum(),nunique=(sep>0).sum(),one_tick=np.isclose(sep,step/100).sum(),spread_mean=spread.mean(),gap_mean=sep.mean()))
            rows.append(dict(cost_scale=scale,price_step=step/100,multi=y.groupby(k).ngroups,awarded=len(w),single_cost_class=y.groupby(k).bin.nunique().eq(1).sum(),tied=w.gt(1).sum(),tie_pct=w.gt(1).mean()*100,unique_winner=w.eq(1).sum()))
    pd.DataFrame(bygroup).to_csv(OUT/'fp_rank.csv',index=False)
    pd.DataFrame(wins).to_csv(OUT/'fp_spread.csv',index=False)
    result=pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv(OUT/'fp_grid.csv',index=False)
if __name__=='__main__':main()
