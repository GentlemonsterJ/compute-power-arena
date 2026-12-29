"""Offline only. Distinguish menu usage, actual auction dispersion and profitable undercuts."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import json,numpy as np
from .results import BASE,METHODS,read
ROOT=BASE/'runs'/'A'
OUT=BASE/'results'/'competition'
def audit(d):
    m,_=read(d/'metrics.json')
    def load(name,cols):
        return pd.read_parquet(d/(name+'.parquet'),columns=cols.split(),use_threads=False)
    q=load('quotes','job_id public dc hours unit_price forecast_cost retention').query('public').copy()
    j=load('jobs','job_id public arrival owner budget contract').query('arrival>=0 and public').set_index('job_id',verify_integrity=True)
    assert len(q)==m['public_bids'] and not q.duplicated(['job_id','dc']).any()
    assert len(j)==m['public_n']
    q['cents']=(q.unit_price*100).round().astype(int)
    assert np.allclose(q.cents/100,q.unit_price) and q.cents.isin(range(10,151,10)).all()
    assert np.allclose(q.hours,j.loc[q.job_id,'contract'])
    q['low']=q.groupby('job_id').cents.transform('min')
    q['low_tie']=q.cents.eq(q.low)
    q['paid']=q.job_id.map(j.owner)
    q['budget']=q.job_id.map(j.budget)
    q['at_cap']=(q.hours*q.low/100).round(9).le(q.budget.round(9))
    assert (q.at_cap==q.paid.ge(0)).all()
    assert q.loc[q.dc.eq(q.paid),'low_tie'].all()
    # A discrete step strictly below every rival, with its time and all rival offers fixed.
    q['cut']=(q.low-10)/100
    q['gain_if_cut']=q.cut*q.hours*q.retention-q.forecast_cost
    q['can_cut']=q.dc.ne(q.paid)&q.cut.ge(.10)&(q.cut*q.hours).round(9).le(q.budget.round(9))&q.gain_if_cut.gt(1.e-9)
    obs=q.groupby('job_id').agg(n=('dc','size'),prices=('cents','nunique'),nlow=('low_tie','sum'),low=('low','min'),can_cut=('can_cut','any'))
    j=j.join(obs)
    j['multi']=j.n.ge(2)
    j['distinct']=j.multi & j.prices.gt(1)
    j['all_same']=j.multi & j.prices.eq(1)
    j['accepted']=j.owner.ge(0)
    j['tie']=j.accepted & j.nlow.gt(1)
    j['multi_sold']=j.multi & j.accepted
    j['cut_wins_positive']=j.multi_sold & j.can_cut.eq(True)
    j['all_030']=j.all_same & j.low.eq(30)
    j['undercut_020']=j.all_030 & j.cut_wins_positive
    j['window'],j['arm'],j['seed']=m['window'],d.name,int(m['seed'])
    assert int(j.multi.sum())==m['public_multi'] and j.accepted.sum()==m['awarded']
    hist=q.groupby('cents').size().rename('bids').reset_index()
    hist['window'],hist['arm'],hist['seed']=m['window'],d.name,int(m['seed'])
    return j.reset_index(),hist

if __name__=='__main__':
    paths=sorted(p.parent for p in ROOT.glob('*/*/*/*/verified.json') if p.parent.name in METHODS)
    assert len(paths)==140
    with ThreadPoolExecutor(6) as pool: pairs=list(pool.map(audit,paths))
    j,h=[pd.concat(group,ignore_index=True) for group in zip(*pairs)]
    OUT.mkdir(exist_ok=True)
    j.to_parquet(OUT/'auctions.parquet',index=False)
    h.to_csv(OUT/'hist.csv',index=False)
    assert len(j)==13640*7
    for label,by in [('overall',['arm']),('weekly',['window','arm'])]:
        u=j.groupby(by)[['multi','distinct','all_same','multi_sold','tie','cut_wins_positive','all_030','undercut_020']].sum()
        prices=h.groupby(by+['cents']).bids.sum().unstack(fill_value=0)
        u['bids']=prices.sum(axis=1)
        u['mode']=prices.idxmax(axis=1)/100
        u['modal_pct']=100*prices.max(axis=1)/u.bids
        u['diff_pct']=100*u.distinct/u.multi
        u['tie_pct']=100*u.tie/u.multi_sold
        u['cut_pct']=100*u.cut_wins_positive/u.multi_sold
        u.to_csv(OUT/(label+'.csv'))
        if label=='overall':print(u.round(3).to_string())
        else: print(u.loc[(slice(None),'llm'),:].round(3).to_string())
