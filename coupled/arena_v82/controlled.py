"""Prices of three opponents controlled, eligibility and scheduling still endogenous.

Each path is separate. Only an opponent knows its own price rule. Decisions of the
focal site are exactly the E policy. Truth is consulted after the entire run.
"""
from argparse import ArgumentParser
from pathlib import Path
from concurrent.futures import as_completed,ProcessPoolExecutor
from unittest.mock import patch
from types import SimpleNamespace
from itertools import product
import numpy as np
import pandas as pd
import json
from . import run
from .agent import Bidder,Pricing
from .prices import Prices
D=run.ROOT/'controlled'
class Fixed(Bidder):
    def __init__(self,root,arm,ds,off,hw,detailed=True,*,stage,cents):
        super().__init__(root,arm,ds,off,hw,detailed,stage=stage,cents=cents if arm=='model' else 10)
        if arm!='model':self.space=Prices(cents)

def controlled_price(self,state,u):
    assert self.method in ('flat','raise')
    unit=.3 if self.method=='raise' and self.frame[0].now>=84 else .2
    return self.space.index(unit),dict(fixed_choice=unit)
def trial(t):
    row,target,regime,cents,hours=t
    p=SimpleNamespace(**row)
    folder=D/('main' if hours==168 else 'smoke')/f'{p.dataset}_{p.offset_h}'/str(p.seed)/regime/f'E{cents:02d}_dc{target+1}'
    folder.mkdir(exist_ok=True,parents=True)
    code=dict(run.hashes(),controlled=run.e.digest(Path(__file__)))
    if (folder/'ok.json').exists():
        assert json.loads((folder/'ok.json').read_text())['source']==code
        return folder
    roles=[regime]*4;roles[target]='model'
    with patch.object(run,'Bidder',Fixed),patch.object(Pricing,'decide',controlled_price):
        y,cert,meters=run.play(row,roles,'E',cents,hours)
    z=dict(window=p.window,layout=p.layout,seed=p.seed,arm=f'E{cents:02d}',target=target+1,opp=regime)
    m,sites=run.e.metrics(y,z,hours,cert,meters)
    m['focal_profit']=sites[target]['profit']
    q=y['quotes'].query('public')
    other=q[q.dc.ne(target)]
    np.testing.assert_array_equal(other.unit_price,np.where((regime=='raise')&(other.time>=84),.30,.20))
    q=q[q.dc.eq(target)]
    for key in ['jobs','ledger','centers','quotes','grid','orders','bids','feedback','sales','announcements']:
        y[key].to_parquet(folder/(key+'.parquet'),index=False,compression='zstd')
    run.e.write(folder/'ok.json',dict(source=code,v8=run.v8.fingerprint(),tick=cents/100,stage='controlled',hours=hours,
                    metrics=m,centers=sites,cert=cert,roles=roles))
    return folder

def aggregate(folders):
    blocks=[];meta=[]
    for f in sorted(folders):
        m=json.loads((f/'ok.json').read_text())['metrics']
        keys={k:m[k] for k in ['window','seed','target','arm','opp']}
        meta.append(dict(**keys,profit=m['focal_profit'],coverage=m['coverage']))
        q=pd.read_parquet(f/'quotes.parquet',columns=['dc','job_id','public','time','unit_price','observed_win','start','n_registered','win_p'])
        q=q[q.public&q.dc.eq(m['target']-1)].sort_values('time',kind='stable')
        blocks.append(q.assign(**keys))
    x=pd.concat(blocks,ignore_index=True)
    x.to_parquet(D/'focal.parquet',index=False)
    e=pd.DataFrame(meta)
    e.to_csv(D/'paths.csv',index=False)
    idx=['window','seed','arm','target']
    cols=['job_id','time','unit_price','observed_win','start','n_registered','win_p']
    rows=[]
    for keys,g in x.groupby(idx):
        unchanged=g[(g.opp=='flat')&(g.time<84)][cols].reset_index(drop=True)
        hike=g[(g.opp=='raise')&(g.time<84)][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(unchanged,hike,check_exact=True)
        a=g[(g.opp=='flat')&(g.time>=84)].set_index('job_id')
        b=g[(g.opp=='raise')&(g.time>=84)].set_index('job_id')
        ix=a.index.intersection(b.index)
        dx=b.loc[ix].unit_price-a.loc[ix].unit_price
        rows.append(dict(zip(idx,keys),matched=len(ix),number_changed=(dx!=0).sum(),delta=dx.sum(),prefix_equal=True))
    audit=pd.DataFrame(rows)
    audit.to_csv(D/'matched.csv',index=False)
    a=audit.groupby(idx[:3])[['matched','number_changed','delta']].sum()
    a['reprice_pct']=100*a.number_changed/a.matched;a['delta_price']=a.delta/a.matched
    a.reset_index().to_csv(D/'shock.csv',index=False)
    a.groupby(['window','arm']).mean().to_csv(D/'shock_means.csv')
    vals=e.groupby(['window','seed','arm','opp'])['profit'].mean().reset_index()
    vals.to_csv(D/'profits.csv',index=False)
    comp=vals.pivot(index=['window','seed','opp'],columns='arm',values='profit')
    comp['difference']=comp.E01-comp.E10
    z=comp.groupby(['window','opp']).mean()
    h=2.776445105*comp.difference.groupby(['window','opp']).std()/np.sqrt(5)
    z['low']=z.difference-h;z['high']=z.difference+h
    z.to_csv(D/'profit_ci.csv')
    c=x[x.n_registered>=2].copy()
    c['period']=np.where(c.time<84,'first','last')
    c['exact_cent_under']=c.unit_price==np.where((c.opp=='raise')&(c.time>=84),.29,.19)
    c['won']=c.observed_win.astype(float)
    agg=c.groupby(['window','seed','arm','opp','period']).agg(n=('time','size'),bid=('unit_price','mean'),one_cent=('exact_cent_under','mean'),win=('won','mean'),p=('win_p','mean')).reset_index()
    agg.to_csv(D/'seeds.csv',index=False)
    agg.drop(columns='seed').groupby(['window','arm','opp','period']).mean().to_csv(D/'means.csv')
    print(z.round(3))
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=12)
    a=p.parse_args()
    samples=[x for x,m,_,_ in run.v8.jobs('smoke' if a.smoke else 'main') if m=='joint']
    tasks=list(product(samples,range(4),['flat','raise'],[10,1],[24 if a.smoke else 168]))
    if a.smoke:tasks=[t for t in tasks if t[1]==0 and t[2]=='flat']
    with ProcessPoolExecutor(max_workers=min(a.workers,len(tasks)),mp_context=run.e.mp.get_context('fork')) as pool:
        ff=[]
        for f in as_completed([pool.submit(trial,t) for t in tasks]):
            ff.append(f.result());print(len(ff),len(tasks),ff[-1].name,flush=True)
    if not a.smoke:aggregate(ff)
