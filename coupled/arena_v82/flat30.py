"""Post-hoc control: replace the Qwen price actor only by the constant 0.30."""
from . import run
from pathlib import Path
from .agent import Pricing

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import json,numpy as np,pandas as pd
from .diagnostics import audit_path

place=run.ROOT/'flat30'
original=Pricing.decide
def decide(self,state,u):
    if self.method=='flat30':return self.space.index(.30),dict(fixed_choice=.30)
    return original(self,state,u)
def trial(t):
    row,target,hours=t
    suite='rotating' if target else ('main' if hours==168 else 'smoke')
    base=f"{row['dataset']}_{row['offset_h']}/{row['seed']}/"+('mixed' if target else 'self')
    tail=('_dc'+str(target)) if target else ''
    ref=run.ROOT/'runs'/suite/base/('F_llm'+tail)
    loc=run.ROOT/'runs'/'constant30'/base/('F_flat30'+tail)
    if hours!=168:loc=run.ROOT/'runs'/'constant30_smoke'/base/('F_flat30'+tail)
    with patch.object(Pricing,'decide',decide),patch.object(run,'hashes',lambda:hashes):
        run.execute((row,'F',10,'flat30',target,hours,'constant30' if hours==168 else 'constant30_smoke'))
    def meta(d):return json.loads((d/'ok.json').read_text())
    a,b=meta(loc),meta(ref)
    assert [i.replace('llm','flat30') for i in b['roles']]==a['roles']
    assert a['cert']['verified'] and a['cert']['audit8']['verified'] and a['source']==hashes
    assert all(run.e.digest(loc/k)==h for k,h in a['checksums'].items())
    audit_path(loc)
    def actor(d):
        x=pd.read_parquet(d/'quotes.parquet',columns=['time','job_id','dc','public','unit_price'])
        return x[x.public & ((x.dc==target-1) if target else True)].reset_index(drop=True)
    orig=actor(ref);const=actor(loc)
    assert const.unit_price.eq(.30).all()
    n=int(orig.unit_price.ne(.30).sum())
    if n==0:
        for k in ['jobs','ledger','bids','orders','centers','grid']:
            pd.testing.assert_frame_equal(pd.read_parquet(loc/(k+'.parquet')),pd.read_parquet(ref/(k+'.parquet')),check_exact=True)
    x,y=a['metrics'],b['metrics']
    return dict(window=row['window'],seed=row['seed'],target=target,suite=suite,n=len(orig),exceptions=n,
                qwen=y['focal_profit'],constant=x['focal_profit'],delta=y['focal_profit']-x['focal_profit'],
                delta_coverage=y['coverage']-x['coverage'],identical_if_no_exception=not n,
                awards_qwen=y['awarded'],awards_constant=x['awarded'])
hashes=dict(run.hashes(),**{'flat30.py':run.e.digest(Path(__file__))})
def main():
    p=ArgumentParser();p.add_argument('--workers',type=int,default=15);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    tasks=[(r,k,24 if a.smoke else 168) for r,m,_,_ in run.v8.jobs('smoke' if a.smoke else 'main') if m=='joint' for k in range(1 if a.smoke else 5)]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=run.e.mp.get_context('fork')) as pool:
        out=pd.DataFrame(pool.map(trial,tasks))
    place.mkdir(exist_ok=True)
    out.to_csv(place/('smoke.csv' if a.smoke else 'paths.csv'),index=False)
    if a.smoke:return
    assert len(out)==100 and out.n.sum()==46389 and out.exceptions.sum()==58
    s=out.groupby(['window','suite','seed'])[['qwen','constant','delta','delta_coverage']].mean().reset_index()
    s.to_csv(place/'seeds.csv',index=False)
    g=s.groupby(['window','suite'])
    z=g[['qwen','constant','delta','delta_coverage']].mean()
    h=g.delta.std()*2.7764451052/np.sqrt(5)
    z['low']=z.delta-h;z['high']=z.delta+h
    z['paths_without_exception']=out.groupby(['window','suite']).identical_if_no_exception.sum()
    z.to_csv(place/'means.csv');print(z.round(4).to_string())
if __name__=='__main__':main()
