"""Experiment A. One public price, precommitted service time. CPU only."""
import argparse, json, os, traceback, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch
from contextlib import nullcontext
import numpy as np
import pandas as pd
from arena_v82 import run, agent
from arena_v82.prices import estimate, optimize, C
from arena_v7.pricing import Pricing
from arena_v6.half_pricing.terms import CONFIG as RETAIL

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text())
TRACE=run.hashes()
TRACE.update({'experiment_a/'+k:run.e.digest(ROOT/k) for k in ('run.py','config.json')})
BASE_DECIDE=Pricing.decide

def evidence(events,dc,mode):
    # Keep event indices and timestamps even when a rival's price is hidden.
    if mode=='model':return events
    if mode=='prior':return ()
    if mode!='own':raise ValueError(mode)
    return [e if e['winner']==dc else dict(e,price=None) for e in events[-C['lookback']:]]

def price_fit(mode,space,stage,events,dc,now,req,roster,weight):
    return estimate(space,stage,evidence(events,dc,mode),dc,now,req,roster,weight)

def decide(self,state,u):
    if self.method=='flat30':return self.space.index(CFG['flat']),dict(fixed_choice=CFG['flat'])
    return BASE_DECIDE(self,state,u)

class Locked(agent.Bidder):
    def __init__(self,root,arm,*args,**kwargs):
        self.experiment_arm=arm
        super().__init__(root,'model' if arm in ('own','prior') else arm,*args,**kwargs)

    def register(self,v,r):
        if not super().register(v,r):return False
        # The site already chose a price-independent minimum-break-even reference.
        # Restrict only the candidate axis. Leave the power trajectory unchanged.
        s=slice(self.ref,self.ref+1)
        self.options=tuple(x[s] for x in self.options)
        self.original,self.opp,self.cost=self.original[s],self.opp[s],self.cost[s]
        self.fc=dict(self.fc,**{k:self.fc[k][s] for k in ('cost','direct')})
        self.ref=0
        return True

    def quote(self,v,r,registered):
        arm=self.experiment_arm
        mode=arm if self.stat else 'model'
        gate=patch.object(agent,'estimate',lambda *a:price_fit(mode,*a)) if mode!='model' else nullcontext()
        pre=self.risk_pending[r.id].copy()
        with gate:offer=super().quote(v,r,registered)
        d=self.trace[r.id]
        assert d['start']==pre['start']==d['ref_start'] and d['forecast_cost']==pre['forecast_cost']
        assert d['retention']==pre['retention']
        d['arm_a']=arm
        if arm=='prior':
            assert d['evidence']==d['bounds']==0 and d['fast_p']==d['slow_p']
        if arm=='model':
            # The following alternatives cannot affect a live decision or a RNG.
            for alt in ('own','prior'):
                p,_,_,n,_=price_fit(alt,self.space,'C',self.memory.events,self.dc,v.now,r,registered,self.weight)
                idx,_,_,_,_=optimize(self.space.grid,self.options[2],self.cost,r.hours,p,d['avoided_bill'])
                d['shadow_'+alt]=float(self.space.grid[idx])
                d['n_'+alt]=n
            d['shadow_flat30']=CFG['flat']
            # Use exactly the Park calculation on the same packed observation.
            from types import SimpleNamespace
            park=SimpleNamespace(method='park',dc=self.dc,settings=self.settings)
            k,_=BASE_DECIDE(park,json.loads(d['observation']),d['draw'])
            d['shadow_park']=float(self.space.grid[k])
        return offer

def task_list(smoke):
    for row,arm,_,_ in run.v8.jobs('smoke' if smoke else 'main'):
        if arm!='joint':continue
        for target in ([1] if smoke else range(1,5)):
            for name in CFG['arms']:
                yield (row,'F',CFG['step_cents'],name,target,24 if smoke else 168,'smoke' if smoke else 'main')

def work(t):
    # Worker process owns one sequential simulation. No modifications to the imported files.
    with patch.object(run,'ROOT',ROOT),patch.object(run,'hashes',lambda:TRACE),patch.object(run,'Bidder',Locked),patch.object(Pricing,'decide',decide):
        status=run.execute(t)
    row,_,_,name,target,_,group=t
    loc=ROOT/'runs'/group/f"{row['dataset']}_{row['offset_h']}"/str(row['seed'])/'mixed'/f'F_{name}_dc{target}'
    meta=json.loads((loc/'ok.json').read_text())
    assert meta['roles'][target-1]==name and meta['cert']['verified'] and meta['cert']['audit8']['verified']
    assert [meta['roles'][(target+i)%4] for i in range(3)]==CFG['opponents']
    q=pd.read_parquet(loc/'quotes.parquet',use_threads=False)
    public=q[q.public]
    assert (public.start==public.ref_start).all()
    assert set(q[~q.public].method)<={'fp'}
    u=public[public.dc==target-1]
    assert u.empty or u.arm_a.eq(name).all()
    if name=='flat30':assert u.unit_price.eq(CFG['flat']).all()
    return status

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=24)
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    tasks=list(task_list(a.smoke))
    assert len(tasks)==(2 if a.smoke else 80)*len(CFG['arms'])
    if not a.smoke:
        smoke=ROOT/'smoke_pass.json'
        assert smoke.exists() and json.loads(smoke.read_text())['trace']==TRACE
    ts=time.monotonic()
    errors=0
    with ProcessPoolExecutor(max_workers=min(a.workers,len(tasks)),mp_context=run.e.mp.get_context('fork')) as pool:
        fut={pool.submit(work,t):t for t in tasks}
        for i,f in enumerate(as_completed(fut),1):
            try:print(i,len(fut),round(time.monotonic()-ts),f.result(),flush=True)
            except Exception:
                errors+=1
                print('Failed',fut[f],flush=True)
                if errors<4:traceback.print_exc()
    if errors:raise RuntimeError(f'{errors} failed')
    if a.smoke:run.e.write(ROOT/'smoke_pass.json',dict(trace=TRACE,completed=len(tasks)))
if __name__=='__main__':main()
