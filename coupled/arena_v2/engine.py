"""Environment-only interventions around the frozen Arena + Trial event engines."""
from pathlib import Path
from dataclasses import dataclass,replace,fields
from functools import lru_cache
from collections import deque
import json
import numpy as np
import pandas as pd
from trial import V6,Trial,exogenous
from extra import SameTime
from environment import Platform,Arena
from scenarios import scenario, Contract, PROTO
from profiles import apply_profiles,WAIT_H

ROOT=Path(__file__).resolve().parent
DESIGN=json.loads((ROOT/'design.json').read_text())
@dataclass(frozen=True,slots=True)
class FlexibleContract(Contract):
    flex_h:float

@lru_cache(None)
def calibrated(ds):
    p=pd.read_parquet(ROOT/'calibration'/f'{ds}.parquet')
    assert set(p)=={'arrival','est','reserve','job_id'}
    return p.set_index('job_id',verify_integrity=True).to_dict('index')

def build(cfg,ds,off,seed):
    original=PROTO['warm']
    try:
        PROTO['warm']=cfg['warm']
        s=scenario(dict(V6,duration=cfg['hours'],grid=cfg['grid'],pressure=cfg['pressure']),ds,off,seed)
    finally:
        PROTO['warm']=original
    s.arm=cfg.copy()
    s.business=apply_profiles(s,cfg['mode'],cfg['shares'],seed)
    def upgrade(j):
        if j.arrival<s.w:return j
        if cfg['forecast']=='new' or cfg['reserve']=='new':
            z=calibrated(ds)[str(j.id)]
            assert abs(z['arrival']-s.offset-j.arrival)<1e-7
            est=z['est'] if cfg['forecast']=='new' else j.est
            hold=z['reserve'] if cfg['reserve']=='new' else j.reserve
            j=replace(j,est=est,reserve=max(est,hold))
        flex=WAIT_H[s.business[j.id]]
        return j if flex==24 else FlexibleContract(**{f.name:getattr(j,f.name) for f in fields(j)}, flex_h=flex)
    s.jobs=tuple(map(upgrade,s.jobs))
    n=60//cfg['p']
    s.rules.update(dispatch_n=n,start_n=60//cfg['start'],replan_n=60//cfg['r'])
    s.series=np.column_stack([s.demand,s.rrp]) if n==1 else exogenous(n)[s.offset*n:(s.offset+s.T)*n]
    np.testing.assert_allclose(s.series.reshape(s.T,n,2).mean(1),np.column_stack([s.demand,s.rrp]),rtol=0,atol=1e-8)
    return s

def cutoff(j,late):
    return j.hard if late=='hard' else min(j.hard,j.due+late)

class SellerWindow(Platform):
    """Only the seller-facing last permitted delivery changes. The buyer keeps its SLA."""
    def solicit(self,job,views,players):
        deadline=cutoff(job,self.late if job.arrival>=self.w else 0)
        r,names,bids,private=super().solicit(replace(job,due=deadline),views,players)
        assert all(b.finish<=deadline+1e-9 for b in bids)
        return r,names,bids,private

class Rules:
    def __init__(self,s):
        super().__init__(s)
        self.platform=SellerWindow(self.platform.c,self.seed)
        self.platform.late=s.arm['late']
        self.platform.w=s.w
    def push(self,t,priority,kind,value):
        # A hard stop cancels the real finish. Do not wake any scheduler
        # at an unobservable counterfactual physical completion time.
        if kind=="finish":
            j=self.orders[value].job
            if j.arrival>=self.s.w and self.s.cfg['terminate'] and t>j.hard:
                return
        super().push(t,priority,kind,value)
    def activate(self):
        # Keep the same last physical day of public history even with 72h state initialization.
        Arena.activate(self)
        self.live=True
        if self.n>1:
            h=list(self.closed)[-24:]
            assert len(h)==24
            self.closed=deque(((t,float(self.s.series[t,0]),float(self.s.series[t,1]),h[t//self.n%24][3])
                            for t in range((self.s.w-24)*self.n,self.s.w*self.n)),maxlen=24*self.n)
        if self.s.arm['grid']=='original':
            clear=self.power.clear
            def original(*args):
                result=clear(*args)
                result['peaker']=np.zeros(len(result['price']))
                return result
            self.power.clear=original
    def arrive(self,j):
        super().arrive(j)
        row=self.rounds[-1]
        if 'request' in row:
            row['customer_due']=j.due
            row['seller_cutoff']=row['request']['due']
            row['late_quotes']=sum(b['finish']>j.due for b in row['bids'])
            row['late_award']=any(b['finish']>j.due and b['bidder']==row['executor'] for b in row['bids'])
            for b in row['bids']:
                f=b['bidder']
                transfer=(j.input_gb+j.output_gb)*self.c['transfer_aud_GB'][f]
                assert abs(row['extra'][f]-transfer-max(0,b['finish']-j.due)*j.penalty_rate)<1e-7
            if row['executor']!=row['owner']:
                assert min(v for _,v in row['ranking'])<row['fallback']
    def output(self):
        j,h=super().output()
        j['business']=j.job_id.map(self.s.business).fillna('warm')
        return j,h
class Immediate(Rules,Trial):pass
class Batch(Rules,SameTime):pass

def engine(s):return (Batch if s.arm['hold'] else Immediate)(s)
