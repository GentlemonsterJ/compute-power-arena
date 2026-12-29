"""Off-policy one-step probes. Shadow decisions and altered offers are never submitted."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from argparse import ArgumentParser
import json
import pandas as pd
import numpy as np
from .engine import Engine
from .supply import Supply
from .policies import Rule
from .inputs import hardware,load
from .protocol import Terms

class PairSupply(Supply):
    def __init__(self,hw,off):
        super().__init__(hw,off)
        self.blind=Supply(hw,off,'blind')
    def settle(self,q,busy):
        x=super().settle(q,busy)
        y=self.blind.settle(q,busy)
        if not np.array_equal(x['price'],y['price']):raise ArithmeticError('shadow meter diverged')
        return x

def shift(a,b):
    if a is None or b is None:return a!=b
    return abs(a-b)>1/3600

class AuditRule(Rule):
    def __init__(self,dc,c,log):
        super().__init__(dc,'markup',c)
        self.log=log
        self.alternate=None
    def dispatch(self,v,j):
        d=super().dispatch(v,j)
        alt=Rule.dispatch(self,self.alternate,j)
        self.log.append(dict(kind='owner',job_id=j.id,dc=self.dc,ask_changed=d.ask!=alt.ask,
            start_changed=shift(d.start,alt.start),live_start=d.start,base_start=alt.start,
            live_price=v.prices[0],base_price=self.alternate.prices[0]))
        return d
    def register(self,v,r):
        joined=super().register(v,r)
        other=copy(self);other.provisional={}
        would=Rule.register(other,self.alternate,r)
        a=self.provisional.get(r.id)
        b=other.provisional.get(r.id)
        log=dict(kind='seller',job_id=r.id,dc=self.dc,join_changed=joined!=would,
                  both_join=joined and would)
        if a and b:
            # The current rule's scalar markup does not depend on the roster.
            ref=copy(self);ref.provisional={r.id:a}
            live=Rule.quote(ref,v,r,(self.dc,))
            base=Rule.quote(other,self.alternate,r,(self.dc,))
            log.update(start_changed=shift(live.start,base.start),bid_changed=live.unit!=base.unit,
                       live_bid=live.unit,base_bid=base.unit)
        self.log.append(log)
        return joined
    def accept(self,v,j,d,offers,best):
        accepted=super().accept(v,j,d,offers,best)
        # Uniform shock to all sealed execution prices after registration.
        alts=tuple(replace(p,unit=round(p.unit*10,12)) for p in offers)
        alt_best=min(alts,key=lambda t:t.cost)
        answer=Rule.accept(self,v,j,d,alts,alt_best)
        self.log.append(dict(kind='award',job_id=j.id,dc=self.dc,
             accepted=accepted,high_accepted=answer,before=best.cost,after=alt_best.cost,
             accepted_then_declined=accepted and not answer,fallback=d.fallback))
        return accepted

class AuditEngine(Engine):
    def view(self,i):
        v=super().view(i)
        s=self.supply.blind
        self.agents[i].alternate=replace(v,prices=s.forecast(self.q)[i],published=s.history(),
                                   own_ledger=tuple(x for x in v.own_ledger if x[0]!='electricity'))
        return v

def run(t):
    root,ds,off,seed,c=t
    source=load(ds,off,seed)
    hw=hardware(ds,off);cpu=np.maximum(c['cpu_floor'],hw[2]*c['cpu_per_card'])
    directory=root/f'{ds}_{off}'/str(seed)
    logs=[]
    x=AuditEngine(source,hw,cpu,off,seed,[AuditRule(i,c,logs) for i in range(4)],c,
                  supply=PairSupply(hw,off)).run()
    # Confirm that all probes left live orders, meter, queues, and settlement untouched.
    for k,v in x.items():
        orig=pd.read_parquet(directory/'market'/(k+'.parquet'))
        pd.testing.assert_frame_equal(orig,v,check_dtype=False,check_exact=True)
    other=source.copy()
    other['transferable']=~source.transferable
    z=Engine(other,hw,cpu,off,seed,[Rule(i,'local',c) for i in range(4)],c).run()
    for k in ['grid','schedule','orders','centers','flow','ledger']:
        orig=pd.read_parquet(directory/'local'/(k+'.parquet'))
        pd.testing.assert_frame_equal(orig,z[k],check_dtype=False,check_exact=True)
    a=pd.DataFrame(logs)
    for key in ['both_join','bid_changed','join_changed','accepted','high_accepted','accepted_then_declined']:
        if key not in a:a[key]=None
    a['offset']=off;a['seed']=seed;a['dataset']=ds
    return a
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('root',type=Path)
    r=p.parse_args().root
    cfg=json.loads((r/'effective.json').read_text())
    cases=[(r,ds,off,seed,cfg) for ds,offs in cfg['windows'].items() for off in offs for seed in cfg['seeds']]
    with ProcessPoolExecutor(max_workers=10) as pool:
        events=pd.concat(list(pool.map(run,cases)),ignore_index=True)
    events.to_parquet(r/'probes.parquet',index=False)
    stats=[]
    for (off,seed),t in events.groupby(['offset','seed']):
        o=t[t.kind=='owner'];s=t[t.kind=='seller'];e=t[t.kind=='award']
        stats.append(dict(offset=off,seed=seed,owners=len(o),owner_start=o.start_changed.sum(),ask=o.ask_changed.sum(),
                     invited=len(s),join_change=s.join_changed.sum(),both_join=s.both_join.sum(),
                     quote_change=s.bid_changed.sum(),seller_start=s.start_changed.sum(),
                     award=len(e),original=e.accepted.sum(),high=e.high_accepted.sum(),reject_expensive=e.accepted_then_declined.sum()))
    m=pd.DataFrame(stats)
    m.to_csv(r/'probes.csv',index=False)
    print(m.drop(columns='seed').groupby('offset').sum().to_string())
    print('PASS exact paired live replay and no-trade mobility invariance',len(cases))
